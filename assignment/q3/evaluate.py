"""第三题：复现教师基线、评估六种方案，核验原版驱动并绘制报告插图。"""
import csv
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project import OUT, Q3, TABLES, save_table
from plotting import setup

import numpy as np
import pandas as pd

import baseline
import figures
from prepare import prepare
import solution

METHODS = ["SeasonalNaive", "Ridge", "Response", "NoHistory", "OneDay", "Week"]
FORECAST = ["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]
# 4 个长度为 56 天的开发段。在每段开始时重新拟合一次，段内参数冻结。
FOLDS = [(f"D{i}", start, 56) for i, start in enumerate([110, 166, 222, 278], 1)]
LOCAL = ("Local", 334, 32)


def data():
    df = pd.read_csv(Q3 / "train.csv", parse_dates=["time"])
    assert len(df) == 3*365*96 and not df.isna().any().any()
    assert set(df.site) == {"A", "B", "C"}
    for _, g in df.groupby("site"):
        assert g.capacity_mw.nunique() == 1 and g.capacity_mw.min() > 0
        assert pd.DatetimeIndex(g.time).equals(pd.date_range("2025-01-01", periods=365*96,
                                                             freq="15min"))
    return df


def proxy(train):
    """观测分档仅用于分析。在每折训练段用所有站日的三分位点划分低、中、高。"""
    levels = {}
    for s, d in train.groupby("site"):
        levels[s] = solution.daily_stats(d.lmd_ghi.to_numpy().reshape(-1, 96))[0].ravel()
    edges = np.quantile(np.concatenate(list(levels.values())), [1/3, 2/3])
    counts = np.zeros((3, 3), dtype=int)
    for k in levels.values():
        state = np.digitize(k, edges)
        np.add.at(counts, (state[:-1], state[1:]), 1)
    return edges, counts


def forecasts(models, hist, future):
    """这里不接收预测日的真值。各变体各自拟合，同一折的所有样本共享固定参数。"""
    ridge, nohist, full, week = models
    return {
        "SeasonalNaive": hist.power_mw.to_numpy()[-96:],
        "Ridge": baseline.predict(ridge, hist, future),
        "Response": solution.to_power(full, future, future.nwp_ghi.to_numpy()),
        "NoHistory": solution.predict(nohist, hist, future),
        "OneDay": solution.predict(full, hist, future),
        "Week": solution.predict(week, hist, future),
    }


def evaluate_fold(df, name, start, length):
    cutoff = pd.Timestamp("2025-01-01") + pd.Timedelta(days=start-1)
    train = df[df.time < cutoff].copy()
    bounds, counts = proxy(train)
    models = (baseline.fit(train), solution.fit_model(train, 0),
              solution.fit(train), solution.fit_model(train, 7))
    print(f"{name}: {cutoff.date()}, train days = {start-1}, span = {length}", flush=True)
    if name == "Local":
        transition = pd.DataFrame(counts, columns=["low", "middle", "high"])
        transition.insert(0, "previous", ["low", "middle", "high"])
        transition["k1"], transition["k2"] = bounds
        save_table(transition, "q3_transitions")
        coef = pd.DataFrame.from_dict(models[2]["coeffs"], orient="index", columns=list("abc"))
        save_table(coef.rename_axis("site").reset_index(), "q3_response")
    rows, details = [], []
    # 开发折逐日预测。Local 完整复现教师的 4 个互不重叠的 8 日块。
    offsets = range(7, length, 8) if name == "Local" else range(length)
    for site, g in df.groupby("site"):
        for i in offsets:
            t = 96 * (start-1+i)
            history = g.iloc[t-672:t].copy()
            target = g.iloc[t:t+96]
            future = target.loc[:, FORECAST].copy()
            assert len(history) == 672 and history.time.max() < future.time.min()
            pred = forecasts(models, history, future)
            assert all(p.shape == (96,) and np.isfinite(p).all() for p in pred.values())
            assert (pred["OneDay"] >= 0).all() and (pred["OneDay"] <= future.capacity_mw).all()

            # 只在评估阶段查看预测日实测数据，作事后分组，不进入预测器。
            k = solution.daily_stats(g.lmd_ghi.iloc[t-96:t+96].to_numpy().reshape(2, 96))[0]
            yesterday, today = np.digitize(k.ravel(), bounds)
            y = target.power_mw.to_numpy()
            capacity = target.capacity_mw.iloc[0]
            values = {m: 100*np.abs(p-y).mean()/capacity for m, p in pred.items()}
            rows.append(dict(fold=name, site=site, date=future.time.iloc[0],
                             block=i//8, last_in_block=(i % 8 == 7),
                             switched=int(yesterday != today), **values))
            if name == "Local":
                details.append(target.assign(**pred))
    if details:
        pd.concat(details).to_csv(OUT / "q3/student_local_points.csv", index=False)
    return pd.DataFrame(rows)


def station_average(frame):
    # 先算各站点的平均误差，再在三个场站间等权平均。
    return frame.groupby("site")[METHODS].mean().mean()


def summaries(cases):
    local = cases[cases.fold == "Local"]
    dev = cases[cases.fold != "Local"]
    assert (len(dev), len(local)) == (672, 12)
    assert local.date.dt.day.unique().tolist() == [7, 15, 23, 31]
    entries = []
    for group, x in [*cases.groupby("fold"), ("Dev", dev),
                     ("Dev8", dev[dev.last_in_block])]:
        entries.append(dict(group=group, cases=len(x), **station_average(x)))
    scores = pd.DataFrame(entries)
    print(scores.round(5).to_string(index=False))
    save_table(scores, "q3_scores")
    save_table(cases, "q3_cases")
    by_site, by_state = [], []
    for name, frame in (("Dev", dev), ("Local", local)):
        for site, sub in frame.groupby("site"):
            by_site.append(dict(group=name, site=site, cases=len(sub), **sub[METHODS].mean()))
        for state, sub in frame.groupby("switched"):
            # 条件描述按站日加权。这里的站日数可能不均衡，不能当作盲测分数。
            by_state.append(dict(group=name, switched=state, cases=len(sub),
                                 **sub[METHODS].mean()))
    save_table(pd.DataFrame(by_site), "q3_by_site")
    save_table(pd.DataFrame(by_state), "q3_by_state")
    # 每个块保留 8 个连续日期和三站。避免把同一天的 96 个点视为独立样本。
    blocks = dev.groupby(["fold", "block"])[METHODS].mean()
    assert len(blocks) == 28
    idx = np.random.default_rng(42).integers(len(blocks), size=(10000, len(blocks)))
    paired = []
    for other in METHODS:
        if other == "OneDay":
            continue
        gain = (blocks[other] - blocks.OneDay).to_numpy()
        lo, hi = np.quantile(gain[idx].mean(axis=1), [0.025, 0.975])
        paired.append(dict(reference=other, gain_pp=gain.mean(), lo=lo, hi=hi,
                           blocks_won=(gain > 0).sum(), blocks=len(blocks)))
    save_table(pd.DataFrame(paired), "q3_paired")
    print(pd.DataFrame(paired).round(5).to_string(index=False))


def check_driver():
    """对照教师评测入口与扩展验证的前日同期、原版岭回归及本组模型分数。"""
    text = subprocess.check_output([sys.executable, "run.py"], cwd=Q3, text=True)
    print(text, end="")
    logs = OUT / "q3"
    (logs / "solution.txt").write_text(text, encoding="utf-8")
    with (TABLES / "q3_scores.csv").open(encoding="utf-8-sig", newline="") as stream:
        row = next(r for r in csv.DictReader(stream) if r["group"] == "Local")
    for log, method in [("baseline.txt", "Ridge"), ("solution.txt", "OneDay")]:
        observed = re.findall(r"nMAE = ([0-9.]+)%", (logs / log).read_text(encoding="utf-8"))
        expected = [f"{float(row[m]):.4f}" for m in ("SeasonalNaive", method)]
        if observed != expected:
            raise ValueError(f"官方入口与扩展评估不一致 {log} {observed} / {expected}")


if __name__ == "__main__":
    prepare()
    observations = data()
    summaries(pd.concat([evaluate_fold(observations, *split) for split in FOLDS + [LOCAL]],
                        ignore_index=True))
    check_driver()
    setup()
    figures.state_chart()
    figures.local_charts()
    subprocess.run([sys.executable, "test_solution.py"], cwd=Q3, check=True)
