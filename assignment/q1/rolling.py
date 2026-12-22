"""第一题：复现 PVOD 滚动评测，独立核对预测公式并绘图。"""
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project import OUT, ROOT, TABLES, UPSTREAM, save_table
from plotting import setup
from q1.figures import draw_window, draw_workflow

import numpy as np
import pandas as pd

sys.path[:0] = [str(UPSTREAM), str(UPSTREAM / "examples")]
from pvod_split_pipeline import load_station

STATION = UPSTREAM / "dataset/PVOD/station00.csv"
REFERENCE = ["SeasonalNaive", "AutoRidge"]
Q1 = OUT / "q1"
H = 96  # 每 15 分钟一个点，预测和滚动步长均为一天。


def reproduce():
    """不改动官方模型、默认选择指标或数据切分。"""
    example = UPSTREAM / "examples/pvod_models_pipeline.py"
    if not example.is_file() or not STATION.is_file():
        raise FileNotFoundError(f"请检查仓库的路线 B 源码和 PVOD 示例数据：{UPSTREAM}")
    args = [
        sys.executable, str(example), str(STATION), "--models", *REFERENCE,
        "--h", str(H), "--step", str(H), "--context", "672", "--season-length", str(H),
        "--num-samples", "3", "--top-k", "2", "--plot", "--plot-seed", "42",
        "--output", str(Q1),
    ]
    env = dict(os.environ, PYTHONPATH=str(UPSTREAM))
    subprocess.run(args, cwd=ROOT, env=env, check=True)


def read_scores():
    meta = json.loads((Q1 / "selection.json").read_text(encoding="utf-8"))
    val = pd.read_csv(Q1 / "validation_scores.csv")
    test = pd.read_csv(Q1 / "test_comparison_scores.csv")
    scores = val.merge(test, on="model", suffixes=("_val", "_test")).sort_values("mae_val")
    scores.insert(0, "rank", range(1, len(scores) + 1))
    assert scores.model.tolist() == meta["selected_models"]
    assert set(scores.model) == set(REFERENCE)
    return meta, scores


def differences(power):
    """本次选中配置：先取相邻差分，再取相隔一天的差分。"""
    return power.diff().diff(H).dropna().to_numpy()


def check_predictions(meta, power):
    """不使用测试标签拟合。按官方测试起点逐窗重建，核对后返回绘图数据。"""
    config = meta["models"]["AutoRidge"]["params"]
    params = config["model_params"]
    init = config["mlf_init_params"]
    if (init["lags"] != [H] or params["fit_intercept"] or init["lag_transforms"]
            or init["date_features"]):
        raise ValueError("本次配置不适用附录中的单特征、无截距推导。")
    context = meta["models"]["AutoRidge"]["capabilities"]["context_length"]
    alpha = params["alpha"]
    fit = power.loc[:pd.Timestamp(meta["boundaries"]["validation_end"])]
    d = differences(fit)
    z = (d - d.mean()) / d.std()
    x, target = z[:-H], z[H:]
    beta = (x @ target) / (x @ x + alpha)

    results = pd.read_csv(Q1 / "test_comparison_forecasts.csv", parse_dates=["origin", "ds"])
    forecast = results[results.model.isin(REFERENCE)].pivot(
        index=["origin", "ds"], columns="model", values="y_pred").sort_index()
    origins = power.index[len(fit)-1:len(power)-H:H]
    pd.testing.assert_index_equal(forecast.index.unique("origin"), origins, check_names=False)
    chosen = pd.read_csv(Q1 / "plotted_test_windows.csv", parse_dates=["origin"]).origin.min()
    checks = []
    for origin in origins:
        frame = forecast.loc[origin].copy()
        pd.testing.assert_index_equal(frame.index, pd.date_range(origin, periods=H+1,
                                      freq="15min")[1:], check_names=False)
        history = power.loc[:origin].iloc[-context:]
        yesterday = history.iloc[-H:].to_numpy()
        earlier = history.iloc[-2*H:-H].to_numpy()
        # 标准化和反标准化的尺度相消；均值及反差分的初值仍须单独检查。
        s = differences(history)
        mu = s.mean()
        restored = mu + beta * (s[-H:] - mu)
        full = history.iloc[-1] + np.cumsum(history.diff().to_numpy()[-H:] + restored)
        anchors = history.iloc[[-1, -1-H, -1-2*H]].to_numpy()
        np.testing.assert_allclose([*anchors, mu], 0, atol=1e-12, rtol=0)
        simple = (1 + beta) * yesterday - beta * earlier
        frame["previous"] = yesterday
        frame["earlier"] = earlier
        frame["y"] = power.loc[frame.index]
        row = dict(origin=origin, n=len(frame), fit_pairs=len(x), alpha=alpha, beta=beta,
                   mean_diff=mu, max_abs_anchor=np.abs(anchors).max())
        for key, predicted, official in [("naive", yesterday, frame.SeasonalNaive),
                                         ("recursive", full, frame.AutoRidge),
                                         ("two_day", simple, frame.AutoRidge)]:
            np.testing.assert_allclose(predicted, official, atol=1e-10, rtol=0,
                                       err_msg=f"{origin}: {key} 与官方输出不符")
            row[f"max_diff_{key}"] = np.abs(predicted - official).max()
        for model in REFERENCE:
            row[f"mae_{model}"] = (frame[model] - frame.y).abs().mean()
        checks.append(row)
        if origin == chosen:
            example = frame.reset_index()
    if chosen not in origins:
        raise ValueError("未找到抽样窗口。")
    # 核验差异在 1e-15 量级，不用普通汇总表的 9 位小数格式。
    pd.DataFrame(checks).to_csv(TABLES / "q1_check.csv", index=False, encoding="utf-8-sig",
                                float_format="%.13g")
    print(f"已核验 {len(checks)} 个窗口、{len(forecast)} 个时刻，beta={beta:.10f}")
    return chosen, example


def main():
    reproduce()
    meta, scores = read_scores()
    power = load_station(str(STATION)).set_index("ds").y
    origin, example = check_predictions(meta, power)
    save_table(scores, "q1_scores")
    setup()
    draw_workflow(pd.Timestamp(meta["boundaries"]["validation_end"]), meta["inner_n_windows"])
    draw_window(origin, example)


if __name__ == "__main__":
    main()
