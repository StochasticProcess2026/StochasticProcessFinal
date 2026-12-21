"""第二题：在第一题的同一批窗口上比较四种预测方法，按辐照差异分组。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project import OUT, UPSTREAM, save_table
from plotting import BLUE, NAVY, POWER_LINES, SLATE, TEAL, plot_series, save, setup, station_ticks, table
from q1 import rolling
from q1.rolling import H, Q1, REFERENCE, STATION

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path[:0] = [str(UPSTREAM), str(UPSTREAM / "examples")]
from pvod_split_pipeline import load_station
from eneygyexpert.data import ForecastData
from eneygyexpert.pipeline import train_validation_test
from eneygyexpert.window_models import DirectRidgeWindowModel

METHODS = REFERENCE + ["HistoryRidge", "WeatherRidge"]


def paired_models(frame):
    """两组模型都使用 96 个滞后功率和预测起点的实测气象。"""
    hist = tuple(c for c in frame if c.startswith("lmd_"))
    nwp = tuple(c for c in frame if c.startswith("nwp_"))
    data = ForecastData(
        frame, "15min", historical_covariate_cols=hist + nwp,
        future_covariate_cols=nwp, future_covariates=frame[["unique_id", "ds", *nwp]],
    )
    pair = [
        DirectRidgeWindowModel(
            historical_covariate_cols=hist, future_covariate_cols=features,
            lags=96, context_length=672, lower_bound=0.0, alpha=1.0, alias=name,
        )
        for name, features in zip(METHODS[2:], ((), nwp), strict=True)
    ]
    return train_validation_test(data, pair, h=H, step_size=H, seasonality=H, top_k=2)


def contrast(frame, start):
    """起报时可计算的差异。右侧 96 点仅使用 NWP，左侧使用已经观测的辐照度。"""
    past = frame.lmd_totalirrad.iloc[start-H:start].to_numpy()
    future = frame.nwp_globalirrad.iloc[start:start+H].to_numpy()
    assert len(past) == len(future) == H
    return np.abs(future - past).sum() / max((future + past).sum(), 1e-9)


def score_windows(frame, pred, bounds):
    # 参照测试窗口的起始钟点，对齐训练期的完整相邻 24 h 窗口。
    dates = pd.DatetimeIndex(frame.ds)
    first_test = dates.get_loc(bounds["test_start"])
    end_train = dates.get_loc(bounds["train_end"]) + 1
    starts = range(first_test % H + H, end_train - H + 1, H)
    threshold = float(np.median([contrast(frame, s) for s in starts]))
    # 四个模型必须在完全相同的预测起点和时间戳上各有一条预测。
    wide = pred.pivot(index=["origin", "ds", "lead"], columns="model", values="y_pred")
    assert wide.columns.size == len(METHODS) and not wide.isna().any().any()
    wide = wide.reset_index().merge(frame, on="ds", validate="one_to_one")
    assert len(wide) == 32 * H and wide.groupby("origin").size().eq(H).all()
    assert ((wide.ds - wide.origin) == pd.to_timedelta(15 * wide.lead, unit="min")).all()
    wide["y_lag"] = frame.y.to_numpy()[dates.get_indexer(wide.ds) - H]
    np.testing.assert_allclose(wide.SeasonalNaive, wide.y_lag, atol=1e-10)
    rows = []
    for origin, win in wide.groupby("origin"):
        change = contrast(frame, dates.get_loc(origin) + 1)
        delta = win[METHODS].sub(win.y, axis=0)
        rows.append(dict(
            origin=origin, contrast=change, train_median=threshold,
            scenario="small" if change <= threshold else "large",
            ghi_mae=(win.nwp_globalirrad - win.lmd_totalirrad).abs().mean(),
            **delta.abs().mean().to_dict(),
        ))
    windows = pd.DataFrame(rows)
    wide = wide.merge(windows[["origin", "scenario"]], on="origin", validate="many_to_one")
    save_table(windows, "q2_windows")
    wide.to_csv(OUT / "q2/pvod_points.csv", index=False)
    metrics = []
    for scenario in ("small", "large", "all"):
        part = wide if scenario == "all" else wide[wide.scenario == scenario]
        err = part[METHODS].sub(part.y, axis=0)
        for name in METHODS:
            metrics.append(dict(scenario=scenario, method=name, windows=len(part)//H,
                                points=len(part), mae=err[name].abs().mean(),
                                rmse=np.sqrt(err[name].pow(2).mean())))
    metrics = pd.DataFrame(metrics)
    save_table(metrics, "q2_scenarios")
    print(f"Training pairs = {len(starts)}, median = {threshold:.6f}")
    print(metrics.to_string(index=False))
    # 选择两种题一方法平均 MAE 最大的测试窗口做事后诊断。
    worst = windows.loc[windows[REFERENCE].mean(axis=1).idxmax()]
    print("Largest mean baseline MAE\n", worst.to_string())
    return metrics.set_index(["scenario", "method"])


def analyse():
    required = ("selection.json", "validation_scores.csv", "test_comparison_scores.csv",
                "test_comparison_forecasts.csv")
    if not all((Q1 / name).is_file() for name in required):
        print("缺少第一题的参考预测，先运行第一题。", flush=True)
        rolling.main()
    meta, scores = rolling.read_scores()
    bounds = {k: pd.Timestamp(v) for k, v in meta["boundaries"].items()}
    frame = load_station(str(STATION))
    frame["unique_id"] = "PVOD"
    result = paired_models(frame)
    assert result.boundaries == bounds and result.inner_n_windows == meta["inner_n_windows"]
    save_table(result.leaderboard.sort_values("mae"), "q2_validation")
    ref = pd.read_csv(Q1 / "test_comparison_forecasts.csv", parse_dates=["origin", "ds"])
    extra = [result.test_results[m].forecasts for m in METHODS[2:]]
    pred = pd.concat([ref[ref.model.isin(REFERENCE)], *extra], ignore_index=True)
    metrics = score_windows(frame, pred, bounds)
    for _, row in scores.iterrows():
        np.testing.assert_allclose(metrics.loc[("all", row.model), ["mae", "rmse"]],
                                   [row.mae_test, row.rmse_test], atol=1e-9)


def draw_charts():
    data = pd.read_csv(OUT / "q2/pvod_points.csv", parse_dates=["origin", "ds"])
    windows = table("q2_windows")
    fig, ax = plt.subplots(figsize=(9.6, 4.2), layout="constrained")
    cut = windows.train_median.iloc[0]
    gain = windows.HistoryRidge - windows.WeatherRidge
    ax.axhline(0, color=NAVY, lw=1)
    ax.axvline(cut, color=SLATE, lw=1.15, ls="--")
    for group, color, title in [("small", BLUE, "差异小"), ("large", TEAL, "差异大")]:
        sub = windows.scenario == group
        text = f"{title}   {sum(gain[sub] > 0)}/{sub.sum()} 窗口受益"
        ax.scatter(windows.contrast[sub], gain[sub], s=58, c=color, edgecolor="white",
                   linewidth=0.9, label=text, alpha=0.9, zorder=3)
    ax.grid(axis="y")
    ax.set_xlim(0, max(windows.contrast)*1.08)
    ax.set_ylim(min(gain)-0.07, max(gain)+0.20)
    ax.text(cut+0.006, min(gain)-0.045, f"训练中位数 {cut:.3f}", color=SLATE, fontsize=9)
    ax.set_ylabel("不加预报的 MAE − 加预报的 MAE")
    ax.set_xlabel("未来预报与前日实测的辐照度差异 D")
    ax.set_title("相同的直接岭回归加入天气预报后，哪些窗口误差下降？", loc="left")
    ax.legend(loc="upper right", ncol=2)
    save(fig, "02_contrast")

    worst = windows[["SeasonalNaive", "AutoRidge"]].mean(axis=1).idxmax()
    start = pd.Timestamp(windows.loc[worst, "origin"])
    frame = data[data.origin == start]
    fig, axes = plt.subplots(2, 1, figsize=(10.3, 6.4), sharex=True, layout="constrained")
    plot_series(axes[0], frame, [
        ("lmd_totalirrad", "实测总辐照度", NAVY, "-"),
        ("nwp_globalirrad", "预报总辐照度", BLUE, "--")], "辐照度（原表单位）")
    plot_series(axes[1], frame, POWER_LINES + [("WeatherRidge", "WeatherRidge", BLUE, "-.")],
                "功率（原表单位）")
    for ax in axes:
        ax.axvspan(44, 56, color="#FBE7CE", alpha=0.60, lw=0)
    axes[0].set_title(f"station00   /   {start:%Y-%m-%d %H:%M} 起报，阴影为次日 04:45 至 07:45", loc="left")
    station_ticks(axes[1], frame)
    save(fig, "03_error")


if __name__ == "__main__":
    analyse()
    setup()
    draw_charts()
