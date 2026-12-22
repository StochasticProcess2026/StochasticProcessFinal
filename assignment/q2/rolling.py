"""第二问：统一滚动预测和天气场景误差分析。

为避免自动搜索在同一数据上重复拟合数百次，模型参数只在训练段选定；
验证和测试按天滚动。季节性朴素、岭回归和随机森林均只使用历史功率。
AutoARIMA 对前一日季节差分序列搜索低阶 ARIMA(p,0,q)，以 AIC 选阶，
之后固定阶数并在滚动窗口中更新状态。NWP 只用于场景划分和解释。
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project import FIGURES, OUT, TABLES, save_table  # noqa: E402
from plotting import BLUE, NAVY, RUST, SLATE, TEAL, plot_series, save, setup, station_ticks  # noqa: E402

sys.path[:0] = [str(ROOT.parent / "packages/energy-expert"), str(ROOT.parent / "packages/energy-expert/examples")]
from pvod_split_pipeline import load_station  # noqa: E402

H = 96
CONTEXT = 672
Q2_OUT = OUT / "q2"
STATION = ROOT.parent / "packages/energy-expert/dataset/PVOD/station00.csv"
MODELS = ("SeasonalNaive", "AutoRidge", "AutoARIMA", "AutoRandomForest")
MODEL_LABELS = {
    "SeasonalNaive": "季节性朴素法",
    "AutoRidge": "自动岭回归",
    "AutoARIMA": "自动 ARIMA",
    "AutoRandomForest": "自动随机森林",
}
MODEL_COLORS = {"SeasonalNaive": RUST, "AutoRidge": TEAL, "AutoARIMA": BLUE, "AutoRandomForest": "#8B5FBF"}
FEATURE_LAGS = (1, 96, 192, 288, 672)
SELECTED_SETTINGS: dict[str, dict] = {}


def splits(n: int) -> dict:
    n_train = int(n * 0.6)
    n_val_end = n_train + int(n * 0.2)
    return {"train_end": n_train - 1, "validation_start": n_train,
            "validation_end": n_val_end - 1, "test_start": n_val_end,
            "test_end": n - 1}


def contrast(frame: pd.DataFrame, start: int) -> float:
    past = frame.lmd_totalirrad.iloc[start-H:start].to_numpy(float)
    future = frame.nwp_globalirrad.iloc[start:start+H].to_numpy(float)
    if len(past) != H or len(future) != H:
        raise ValueError("场景窗口不完整")
    return float(np.abs(future-past).sum() / max((future+past).sum(), 1e-9))


def scenario_threshold(frame: pd.DataFrame, boundaries: dict, test_first: int) -> float:
    # 测试起报钟点对齐到训练段，只用训练段已有的完整历史/未来气象窗口。
    starts = range(test_first % H, boundaries["train_end"] - H + 2, H)
    values = [contrast(frame, start) for start in starts if start >= H]
    if not values:
        raise ValueError("训练段不足以计算场景阈值")
    return float(np.median(values))


def lag_matrix(y: np.ndarray, end: int) -> tuple[np.ndarray, np.ndarray]:
    """用索引不超过 end 的历史样本拟合单步预测器。"""
    first = max(FEATURE_LAGS)
    targets = np.arange(first, end + 1)
    phase = 2*np.pi*targets/H
    x = np.column_stack([*[y[targets-lag] for lag in FEATURE_LAGS],
                         np.sin(phase), np.cos(phase)])
    return x, y[targets]


def recursive_lag_forecast(model, history: np.ndarray, h: int = H) -> np.ndarray:
    values = list(np.asarray(history, dtype=float))
    output = []
    for _ in range(h):
        phase = 2*np.pi*len(values)/H
        x = np.asarray([[*[values[-lag] for lag in FEATURE_LAGS],
                         np.sin(phase), np.cos(phase)]], dtype=float)
        pred = float(model.predict(x)[0])
        # PV output is nonnegative. Preserve original units; do not scale scores.
        pred = max(0.0, pred)
        output.append(pred)
        values.append(pred)
    return np.asarray(output)


def fit_lag_model(y: np.ndarray, end: int, kind: str):
    # Reserve the last complete training day for a small chronological search,
    # then refit the selected model on the entire available prefix.
    tune_end = max(max(FEATURE_LAGS), end-H)
    x_tune, y_tune = lag_matrix(y, tune_end)
    candidates = ([0.01, 0.1, 1.0, 10.0, 100.0] if kind == "AutoRidge" else
                  [(8, 5), (12, 5), (12, 10)])
    best = None
    for candidate in candidates:
        if kind == "AutoRidge":
            scaler = StandardScaler().fit(x_tune)
            model = Ridge(alpha=float(candidate), fit_intercept=True)
            model.fit(scaler.transform(x_tune), y_tune)
            bundle = {"kind": kind, "fitted": (scaler, model), "params": {"alpha": float(candidate)}}
        else:
            depth, leaf = candidate
            model = RandomForestRegressor(
                n_estimators=40, max_depth=depth, min_samples_leaf=leaf,
                max_features=1.0, random_state=42, n_jobs=-1,
            ).fit(x_tune, y_tune)
            bundle = {"kind": kind, "fitted": model,
                      "params": {"max_depth": depth, "min_samples_leaf": leaf}}
        predicted = lag_predict(bundle, y[:tune_end+1], kind)
        observed = y[tune_end+1:min(end+1, tune_end+1+H)]
        n = len(observed)
        score = float(np.mean(np.abs(predicted[:n]-observed))) if n else float("inf")
        if best is None or score < best[0]:
            best = (score, bundle["params"])

    params = best[1]
    x, target = lag_matrix(y, end)
    if kind == "AutoRidge":
        scaler = StandardScaler().fit(x)
        model = Ridge(alpha=params["alpha"], fit_intercept=True).fit(scaler.transform(x), target)
        fitted = (scaler, model)
    else:
        fitted = RandomForestRegressor(
            n_estimators=64, max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"], max_features=1.0,
            random_state=42, n_jobs=-1,
        ).fit(x, target)
    return {"kind": kind, "fitted": fitted, "params": params, "inner_mae": best[0]}


def lag_predict(fitted, history: np.ndarray, kind: str) -> np.ndarray:
    fitted = fitted["fitted"] if isinstance(fitted, dict) else fitted
    if kind == "AutoRidge":
        scaler, model = fitted
        values = list(np.asarray(history, dtype=float))
        output = []
        for _ in range(H):
            phase = 2*np.pi*len(values)/H
            x = np.asarray([[*[values[-lag] for lag in FEATURE_LAGS],
                             np.sin(phase), np.cos(phase)]])
            p = max(0.0, float(model.predict(scaler.transform(x))[0]))
            output.append(p); values.append(p)
        return np.asarray(output)
    return recursive_lag_forecast(fitted, history)


def fit_auto_arima(y: np.ndarray, end: int):
    """在季节差分序列上以训练段 AIC 搜索低阶 ARIMA(p,0,q)。"""
    from statsmodels.tsa.arima.model import ARIMA

    seasonal_diff = y[H:end+1] - y[:end+1-H]
    candidates = [(p, 0, q) for p in (0, 1, 2) for q in (0, 1)]
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order in candidates:
            try:
                result = ARIMA(
                    seasonal_diff, order=order, trend="n",
                    enforce_stationarity=False, enforce_invertibility=False,
                ).fit(method_kwargs={"maxiter": 40}, low_memory=True)
                if np.isfinite(result.aic) and (best is None or result.aic < best[0]):
                    best = (float(result.aic), order, result)
            except Exception:
                continue
    if best is None:
        # Deterministic fallback remains a seasonal difference forecast.
        return {"order": (0, 0, 0), "result": None, "aic": float("nan")}
    return {"order": best[1], "result": best[2], "aic": best[0]}


def arima_forecast(state: dict, history: np.ndarray) -> tuple[np.ndarray, dict]:
    """Forecast seasonal differences and add the known previous-day values."""
    if state["result"] is None:
        return np.asarray(history[-H:], dtype=float), state
    result = state["result"]
    diff_forecast = np.asarray(result.forecast(H), dtype=float)
    pred = np.maximum(0.0, history[-H:] + diff_forecast)
    return pred, state


def advance_arima(state: dict, old_end: int, new_end: int, y: np.ndarray) -> dict:
    """Append the newly observed seasonal differences without refitting orders."""
    result = state["result"]
    if result is None or new_end <= old_end:
        return state
    # seasonal difference z_t corresponds to original series point y[t+H].
    z = y[old_end+1:new_end+1] - y[old_end+1-H:new_end+1-H]
    if len(z):
        try:
            state = dict(state)
            state["result"] = result.append(z, refit=False)
        except Exception:
            # If a statsmodels release cannot append with the current state, keep
            # the chosen ARIMA state; the rolling history still supplies naive fallback.
            pass
    return state


def window_origins(first: int, last: int) -> list[int]:
    """Prediction-window start indexes with complete 96-point horizons."""
    return list(range(first, last-H+2, H))


def evaluate_split(frame: pd.DataFrame, first: int, last: int, fit_end: int,
                   threshold: float, split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = frame.y.to_numpy(float)
    origins = window_origins(first, last)
    if not origins:
        raise ValueError(f"{split} 没有完整预测窗口")
    ridge = fit_lag_model(y, fit_end, "AutoRidge")
    forest = fit_lag_model(y, fit_end, "AutoRandomForest")
    arima = fit_auto_arima(y, fit_end)
    SELECTED_SETTINGS[split] = {
        "AutoRidge": {**ridge["params"], "inner_mae": ridge["inner_mae"]},
        "AutoRandomForest": {**forest["params"], "inner_mae": forest["inner_mae"],
                             "n_estimators": 64},
        "AutoARIMA": {"order": arima["order"], "aic": arima["aic"],
                      "seasonal_difference": H},
    }
    rows = []
    window_rows = []
    arima_state = arima
    arima_end = fit_end
    for start in origins:
        hist = y[:start]
        actual = y[start:start+H]
        forecasts = {
            "SeasonalNaive": hist[-H:].copy(),
            "AutoRidge": lag_predict(ridge, hist, "AutoRidge"),
            "AutoARIMA": arima_forecast(arima_state, hist)[0],
            "AutoRandomForest": lag_predict(forest, hist, "AutoRandomForest"),
        }
        origin = frame.ds.iloc[start-1]
        d = contrast(frame, start)
        scenario = "稳定天气" if d <= threshold else "天气变化"
        errors = {}
        for model in MODELS:
            err = forecasts[model] - actual
            errors[model] = err
            for lead in range(H):
                rows.append({
                    "split": split, "origin": origin,
                    "ds": frame.ds.iloc[start+lead], "lead": lead+1,
                    "y": actual[lead], "y_pred": forecasts[model][lead],
                    "model": model, "scenario": scenario,
                })
        wr = {"split": split, "origin": origin, "contrast": d,
              "train_median": threshold, "scenario": scenario}
        for model, err in errors.items():
            wr[f"{model}_mae"] = float(np.mean(np.abs(err)))
            wr[f"{model}_rmse"] = float(np.sqrt(np.mean(err**2)))
        wr["mean_mae"] = float(np.mean([wr[f"{m}_mae"] for m in MODELS]))
        window_rows.append(wr)
        if split == "validation":
            arima_state = advance_arima(arima_state, arima_end, start+H-1, y)
            arima_end = start+H-1
        elif split == "test":
            arima_state = advance_arima(arima_state, arima_end, start+H-1, y)
            arima_end = start+H-1
    return pd.DataFrame(rows), pd.DataFrame(window_rows)


def summarize(points: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split in ("validation", "test"):
        p = points.loc[points.split == split]
        w = windows.loc[windows.split == split]
        for scenario in ("稳定天气", "天气变化", "全部"):
            pp = p if scenario == "全部" else p.loc[p.scenario == scenario]
            ww = w if scenario == "全部" else w.loc[w.scenario == scenario]
            if pp.empty:
                continue
            for model in MODELS:
                sub = pp.loc[pp.model == model]
                error = sub.y_pred.to_numpy() - sub.y.to_numpy()
                vals = ww[f"{model}_mae"]
                winners = ww[[f"{name}_mae" for name in MODELS]].idxmin(axis=1)
                rows.append({
                    "split": split, "scenario": scenario, "model": model,
                    "model_label": MODEL_LABELS[model], "n_windows": len(ww),
                    "n_points": len(sub), "mae": float(np.mean(np.abs(error))),
                    "rmse": float(np.sqrt(np.mean(error**2))),
                    "win_count": int((winners == f"{model}_mae").sum()),
                })
    return pd.DataFrame(rows)


def draw_charts(metrics: pd.DataFrame, points: pd.DataFrame, windows: pd.DataFrame) -> None:
    setup()
    test = metrics.loc[(metrics.split == "test") & (metrics.scenario != "全部")]
    fig, ax = plt.subplots(figsize=(10.2, 5.6), layout="constrained")
    x = np.arange(2); width = .19
    for i, model in enumerate(MODELS):
        values = [float(test.loc[(test.model == model) & (test.scenario == s), "mae"].iloc[0])
                  for s in ("稳定天气", "天气变化")]
        ax.bar(x+(i-1.5)*width, values, width, label=MODEL_LABELS[model], color=MODEL_COLORS[model])
    ax.set_xticks(x, ["稳定天气", "天气变化"]); ax.set_ylabel("MAE（功率原表单位）")
    ax.set_title("四种模型在两类天气场景中的测试误差", loc="left")
    ax.grid(axis="y"); ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, -.12))
    save(fig, "02_scenarios")

    lead_rows = []
    for lead, group in points.loc[points.split == "test"].groupby("lead"):
        for model in MODELS:
            s = group.loc[group.model == model]
            lead_rows.append({"lead": lead, "model": model, "model_label": MODEL_LABELS[model],
                              "mae": float(np.mean(np.abs(s.y_pred-s.y)))})
    lead = pd.DataFrame(lead_rows)
    save_table(lead, "q2_lead")
    fig, ax = plt.subplots(figsize=(10.2, 4.8), layout="constrained")
    for model in MODELS:
        s = lead.loc[lead.model == model]
        ax.plot(s.lead, s.mae, color=MODEL_COLORS[model], lw=2, label=MODEL_LABELS[model])
    ax.set(xlabel="预测步长（15 分钟点数）", ylabel="MAE", title="误差随预测步长的变化")
    ax.set_xticks([1, 24, 48, 72, 96]); ax.grid(axis="y")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, -.16))
    save(fig, "02_lead_error")

    test_windows = windows.loc[windows.split == "test"]
    worst_row = test_windows.loc[test_windows.mean_mae.idxmax()]
    worst_origin = pd.Timestamp(worst_row.origin)
    # Read the persisted point table here so the case chart is reproducible
    # even when callers pass a differently typed in-memory timestamp column.
    raw = pd.read_csv(Q2_OUT / "q2_points.csv", parse_dates=["origin", "ds"])
    frame_points = raw.loc[(raw.split == "test") & (raw.origin == worst_origin)].copy()
    wide = frame_points.pivot(index=["origin", "ds", "lead", "scenario"],
                              columns="model", values="y_pred").reset_index()
    actual_cols = ["ds", "y", "lmd_totalirrad", "nwp_globalirrad"]
    actual = (frame_points.loc[frame_points.model == "SeasonalNaive", actual_cols]
              .drop_duplicates("ds"))
    wide = wide.merge(actual, on="ds", validate="one_to_one").sort_values("lead")
    wide.to_csv(Q2_OUT / "q2_worst_points.csv", index=False, encoding="utf-8-sig", float_format="%.9f")
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True, layout="constrained")
    plot_series(axes[0], wide, [("lmd_totalirrad", "实测总辐照度", NAVY, "-"),
                                ("nwp_globalirrad", "NWP 总辐照度", BLUE, "--")], "辐照度（原表单位）")
    power_lines = [("y", "实测功率", NAVY, "-")] + [
        (m, MODEL_LABELS[m], MODEL_COLORS[m], "--" if m == "SeasonalNaive" else "-") for m in MODELS]
    plot_series(axes[1], wide, power_lines, "功率（原表单位）")
    axes[0].set_title(f"最大平均误差窗口：{pd.Timestamp(worst_origin):%Y-%m-%d %H:%M} 起报", loc="left")
    axes[1].set_title("四种预测方法与实测功率", loc="left")
    station_ticks(axes[1], wide)
    save(fig, "03_error")


def main() -> None:
    Q2_OUT.mkdir(parents=True, exist_ok=True)
    frame = load_station(str(STATION)).reset_index(drop=True)
    b = splits(len(frame))
    test_first = b["test_start"]
    threshold = scenario_threshold(frame, b, test_first)
    # Validation parameters are fitted using training data only; test parameters
    # use train+validation data, preserving the same chronological protocol.
    val_points, val_windows = evaluate_split(frame, b["validation_start"], b["validation_end"],
                                              b["train_end"], threshold, "validation")
    test_points, test_windows = evaluate_split(frame, b["test_start"], b["test_end"],
                                                b["validation_end"], threshold, "test")
    points = pd.concat([val_points, test_points], ignore_index=True)
    windows = pd.concat([val_windows, test_windows], ignore_index=True)
    metrics = summarize(points, windows)

    # Include inputs needed to explain errors in the persisted point-level file.
    point_weather = frame[["ds", "lmd_totalirrad", "nwp_globalirrad"]]
    points = points.merge(point_weather, on="ds", validate="many_to_one")
    points.to_csv(Q2_OUT / "q2_points.csv", index=False, encoding="utf-8-sig", float_format="%.9f")
    save_table(metrics, "q2_scenarios")
    windows.loc[windows.split == "test"].to_csv(TABLES / "q2_test_windows.csv", index=False,
                                                  encoding="utf-8-sig", float_format="%.9f")
    windows.loc[windows.split == "validation"].to_csv(TABLES / "q2_validation_windows.csv", index=False,
                                                        encoding="utf-8-sig", float_format="%.9f")
    worst = windows.loc[windows.split == "test"].loc[lambda x: x.mean_mae.idxmax()]
    pd.DataFrame([worst]).assign(selected_reason="四模型逐窗 MAE 的平均值最大").to_csv(
        TABLES / "q2_worst_window.csv", index=False, encoding="utf-8-sig", float_format="%.9f")
    with (Q2_OUT / "q2_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"train_scenario_median": threshold, "boundaries": b,
                   "models": MODELS, "context_length": CONTEXT, "h": H,
                   "test_windows": int((windows.split == "test").sum()),
                   "test_scenario_counts": windows.loc[windows.split == "test", "scenario"].value_counts().to_dict(),
                   "worst_origin": pd.Timestamp(worst.origin).isoformat()}, f, ensure_ascii=False, indent=2)
    with (Q2_OUT / "model_settings.json").open("w", encoding="utf-8") as f:
        json.dump({"selection_by_split": SELECTED_SETTINGS,
                   "lag_features": FEATURE_LAGS,
                   "time_features": ["sin(2*pi*row_index/96)", "cos(2*pi*row_index/96)"],
                   "AutoARIMA_candidates": [(p,0,q) for p in (0,1,2) for q in (0,1)],
                   "covariates_used_by_models": [],
                   "scenario_covariates": ["nwp_globalirrad", "lmd_totalirrad"]}, f, ensure_ascii=False, indent=2)
    draw_charts(metrics, points, windows)
    print(metrics.loc[metrics.split == "test"].to_string(index=False))
    print("Second-question four-model experiment complete.")


if __name__ == "__main__":
    main()
