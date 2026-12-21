"""第一题：运行万象的 PVOD 示例，整理排名并绘制一个测试窗口。"""
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project import OUT, ROOT, UPSTREAM, save_table
from plotting import POWER_LINES, plot_series, save, setup, station_ticks

import matplotlib.pyplot as plt
import pandas as pd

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


def draw_window():
    # 直接读第一题原始预测，不依赖第二题的额外模型或输出。
    origin = pd.Timestamp(pd.read_csv(Q1 / "plotted_test_windows.csv").origin.iloc[0])
    results = pd.read_csv(Q1 / "test_comparison_forecasts.csv", parse_dates=["origin", "ds"])
    chosen = results[(results.origin == origin) & results.model.isin(REFERENCE)]
    frame = chosen.pivot(index=["ds", "y"], columns="model", values="y_pred").reset_index()
    assert len(frame) == H and not frame.isna().any().any()
    fig, ax = plt.subplots(figsize=(10, 3.85), layout="constrained")
    plot_series(ax, frame, POWER_LINES, "功率（原表单位）")
    station_ticks(ax, frame)
    ax.set_title(f"station00   /   {origin:%Y-%m-%d %H:%M} 起报的 96 步预测", loc="left")
    save(fig, "01_rolling")


def main():
    reproduce()
    _, scores = read_scores()
    save_table(scores, "q1_scores")
    setup()
    draw_window()


if __name__ == "__main__":
    main()
