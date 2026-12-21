"""第三题：相邻日期的观测档位、历史特征消融与两个典型站日。"""
from project import OUT
from plotting import BLUE, NAVY, RUST, SLATE, TEAL, plot_series, save, table

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def state_chart():
    matrix = table("q3_transitions")[["low", "middle", "high"]].to_numpy()
    matrix = matrix / matrix.sum(axis=1, keepdims=True)
    cond = table("q3_by_state").query("group == 'Dev'").sort_values("switched")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.6, 3.75),
                                     gridspec_kw={"width_ratios": [1, 1.46], "wspace": .35},
                                     layout="constrained")
    colors = mpl.colors.LinearSegmentedColormap.from_list("levels", ["#F2F6FA", "#006E66"])
    left.imshow(matrix, vmin=0, vmax=0.7, cmap=colors)
    labels = ["低", "中", "高"]
    left.set_xticks(range(3), labels)
    left.set_yticks(range(3), labels)
    left.set_xlabel("当日实测强度")
    left.set_ylabel("前日实测强度")
    for i, j in np.ndindex(3, 3):
        left.text(j, i, f"{matrix[i,j]:.1%}", ha="center", va="center",
                  color="white" if i == j else NAVY)
    left.set_title("训练前 333 天的档位转移", loc="left")
    for i, (name, label, color) in enumerate([
            ("NoHistory", "不加历史", SLATE), ("OneDay", "加入前日信息", TEAL)]):
        pos = np.arange(2) + (i-.5)*.32
        bars = right.bar(pos, cond[name], width=.29, color=color, label=label)
        right.bar_label(bars, fmt="%.3f", padding=3, fontsize=10)
    right.set_xticks([0, 1], [f"{s}（{n} 站日）" for s, n in zip(["同档", "跨档"], cond.cases)])
    right.set_ylim(0, 4.3)
    right.set_ylabel("nMAE（%）")
    right.grid(axis="y")
    right.legend(loc="upper left", ncol=2)
    right.set_title("跨季节开发段的分组误差", loc="left")
    save(fig, "04_states")


def local_charts():
    d = pd.read_csv(OUT / "q3/student_local_points.csv", parse_dates=["time"])
    cases = table("q3_cases").query("fold == 'Local'")
    delta = cases.Ridge - cases.OneDay
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 6.1), sharex=True, layout="constrained")
    for i, index in enumerate([delta.idxmax(), delta.idxmin()]):
        case = cases.loc[index]
        day = pd.Timestamp(case.date)
        chosen = d[(d.site == case.site) & (d.time.dt.normalize() == day)]
        shown = chosen[(chosen.time.dt.hour >= 6) & (chosen.time.dt.hour <= 18)].iloc[:49]
        axes[0, i].set_title(f"{case.site} 站    {day:%m 月 %d 日}    /    "
                             f"nMAE 变化 {-delta[index]:+.3f} 个百分点", loc="left", fontsize=12)
        plot_series(axes[0, i], shown, [("lmd_ghi", "实测", NAVY, "-"),
                    ("nwp_ghi", "预报", BLUE, "--")], "辐照度（W/m²）")
        plot_series(axes[1, i], shown, [("power_mw", "实测", NAVY, "-"),
                    ("Ridge", "原版岭回归", RUST, "--"),
                    ("OneDay", "本文模型", TEAL, "-")], "功率（MW）")
        axes[1, i].set_xticks(range(0, 49, 12), ["06:00", "09:00", "12:00", "15:00", "18:00"])
    save(fig, "05_cases")
