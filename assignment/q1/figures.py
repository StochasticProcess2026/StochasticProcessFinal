"""第一题插图。横轴按预测目标时刻对齐，历史曲线不做平滑。"""
from datetime import timedelta

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from plotting import BLUE, NAVY, PALE, POWER_LINES, RUST, SLATE, TEAL, plot_series, save, station_ticks


def draw_window(origin, frame):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True, layout="constrained")
    previous = [("earlier", "前天同期（48 小时前）", BLUE, "-"),
                ("previous", "昨天同期（24 小时前）", RUST, "--")]
    ymax = 1.26 * frame[["earlier", "previous", "y", "AutoRidge"]].to_numpy().max()
    example = frame.index[frame.ds.dt.strftime("%H:%M") == "06:15"][0]
    for ax, lines in zip(axes, (previous, POWER_LINES)):
        plot_series(ax, frame, lines, "功率（原表单位）")
        ax.set_ylim(0, ymax)
        ax.axvline(example, ymax=.83, ls=":", color=SLATE, lw=1.2)
        for key, _, color, _ in lines:
            ax.scatter(example, frame.at[example, key], s=35, color=color,
                       edgecolors="white", linewidths=0.9, zorder=5)
    axes[0].set_title("历史实测功率  /  按下图的预测时刻对齐", loc="left")
    axes[1].set_title(f"实测与预测  /  {origin:%Y-%m-%d %H:%M} 起报，竖线标出次日 06:15", loc="left")
    station_ticks(axes[1], frame)
    save(fig, "01_rolling")


def draw_workflow(start, inner_count):
    """上半图按日列出前三次测试，下半图区分参数搜索、排名、评分。"""
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set(xlim=(-2, 10), ylim=(-0.1, 5.7))
    ax.axis("off")
    ax.text(-2, 5.35, "测试的前三次起报：每天前移 96 点，用刚观测到的功率更新历史",
            size=14, weight="bold")
    ax.text(-2, 4.9, "每格代表 24 小时，列名为该段的结束日期（17:30）。蓝色为 AutoRidge 的 7 天历史。",
            color=SLATE, size=10.5)
    for col in range(10):
        date = start + timedelta(days=col-6)
        ax.text(col+.5, 4.47, f"{date:%m/%d}", ha="center", size=10)
    for row in range(3):
        y = 3.72 - row*.62
        origin = start + timedelta(days=row)
        ax.text(-2, y+.26, f"{origin:%m/%d} 起报", va="center", weight="bold")
        for col in range(10):
            label, bg, fg = ("已移出", "#F3F5F8", SLATE) if col < row else ("未来", PALE, SLATE)
            if row <= col < row+7:
                label, bg, fg = ("新实测" if row and col == row+6 else "实测"), "#DCEBFB", BLUE
            elif col == row+7:
                label, bg, fg = "预测", RUST, "white"
            ax.add_patch(Rectangle((col+.02, y), .96, .52, color=bg, linewidth=0))
            ax.text(col+.5, y+.26, label, color=fg, ha="center", va="center", size=10)
    ax.text(-2, 1.92, "路线 B：训练段调参，验证段给模型排名，测试段评估预测误差", size=14, weight="bold")
    stages = [(BLUE, "训练  /  9,481 点", "SeasonalNaive 固定周期", f"AutoRidge 内部滚动 {inner_count} 窗"),
              (TEAL, "验证  /  3,160 点", "按验证 MAE 升序排名", "保留两种方法进入测试"),
              (NAVY, "测试  /  3,161 点", "测试前合并训练、验证段拟合", "冻结系数，评估 32 个窗口")]
    for i, (color, title, line1, line2) in enumerate(stages):
        x = -2 + 4.2*i
        ax.plot([x, x+3.6], [1.62, 1.62], color=color, lw=2.3)
        ax.text(x, 1.21, title, color=color, weight="bold")
        ax.text(x, .73, line1, size=10.5)
        ax.text(x, .32, line2, size=10.5)
        if i < 2:
            ax.annotate("", xy=(x+4.08, 1.62), xytext=(x+3.7, 1.62),
                        arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.5))
    save(fig, "01_workflow")
