"""报告共用的配色、中文字体、坐标轴和图表读写。"""
from project import FIGURES, TABLES

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

NAVY = "#182F46"
BLUE = "#3164B0"
TEAL = "#008477"
RUST = "#C45429"
SLATE = "#63788B"
PALE = "#E5EAF0"


def setup():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    for family in ["Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                   "PingFang SC", "SimHei", "WenQuanYi Zen Hei"]:
        if family in installed:
            break
    else:
        raise RuntimeError("绘图需要中文字体。请安装微软雅黑或 Noto Sans CJK SC。")
    mpl.rcParams.update({
        "font.family": family, "font.size": 11, "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": "#BBC9D4", "axes.labelcolor": SLATE, "axes.axisbelow": True,
        "axes.titlecolor": NAVY, "text.color": NAVY, "xtick.color": SLATE,
        "ytick.color": SLATE, "ytick.major.size": 0, "grid.color": PALE,
        "legend.frameon": False, "legend.fontsize": 10, "axes.titlepad": 12,
        "axes.titlesize": 13, "axes.titleweight": "bold", "savefig.dpi": 155,
    })


def table(name):
    return pd.read_csv(TABLES / (name + ".csv"))


def save(fig, name):
    fig.savefig(FIGURES / (name + ".png"), bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def plot_series(ax, frame, config, label, upper=True):
    for y, name, color, style in config:
        ax.plot(np.arange(len(frame)), frame[y], color=color, label=name,
                lw=2.15 if color == NAVY else 1.85, ls=style,
                zorder=4 if color == NAVY else 3)
    ax.set_xlim(0, len(frame)-1)
    ax.set_ylim(0, frame[[c[0] for c in config]].max().max() * (1.24 if upper else 1.1))
    ax.set_ylabel(label)
    ax.grid(axis="y")
    if upper:
        ax.legend(ncol=len(config), loc="upper center", columnspacing=1.5)


def station_ticks(ax, frame):
    positions = [0, 13, 25, 37, 49, 61, 73, 85, 95]
    stamps = frame.ds.iloc[positions]
    labels = [d.strftime("%m/%d\n%H:%M") if i in (0, 2, 8) else d.strftime("\n%H:%M")
              for i, d in enumerate(stamps)]
    ax.set_xticks(positions, labels)


POWER_LINES = [("y", "实测功率", NAVY, "-"),
               ("SeasonalNaive", "SeasonalNaive", RUST, "--"),
               ("AutoRidge", "AutoRidge", TEAL, "-")]
