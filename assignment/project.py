"""实验目录和运行环境。提交给评测机的 solution.py 不依赖本文件。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
REPORT = ROOT.parent / "报告"
TABLES = REPORT / "tables"
FIGURES = REPORT / "figures"
UPSTREAM = ROOT.parent / "packages" / "energy-expert"
Q3 = ROOT / "q3"

for path in (OUT / "q1", OUT / "q2", OUT / "q3", TABLES, FIGURES):
    path.mkdir(parents=True, exist_ok=True)
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["MPLCONFIGDIR"] = str(OUT / "matplotlib")
os.environ["NUMBA_CACHE_DIR"] = str(OUT / "numba")
os.environ["PYTHONUTF8"] = "1"


def save_table(frame, name):
    """只导出汇总结果。逐点预测与原始标签保留在本地 outputs 中。"""
    frame.to_csv(TABLES / f"{name}.csv", index=False, float_format="%.9f",
                 encoding="utf-8-sig")
