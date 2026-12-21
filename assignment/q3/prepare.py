"""从学生包提取数据，核验老师的脚本，在独立目录复跑原始基线。"""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project import OUT, Q3, ROOT

TRAIN_SHA = "31688eb558c9122e65b9626cdd1c464d13d767d589b6823dc4428dcb6df8b30a"
ARCHIVE = ROOT.parent / "课程资料" / "Wanxiang_PV_Student.zip"


def prepare():
    train = Q3 / "train.csv"
    if ARCHIVE.is_file():
        with ZipFile(ARCHIVE) as package:
            for original, local in (("run.py", "run.py"), ("solution.py", "baseline.py")):
                if package.read(original) != (Q3 / local).read_bytes():
                    raise ValueError(f"{local} 与学生包原件不一致")
            if not train.exists():
                raw = package.read("train.csv")
                if hashlib.sha256(raw).hexdigest() != TRAIN_SHA:
                    raise ValueError("请检查学生包版本")
                train.write_bytes(raw)
    if not train.is_file():
        raise FileNotFoundError("请提供 课程资料/Wanxiang_PV_Student.zip 或 assignment/q3/train.csv")
    if hashlib.sha256(train.read_bytes()).hexdigest() != TRAIN_SHA:
        raise ValueError("train.csv 的内容与本次课程版本不同，请核对文件")

    # run.py 直接 import solution，所以把原始解复制到临时目录，避免改写提交版。
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        for name in ("run.py", "train.csv"):
            shutil.copyfile(Q3 / name, Path(temp) / name)
        shutil.copyfile(Q3 / "baseline.py", Path(temp) / "solution.py")
        result = subprocess.check_output([sys.executable, "run.py"], cwd=temp, text=True)
    (OUT / "q3/baseline.txt").write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    prepare()
