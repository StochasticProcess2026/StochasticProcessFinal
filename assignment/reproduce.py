"""不加参数依次复现第一、二题；指定 q1/q2 只运行对应题目。"""
import argparse
import subprocess
import sys

from project import ROOT

ENTRIES = {"q1": "q1/rolling.py", "q2": "q2/rolling.py"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", choices=ENTRIES)
    question = parser.parse_args().question
    for key, script in ENTRIES.items():
        if question is None or key == question:
            print(f"\n> {script}", flush=True)
            subprocess.run([sys.executable, script], cwd=ROOT, check=True)
    print(f"{question or '第一、二题'} 复现完成。")
