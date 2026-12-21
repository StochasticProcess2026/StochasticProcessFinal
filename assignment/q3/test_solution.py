"""提交前的接口和信息边界检查。不会使用、构造或估算教师的真实盲测分数。"""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project import OUT, Q3
import numpy as np
import pandas as pd

import evaluate
import solution


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = evaluate.data()
        with patch.object(pd, "read_csv", side_effect=AssertionError("Unexpected file read")):
            cls.model = solution.fit(cls.df)
        cls.examples = []
        for _, frame in cls.df.groupby("site"):
            block = frame.iloc[-768:]
            cls.examples.append((block.iloc[:672].copy(),
                                 block.iloc[672:][evaluate.FORECAST].copy()))

    def test_independent_and_ordered(self):
        # 交错使用三个站。输入、树模型、转换系数及重复输出不能因中间样本而改变。
        original = self.model["corrector"].model_to_string()
        coefs = {k: v.copy() for k, v in self.model["coeffs"].items()}
        seen = {}
        for i in [0, 1, 2, 1, 0, 2]:
            h, f = self.examples[i]
            h0, f0 = h.copy(), f.copy()
            with patch.object(pd, "read_csv", side_effect=AssertionError("Unexpected file read")):
                y = solution.predict(self.model, h, f)
                reverse = solution.predict(self.model, h.iloc[::-1], f.iloc[::-1])
            self.assertEqual(y.shape, (96,))
            self.assertTrue(np.isfinite(y).all())
            self.assertTrue(((y >= 0) & (y <= f.capacity_mw.to_numpy())).all())
            np.testing.assert_array_equal(y[f.nwp_ghi.to_numpy() == 0], 0)
            np.testing.assert_allclose(y, reverse[::-1])
            np.testing.assert_array_equal(y, seen.setdefault(i, y.copy()))
            pd.testing.assert_frame_equal(h, h0)
            pd.testing.assert_frame_equal(f, f0)
        self.assertEqual(original, self.model["corrector"].model_to_string())
        for site in coefs:
            np.testing.assert_array_equal(self.model["coeffs"][site], coefs[site])

    def test_history_alignment(self):
        # 修改一个训练日的实测曲线，该日及其之前的任何特征都不应发生改变。
        g = self.df[self.df.site == "A"].iloc[:96*24]
        past = g.lmd_ghi.to_numpy().reshape(-1, 96)[:-1]
        nwp = g.nwp_ghi.to_numpy().reshape(-1, 96)[7:]
        temp = g.nwp_temp.to_numpy().reshape(-1, 96)[7:]
        altered = past.copy()
        altered[12] *= 0.2
        for memory in (0, 1, 7):
            a = solution.features(nwp, temp, past, memory)[0]
            b = solution.features(nwp, temp, altered, memory)[0]
            changed = np.flatnonzero((a != b).any(axis=(1, 2))) + 7
            np.testing.assert_array_equal(changed, np.arange(13, 13+memory))

    def test_offline_driver(self):
        # 仅检查有参 run.py 的文件接口。将公开片段的日期平移一年，绝不作为验证样本计分。
        histories, futures = [], []
        for site, g in self.df.groupby("site"):
            for i in range(12):
                cid = f"{site}{i+1:02d}"
                block = g.iloc[768*i:768*(i+1)].copy()
                block["time"] += pd.Timedelta(days=365)
                histories.append(block.iloc[:672].assign(case_id=cid))
                futures.append(block.iloc[672:][evaluate.FORECAST].assign(case_id=cid))
        expected = pd.concat(futures, ignore_index=True)
        with tempfile.TemporaryDirectory(dir=OUT) as folder:
            path = Path(folder)
            pd.concat(histories).to_csv(path / "history.csv", index=False)
            expected.to_csv(path / "forecast.csv", index=False)
            output = path / "prediction.csv"
            subprocess.run([sys.executable, "run.py", str(path), str(output)], cwd=Q3, check=True)
            result = pd.read_csv(output, parse_dates=["time"])
        self.assertEqual(list(result), ["case_id", "time", "prediction_mw"])
        self.assertEqual(len(result), 36*96)
        pd.testing.assert_frame_equal(result[["case_id", "time"]], expected[["case_id", "time"]])
        self.assertTrue(np.isfinite(result.prediction_mw).all())
        self.assertTrue(result.prediction_mw.between(0, expected.capacity_mw).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
