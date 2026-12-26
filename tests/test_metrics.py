"""人工可算的小样本用于检验 AP、混淆矩阵、计数及配对抽样。"""

import unittest
from pathlib import Path
import tempfile

import numpy as np

from src import ROOT
from src.metrics.counting import measure, paired_interval
from src.metrics.detection import aggregate, match
from src.metrics.experiment import GROUPS, recompute
from src.postprocess.boxes import as_boxes
from src.utils.io import config

GT = [0, 0, 100, 100, 1, 0]


class MetricTests(unittest.TestCase):
    def test_perfect_and_empty(self):
        records = [match([GT], [GT], 0.25), match([], [], 0.25)]
        v = aggregate(records, 0.25, True)
        self.assertEqual(v["tp"], 1)
        self.assertEqual(v["map"], 1)
        self.assertEqual(v["f1"], 1)
        self.assertEqual(v["nc_present"], 1)
        self.assertEqual(aggregate([match([], [GT], 0.25)], 0.25)["map50"], 0)
        self.assertIsNone(aggregate([match([], [], 0.25)], 0.25)["map50"])

    def test_one_to_one_and_score_order(self):
        # 高分误检在前，后续较低分正确框仅参与 AP。
        det = [[0, 0, 100, 100, 0.2, 0], [200, 0, 300, 100, 0.9, 0]]
        record = match(det, [GT], 0.25)
        v = aggregate([record], 0.25)
        self.assertEqual(v["map50"], 0.5)
        self.assertEqual((v["tp"], v["fp"], v["fn"]), (0, 1, 1))
        v = match([GT, GT], [GT], 0.25)
        self.assertEqual(v["errors"]["duplicate"], 1)
        self.assertEqual(v["cm"][12, 0], 1)

    def test_iou_thresholds(self):
        r = match([[0, 0, 50, 100, 0.9, 0]], [GT], 0.25)
        self.assertEqual(int(r["hits"].sum()), 1)
        self.assertAlmostEqual(aggregate([r], 0.25)["map"], 0.1)

    def test_confusion(self):
        r = match([[0, 0, 100, 100, 0.95, 2]], [GT], 0.25)
        self.assertEqual(r["cm"][0, 2], 1)
        self.assertEqual(r["errors"]["confused"], 1)
        self.assertEqual(aggregate([r], 0.25)["map50"], 0)

    def test_count_class_cancellation(self):
        errors = np.zeros((2, 12))
        errors[0, :2] = [-1, 1]
        errors[1, 0] = 2
        result = measure(errors)
        self.assertEqual(result["mae"], 1)
        self.assertAlmostEqual(result["rmse"], 2**0.5)
        self.assertEqual(result["exact"], 0)
        self.assertEqual(result["total_exact"], 0.5)
        self.assertAlmostEqual(result["class_mae"], 4 / 24)

    def test_paired(self):
        ci = paired_interval([-1, 2], [0, 1], 2000, 42, ["a", "b"])
        self.assertEqual((ci["mean"], ci["low"], ci["high"]), (1, 1, 1))
        self.assertIsNone(paired_interval([], [], 10, 42))
        with self.assertRaises(ValueError):
            paired_interval([1], [], 10, 42)

    def test_four_way_replay(self):
        rows = [
            dict(
                id="X",
                source="fruits",
                group="X",
                overlap=False,
                size=[100, 100],
                labels=[[0, 0.5, 0.5, 1, 1]],
            )
        ]
        scenes = {"X": dict(scene="普通", quality="reviewed", stacked="0")}
        # 在项目所在卷测试文件原子替换，规避 Windows 虚拟临时盘的跨卷重命名。
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            target = Path(folder)
            (target / "raw").mkdir()
            for k in GROUPS:
                np.savez_compressed(target / "raw" / (k + ".npz"), X=as_boxes([GT]))
            cfg = config()
            results = recompute(
                cfg, rows, scenes, {"post": cfg["post"]}, {k: {"fps": 1.0} for k in GROUPS}, target
            )
            self.assertEqual(results["groups"]["D"]["all"]["detection"]["map50"], 1)
            self.assertIsNone(results["paired"]["A-D"])
