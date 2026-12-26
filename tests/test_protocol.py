"""针对数据泄漏、两种后处理的输入一致性和实验报告进行防回归测试。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from src import NAMES, ROOT
from src.engine.evaluation import freeze_config, infer_test, sweep
from src.metrics.counting import paired_interval
from src.metrics.detection import aggregate, match
from src.metrics.sensitivity import retained_rows
from src.postprocess.nms import suppress
from src.reporting.analysis import changes
from src.reporting.cases import choose_errors
from src.utils.io import config
from verify import check_timing


class ProtocolTests(unittest.TestCase):
    def test_negative_recheck_cannot_remove_positive_or_stacked(self):
        r = dict(id="a", source="lvis", member="folder/1.jpg", labels=[], split="test", overlap=False)
        positive = dict(r, id="b", member="folder/2.jpg", labels=[[0, 0.5, 0.5, 0.2, 0.2]])
        truth = dict(rows=[r, positive], scenes={"a": {"stacked": "0"}, "b": {"stacked": "0"}})
        flag = dict(id="a", source="lvis", filename="1.jpg")
        self.assertEqual(retained_rows(truth, [flag]), [positive])
        for invalid in (
            [],
            [flag, flag],
            [dict(flag, id="b", filename="2.jpg")],
            [dict(flag, filename="2.jpg")],
            [dict(flag, id="absent")],
        ):
            with self.assertRaises(ValueError):
                retained_rows(truth, invalid)
        truth["scenes"]["a"]["stacked"] = "1"
        with self.assertRaises(ValueError):
            retained_rows(truth, [flag])

    def test_resume_sampler_order(self):
        from src.engine.training import replay_sampler
        from ultralytics.data.build import InfiniteDataLoader

        class Order:
            max_buffer_length = 8

            def __init__(self):
                self.buffer = []

            def __len__(self):
                return 36

            def load_image(self, i):
                self.buffer.append(i)

            def __getitem__(self, i):
                return i

        def loader():
            return InfiniteDataLoader(
                Order(),
                batch_size=4,
                shuffle=True,
                num_workers=0,
                generator=torch.Generator().manual_seed(42),
            )

        for completed in (1, 3, 4, 7):
            normal, restart = loader(), loader()
            for epoch in range(completed):
                if epoch == 3:
                    normal.reset()
                last = torch.cat(list(normal))
            replay_sampler(restart, completed, 3)
            if completed < 3:
                self.assertEqual(restart.dataset.buffer, last[-7:].tolist())
            if completed == 3:
                normal.reset()
            if completed >= 3:
                restart.reset()
            self.assertEqual(torch.cat(list(normal)).tolist(), torch.cat(list(restart)).tolist())

    def test_grid_rejects_test_images(self):
        with self.assertRaises(ValueError):
            sweep(config(), [{"split": "test"}], "baseline", None)
        with self.assertRaises(ValueError):
            infer_test(config(), [{"split": "train"}], "baseline", None, None, None)

    def test_freeze_two_networks(self):
        def trials(cfg, rows, variant, model):
            self.assertEqual([r["split"] for r in rows], ["val"])
            scores = [0.4, 0.6, 0.45] if variant == "baseline" else [0.55, 0.5, 0.65]
            return [
                dict(sigma=s, map50=value, mae=i)
                for i, (s, value) in enumerate(zip([0.3, 0.5, 0.7], scores))
            ]

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            cfg = dict(config(), runs=tmp)
            with (
                patch("src.engine.evaluation.Detector"),
                patch("src.engine.evaluation.sweep", side_effect=trials),
            ):
                rows = [{"split": "val"}, {"split": "test"}]
                frozen = freeze_config(cfg, rows, "manifest", {"a": "A"})
                self.assertEqual(frozen["post"]["sigma"], 0.5)
            self.assertEqual(frozen, freeze_config(cfg, rows, "manifest", {"a": "A"}))
            with self.assertRaises(ValueError):
                freeze_config(cfg, rows, "manifest", {"a": "B"})

    def test_config_overrides(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / "覆盖.yaml"
            for k, x in (
                ("post", {"sigma": float("inf")}),
                ("train", {"batch": 0}),
                ("occlusion", {"probability": 1.3}),
                ("tune", {"sigmas": [0]}),
                ("post", {"floor": 0.3}),
            ):
                path.write_text(yaml.safe_dump({k: x}), encoding="utf8")
                with self.assertRaises(ValueError):
                    config(path)
            path.write_text("train:\n  batch: 2", encoding="utf8")
            self.assertEqual(config(path)["train"]["batch"], 2)
            self.assertEqual(config(path)["train"]["nbs"], 64)

    def test_ap_floor_preserves_count_candidates(self):
        torch.manual_seed(42)
        sample = torch.rand((1, 4 + len(NAMES), 200))
        sample[:, :4] *= 100
        sample[:, 4:] **= 13
        post = config()["post"]
        for mode in ("nms", "soft"):
            full = suppress(sample, mode, post, 0.001)
            for cut in (0.18, 0.25):
                check = suppress(sample, mode, post, cut)
                np.testing.assert_allclose(full[full[:, 4] >= cut], check)

    def test_dense_more_than_300(self):
        n = 466
        sample = torch.zeros(1, 16, n)
        sample[0, 0] = torch.arange(n) * 4 + 2
        sample[0, 1:4] = 2
        sample[0, 4] = 0.88
        for mode in ("nms", "soft"):
            boxes = suppress(sample, mode, config()["post"], 0.25)
            self.assertEqual(len(boxes), n)

    def test_all_error_types_balance(self):
        truth = [[0, 0, 90, 90, 1, 0], [150, 0, 240, 90, 1, 2], [300, 0, 390, 90, 1, 3]]
        pred = [truth[0], truth[0], [150, 0, 240, 90, 0.8, 1], [600, 0, 690, 90, 0.5, 1]]
        result = match(pred, truth, 0.25)
        self.assertEqual(result["errors"], dict(tp=1, miss=1, confused=1, spurious=1, duplicate=1))
        totals = aggregate([result], 0.25)
        self.assertEqual(totals["fp"], 3)
        self.assertEqual(totals["fn"], 2)

    def test_cluster_bootstrap(self):
        sample = paired_interval([2, -2, 5], [1, 1, 1], 2000, 42, ["a", "a", "b"])
        self.assertEqual(sample["groups"], 2)
        self.assertEqual(sample["mean"], 2)
        self.assertEqual((sample["low"], sample["high"]), (1, 4))

    def test_error_selection(self):
        image = dict(
            id="one",
            target="3",
            raw="2",
            raw_error="-1",
            corrected="3",
            corrected_error="0",
            miss="1",
            spurious="0",
            duplicate="0",
            confused="0",
        )
        selection = choose_errors(dict(A=[image], D=[image]))
        self.assertEqual([r[0] for r in selection], ["miss", "rescue"])
        self.assertIn("2 张误差减小", changes([3, 2, 1], [2, 0, 2]))

    def test_fps_validation(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp)
            speed = {}
            for k in "ABCD":
                speed[k] = dict(fps=50, rounds=[dict(fps=50)])
                (path / f"{k}_timing.csv").write_text(
                    "id,repeat,preprocess_ms,forward_ms,post_ms,total_ms\na,1,2,14,4,20\n", encoding="utf8"
                )
            check_timing(path, speed, ["a"])
            speed["A"]["fps"] = 51
            with self.assertRaises(ValueError):
                check_timing(path, speed, ["a"])
