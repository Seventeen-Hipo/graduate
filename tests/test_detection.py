"""框衰减、重复计数、坐标还原以及 CBAM 的单元测试。"""

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from src import NAMES
from src.engine.inference import letterbox, project
from src.models.detector import CBAM, build, load
from src.postprocess.boxes import as_boxes, ground_truth
from src.postprocess.counting import correct, counts, summary
from src.postprocess.nms import gaussian_soft_nms, suppress
from src.utils.drawing import result_image
from src.utils.io import config, imread, imwrite

P = config()["post"]


def box(x, conf, c=0, y=0):
    return [x, y, x + 100, y + 100, conf, c]


class DetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_cbam_gradients(self):
        torch.manual_seed(42)
        block = CBAM(512)
        x = torch.rand(2, 512, 20, 20, requires_grad=True)
        y = block(x)
        self.assertEqual(x.shape, y.shape)
        self.assertEqual(sum(p.numel() for p in block.parameters()), 32866)
        y.mean().backward()
        for p in [x, *block.parameters()]:
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_network_state_dict_roundtrip(self):
        with tempfile.TemporaryDirectory() as d, torch.inference_mode():
            path = Path(d) / "测试.pt"
            for variant in ("baseline", "cbam"):
                m = build(variant).eval()
                x = torch.rand(1, 3, 96, 96)
                y = m(x)[0]
                torch.save(
                    dict(
                        variant=variant,
                        names=NAMES,
                        epoch=1,
                        manifest="unit",
                        fitness=0.0,
                        params=0,
                        ema=m.state_dict(),
                    ),
                    path,
                )
                restored, _ = load(path, "cpu")
                torch.testing.assert_close(y, restored(x)[0])
                self.assertEqual(y.shape[1], 4 + len(NAMES))

    def test_chinese_letterbox(self):
        img = np.zeros((101, 241, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "测试 图片.png"
            imwrite(path, img)
            arr, geom = letterbox(imread(path), 640)
        self.assertEqual(arr.shape, (640, 640, 3))
        sy, sx, t, left, h, w = geom
        b = project(as_boxes([[left, t, left + w * sx, t + h * sy, 0.8, 0], [0, 0, 1, 2, 0.9, 1]]), geom)
        self.assertEqual(b.shape, (1, 6))
        np.testing.assert_allclose(b[0, :4], [0, 0, 241, 101], atol=1e-4)
        gt = ground_truth(dict(size=[100, 200], labels=[[1, 0.5, 0.5, 1, 1]]))
        np.testing.assert_allclose(gt[0], [0, 0, 200, 100, 1, 1])

    def test_gaussian_class_and_resort(self):
        data = as_boxes([box(0, 0.9), box(0, 0.87), box(0, 0.8, 1), box(200, 0.7)])
        result = gaussian_soft_nms(data)
        np.testing.assert_allclose(result[:, 4], [0.9, 0.8, 0.7, 0.87 * math.exp(-2)], rtol=1e-5)
        self.assertAlmostEqual(float(data[1, 4]), 0.87)
        self.assertEqual(gaussian_soft_nms([]).shape, (0, 6))
        self.assertEqual(len(gaussian_soft_nms(data, max_det=1)), 1)
        self.assertEqual(len(gaussian_soft_nms(data, floor=0.18)), 3)

    def test_no_double_nms(self):
        x = torch.zeros(1, 16, 4)
        x[0, :4, :] = torch.tensor([[50, 51, 50, 300], [50] * 4, [100] * 4, [100] * 4])
        x[0, 4, [0, 1, 3]] = torch.tensor([0.9, 0.8, 0.25])
        x[0, 5, 2] = 0.7
        copy = x.clone()
        self.assertEqual(len(suppress(x, "nms", P, 0.25)), 3)
        self.assertEqual(len(suppress(x, "soft", P, 0.001)), 4)
        torch.testing.assert_close(x, copy)

    def test_empty_and_categories(self):
        self.assertEqual(summary([])["total"], 0)
        self.assertEqual(len(summary([])["counts"]), 12)
        for b in correct([], P):
            self.assertEqual(b.shape, (0, 6))
        self.assertEqual(counts([box(0, 0.99, 11)])[11], 1)
        with self.assertRaises(ValueError):
            counts([box(0, 0.99, 12)])

    def test_legend_and_coordinates(self):
        image = np.full((150, 370, 3), 100, dtype=np.uint8)
        blank = result_image(image, [], counting=True, before=0)
        np.testing.assert_array_equal(blank[:150], image)
        dense = result_image(image, [box(i * 20, 0.85, i) for i in range(12)], counting=False)
        self.assertEqual(dense.shape[1:], image.shape[1:])
        self.assertGreater(len(dense), len(blank))

    def test_correction(self):
        boxes = [
            box(0, 0.95),
            box(2, 0.8),
            box(0, 0.7, 1),
            box(50, 0.20),
            box(52, 0.19),
            box(50, 0.17, 1),
            box(220, 0.21),
            box(280, 0.24, 4),
        ]
        raw, dedup, final = correct(boxes, P)
        self.assertEqual((len(raw), len(dedup), len(final)), (3, 2, 3))
        self.assertEqual(counts(final).tolist(), [2, 1] + [0] * 10)

    def test_rescue_requires_neighbor_and_does_not_chain(self):
        boxes = [box(0, 0.25), box(70, 0.19), box(140, 0.18), box(70, 0.18, 1)]
        self.assertEqual([len(v) for v in correct(boxes, P)], [1, 1, 2])
        self.assertEqual(len(correct([box(0, 0.24), box(70, 0.23)], P)[2]), 0)
