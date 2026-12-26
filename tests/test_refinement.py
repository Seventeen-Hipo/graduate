"""第二阶段的初始化、训练采样、融合与选参隔离。"""

import unittest

import numpy as np
import torch

from src.engine.calibration import count_grid, evaluate_counts, select_recipe
from src.engine.inference import combine_views
from src.engine.refinement import repeat_indices, validation
from src.metrics.ap_interval import weighted_ap50
from src.metrics.detection import aggregate, match
from src.models.detector import ResidualCBAM, attach_cbam, build
from src.postprocess.boxes import as_boxes
from src.postprocess.fusion import calibrated_counts, contextual_scores, fuse, unflip
from src.utils.io import config


P = config()["post"]


class RefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_identity_before_training(self):
        torch.manual_seed(42)
        block = ResidualCBAM(32)
        x = torch.randn(2, 32, 7, 7)
        y = block(x)
        self.assertTrue(torch.equal(y, x))
        y.square().mean().backward()
        for layer in (block.shared[-1], block.spatial):
            self.assertGreater(float(layer.weight.grad.abs().sum()), 0)
        with torch.no_grad():
            model = build("baseline").eval()
            image = torch.rand(1, 3, 96, 128)
            old = model(image)[0]
            attach_cbam(model, residual=True)
            self.assertTrue(torch.equal(old, model.eval()(image)[0]))

    def test_repeat_by_images(self):
        labels = [dict(cls=np.array(nums)) for nums in ([], [0], [0], [0], [0, 1, 1, 1])]
        ids = repeat_indices(labels, 4, 3)
        self.assertEqual(ids, [0, 1, 2, 3, 4, 4])
        self.assertEqual(repeat_indices(labels, 1000, 2), [0, 1, 1, 2, 2, 3, 3, 4, 4])

    def test_double_flip_and_class_votes(self):
        boxes = as_boxes([[0, 1, 81, 40, 0.9, 0], [0, 1, 81, 40, 0.7, 1]])
        flipped = unflip(boxes, 201)
        np.testing.assert_allclose(flipped[0, :4], [120, 1, 201, 40])
        inv = unflip(flipped, 201)
        np.testing.assert_array_equal(inv, boxes)
        merged = combine_views({640: boxes, -640: inv}, dict(views=[640, -640], iou=0.5, context=0), P)
        np.testing.assert_allclose(merged, boxes, atol=1e-5)
        self.assertEqual(fuse([as_boxes([]), as_boxes([])], P, 0.5).shape, (0, 6))

    def test_duplicate_only_one_vote(self):
        a = as_boxes([[0, 1, 81, 40, 0.9, 0], [1, 1, 81, 40, 0.8, 0]])
        b = as_boxes([[120, 1, 201, 40, 0.6, 0]])
        out = fuse([a, b], P, 0.5)
        self.assertEqual(len(out), 2)
        np.testing.assert_allclose(out[:, 4], [0.9 * 0.625, 0.6 * 0.625])
        np.testing.assert_allclose(fuse([a], P, 0.7), a)
        separate = contextual_scores(as_boxes([[0, 0, 10, 10, 0.9, 0], [1, 1, 9, 9, 0.2, 1]]), 0.5, 0.001)
        self.assertLess(separate[1, 4], 0.2)

    def test_no_selection_on_test(self):
        rows = [dict(split="test", labels=[], overlap=True)]
        for fn, args in (
            (select_recipe, ({}, rows, "id", "weights")),
            (validation, (None, {}, rows, "cpu")),
            (count_grid, (rows, [as_boxes([])])),
        ):
            with self.assertRaises(ValueError):
                fn(*args)

    def test_weighted_ap_matches_expanded_draws(self):
        a = as_boxes([[0, 0, 10, 10, 0.7, 0]])
        b = as_boxes([[0, 0, 10, 10, 0.8, 0], [20, 0, 30, 10, 0.55, 1]])
        rec = [match(a, a, 0.25), match(b, b[1:], 0.25), match([], a, 0.25)]
        weights = np.array([[1, 1, 1], [2, 1, 0], [0, 1, 2], [2, 0, 1], [0, 0, 3]], dtype=np.int32)
        scores, present = weighted_ap50(rec, weights)
        for i, w in enumerate(weights):
            expanded = [r for r, n in zip(rec, w) for _ in range(n)]
            direct = aggregate(expanded, 0.25)
            self.assertEqual(present[i], direct["nc_present"])
            self.assertAlmostEqual(direct["map50"], scores[i])

    def test_calibration_matches_scalar(self):
        rows = [dict(split="val", overlap=i % 2 == 0, labels=[0] * i) for i in range(16)]
        outputs = [as_boxes([[0, 0, 1, 1, s, 0] for s in np.linspace(0.9, 0.1, i)]) for i in range(16)]
        for choice in count_grid(rows, outputs) + count_grid(rows, outputs, density=True):
            check = evaluate_counts(rows, outputs, choice)
            self.assertEqual(check, {k: choice[k] for k in check})
        a = as_boxes([[0, 0, 1, 1, s, 0] for s in [0.5, 0.25, 0.20, 0.15]])
        self.assertEqual([len(x) for x in calibrated_counts(a, dict(base=0.2, slope=0), 0.25)], [2, 2, 3])
