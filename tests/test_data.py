"""标注、分层、数据隔离及增强的边界条件。"""

import copy
import random
import unittest

import numpy as np
import torch

from src.data.augment import occlude
from src.data.prepare import max_overlap, partition
from src.data.scan import Union, features, parse


class DataTests(unittest.TestCase):
    def test_mapping_duplicates_and_rounding(self):
        good = "1 0.5 0.5 1.000001 1"
        labels, dup = parse(f"{good}\n{good}\n0 0.5 0.5 1 1\n", 2, {1: 7})
        self.assertEqual(labels, [[7, 0.5, 0.5, 1, 1]])
        self.assertEqual(dup, 1)
        self.assertEqual(parse("", 2, {1: 7}), ([], 0))

    def test_invalid(self):
        for line in [
            "-1 .5 .5 1 1",
            "2 .5 .5 1 1",
            "0 .5 .5 -1 1",
            "1 .5 .5 1",
            "0 nan .5 .1 .5",
            "0 .5 .5 .1 inf",
            "0 .1 .5 .4 .2",
            "0 .5 .5 .1 0",
            "0 .5 .5 .5 .5 .5",
        ]:
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse(line, 2, {0: 0, 1: 1})

    def test_overlap_same_class_only(self):
        box = [0, 0.5, 0.5, 0.4, 0.4]
        self.assertEqual(max_overlap([]), 0)
        self.assertEqual(max_overlap([box, [1, *box[1:]]]), 0)
        self.assertAlmostEqual(max_overlap([box, box]), 1)

    def test_group_merge(self):
        u = Union("abcde")
        u.join("d", "e")
        u.join("b", "c", "d")
        self.assertEqual(u.root("e"), "b")
        self.assertNotEqual(u.root("a"), u.root("b"))

    def test_flip_hashes(self):
        img = np.random.default_rng(1).integers(0, 255, (32, 32, 3), dtype=np.uint8)
        h1, _ = features(img)
        h2, _ = features(img[:, ::-1])
        self.assertIn(h1[0], h2)

    def test_split_reproducible(self):
        inputs = [
            dict(
                id=str(i),
                group=str(i // 2 if i < 10 else i),
                source="fruits" if i % 2 else "lvis",
                labels=[[i % 3, 0.5, 0.5, 0.1, 0.1]],
                overlap=False,
                augmented=i < 4,
            )
            for i in range(100)
        ]
        for fixed in (None, {str(j) for j in range(90, 100)}):
            a, b = copy.deepcopy(inputs), copy.deepcopy(inputs)
            partition(a, [0.7, 0.2, 0.1], 42, fixed)
            partition(b, [0.7, 0.2, 0.1], 42, fixed)
            self.assertEqual(a, b)
            self.assertEqual(len([r for r in a if r["split"] == "test"]), 10)
            groups = {}
            for r in a:
                self.assertEqual(r["split"], groups.setdefault(r["group"], r["split"]))
                if r["augmented"]:
                    self.assertEqual(r["split"], "train")
        with self.assertRaises(ValueError):
            partition(inputs, [0.7, 0.2, 0.1], 42, {"8"})

    def test_occlusion_limit(self):
        batch = dict(
            img=torch.zeros(2, 3, 100, 100, dtype=torch.uint8),
            bboxes=torch.tensor([[0.5, 0.5, 0.6, 0.6], [0.5, 0.5, 0.2, 0.2]]),
            batch_idx=torch.tensor([0, 0]),
        )
        random.seed(42)
        changed = 0
        for _ in range(50):
            batch["img"].zero_()
            occlude(batch, 1.0, 0.35)
            mask = batch["img"][0, 0].numpy() != 0
            changed += int(mask.any())
            self.assertLessEqual(mask[20:80, 20:80].sum(), 3600 * 0.35)
            self.assertLessEqual(mask[40:60, 40:60].sum(), 400 * 0.35)
            self.assertEqual(batch["img"][1].sum(), 0)
        self.assertGreater(changed, 0)
        batch["img"].zero_()
        occlude(batch, 0.0, 0.35)
        self.assertEqual(batch["img"].sum(), 0)
