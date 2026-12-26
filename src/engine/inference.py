"""统一的单图前处理、模型前向、后处理和耗时统计。"""

from time import perf_counter

import cv2
import numpy as np
import torch

from src import ROOT
from src.models.detector import load
from src.postprocess.fusion import contextual_scores, fuse, unflip
from src.postprocess.nms import suppress
from src.utils.io import device, read_json, sha256


def letterbox(img, size):
    """等比例缩放并补灰边，同时返回精确的反变换参数。"""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    if (nh, nw) != (h, w):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    img = cv2.copyMakeBorder(
        img, top, size - nh - top, left, size - nw - left, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return img, (nh / h, nw / w, top, left, h, w)


def project(boxes, transform):
    """去掉补边，将坐标截断到原始图像范围，移除完全落在边缘之外的框。"""
    sy, sx, top, left, h, w = transform
    a = boxes.copy()
    a[:, [0, 2]] = np.clip((a[:, [0, 2]] - left) / sx, 0, w)
    a[:, [1, 3]] = np.clip((a[:, [1, 3]] - top) / sy, 0, h)
    return a[(a[:, 2] > a[:, 0]) & (a[:, 3] > a[:, 1])]


class Detector:
    def __init__(self, cfg, variant="cbam", weights=None):
        self.cfg = cfg
        self.device = torch.device(device(cfg))
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.root = ROOT / cfg["runs"]
        self.path = weights or self.root / variant / "weights/best.pt"
        self.model, self.meta = load(self.path, self.device)
        if self.meta["variant"] != variant:
            raise ValueError(f"请指定 --variant {self.meta['variant']}")
        self.post = dict(cfg["post"])
        self.frozen = False
        self.recipe = None
        selected = self.root / "frozen.json"
        if selected.is_file():
            freeze = read_json(selected)
            digest = sha256(self.path)
            if freeze["weights"].get(variant) == digest or (
                variant == "baseline" and freeze.get("initial") == digest
            ):
                self.post = dict(freeze["post"])
                self.recipe = freeze.get("recipe")
                self.frozen = True
            elif weights is None:
                raise ValueError("默认权重与冻结记录不符，请重新进行验证集选择")

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def preprocess(self, image, size=None):
        arr, geometry = letterbox(image, size or self.cfg["imgsz"])
        # OpenCV 读入 BGR，YOLOv8 输入按 RGB、BCHW、[0,1] 组织。
        rgb = np.ascontiguousarray(arr[:, :, ::-1].transpose(2, 0, 1))
        x = torch.from_numpy(rgb).to(self.device).float().div_(255).unsqueeze(0)
        return x, geometry

    @torch.inference_mode()
    def forward(self, image):
        x, geometry = self.preprocess(image)
        return self.model(x)[0], geometry

    @staticmethod
    def decode(raw, geometry, mode, post, floor):
        return project(suppress(raw, mode, post, floor), geometry)

    @torch.inference_mode()
    def views(self, image, views, post):
        """正数为原图边长，负数为水平翻转后的边长，统一返回原图坐标。"""
        result = {}
        times = dict(preprocess_ms=0.0, forward_ms=0.0, post_ms=0.0)
        for side in views:
            self.sync()
            t0 = perf_counter()
            x, geometry = self.preprocess(image if side > 0 else image[:, ::-1], abs(side))
            self.sync()
            t1 = perf_counter()
            raw = self.model(x)[0]
            self.sync()
            t2 = perf_counter()
            boxes = self.decode(raw, geometry, "nms", post, post["floor"])
            result[side] = unflip(boxes, image.shape[1]) if side < 0 else boxes
            self.sync()
            times["preprocess_ms"] += (t1 - t0) * 1000
            times["forward_ms"] += (t2 - t1) * 1000
            times["post_ms"] += (perf_counter() - t2) * 1000
        return result, times

    @torch.inference_mode()
    def predict(self, image, mode="soft", floor=None, post=None):
        post = post or self.post
        if mode == "fused":
            if self.recipe is None:
                raise ValueError("多视角推理需要与权重匹配的微调冻结文件")
            views, times = self.views(image, self.recipe["views"], post)
            start = perf_counter()
            boxes = combine_views(views, self.recipe, post)
            boxes = boxes[boxes[:, 4] >= (post["conf"] if floor is None else floor)]
            times["post_ms"] += (perf_counter() - start) * 1000
            times["total_ms"] = sum(times.values())
            return boxes, times
        self.sync()
        t0 = perf_counter()
        x, geometry = self.preprocess(image)
        self.sync()
        t1 = perf_counter()
        raw = self.model(x)[0]
        self.sync()
        t2 = perf_counter()
        boxes = self.decode(raw, geometry, mode, post, post["conf"] if floor is None else floor)
        self.sync()
        t3 = perf_counter()
        times = dict(
            preprocess_ms=(t1 - t0) * 1000,
            forward_ms=(t2 - t1) * 1000,
            post_ms=(t3 - t2) * 1000,
            total_ms=(t3 - t0) * 1000,
        )
        return boxes, times


def combine_views(outputs, recipe, post):
    boxes = fuse([outputs[v] for v in recipe["views"]], post, recipe["iou"])
    return contextual_scores(boxes, recipe["context"], post["floor"])
