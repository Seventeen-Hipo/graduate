"""先在原图坐标系中做跨尺度投票，计数阈值只在融合完成后应用。"""

import numpy as np
import torch

from src import NAMES
from src.postprocess.boxes import as_boxes


def unflip(boxes, width):
    """xyxy 为连续边界坐标，反射时使用原图宽度。"""
    out = as_boxes(boxes).copy()
    out[:, [0, 2]] = width - out[:, [2, 0]]
    return out


def _nms(boxes, iou, limit):
    from torchvision.ops import batched_nms

    data = torch.from_numpy(boxes)
    keep = batched_nms(data[:, :4], data[:, 4], data[:, 5].long(), iou)
    return keep[:limit].numpy()


def fuse(views, post, iou):
    """按类选中心框。每个候选只能归属一个中心，每个视角对同一中心最多投一票。"""
    if len(views) == 1:
        return as_boxes(views[0]).copy()
    pool = np.concatenate(views)
    if not len(pool):
        return pool
    centers = pool[_nms(pool, iou, post["max_det"])]
    votes = np.zeros((len(centers), len(views)), dtype=np.float32)
    coords = np.zeros_like(centers[:, :4])
    mass = np.zeros(len(centers), dtype=np.float32)
    # 用分离坐标直接求交集，避免在密集图上构造 N×M×2 的中间数组。
    x1, y1, x2, y2, _, labels = centers.T
    area = (x2 - x1) * (y2 - y1)
    for j, boxes in enumerate(views):
        if not len(boxes):
            continue
        a, b, c, d, scores, classes = boxes.T
        inter = np.maximum(0, np.minimum(x2[:, None], c) - np.maximum(x1[:, None], a))
        inter *= np.maximum(0, np.minimum(y2[:, None], d) - np.maximum(y1[:, None], b))
        ov = inter / np.maximum(area[:, None] + (c - a) * (d - b) - inter, 1e-9)
        ov *= labels[:, None] == classes
        owners = ov.argmax(axis=0)
        quality = ov[owners, np.arange(len(boxes))]
        ranked = np.argsort(-(quality * scores), kind="stable")
        ranked = ranked[quality[ranked] >= min(0.5, iou)]
        ids, first = np.unique(owners[ranked], return_index=True)
        take = ranked[first]
        w = quality[take] * scores[take]
        coords[ids] += boxes[take, :4] * w[:, None]
        mass[ids] += w
        votes[ids, j] = scores[take]
    centers[:, :4] = coords / np.maximum(mass[:, None], 1e-9)
    # 保留部分单视角证据，降低偶发的高分误检在 AP 排序中的位置。
    centers[:, 4] = 0.25 * votes.max(axis=1) + 0.75 * votes.mean(axis=1)
    centers = centers[centers[:, 4] >= post["floor"]]
    return centers[_nms(centers, iou, post["max_det"])]


def contextual_scores(boxes, strength, floor):
    """使用同图同类的最高分作弱先验，避免把单个低分异类当作高支持度的目标。"""
    if not strength or not len(boxes):
        return boxes
    out = boxes.copy()
    ids = out[:, 5].astype(int)
    peak = np.zeros(len(NAMES), dtype=np.float32)
    np.maximum.at(peak, ids, out[:, 4])
    out[:, 4] *= 1 - strength * (1 - peak[ids] / peak.max())
    out = out[out[:, 4] >= floor]
    return out[np.argsort(-out[:, 4], kind="stable")]


def count_threshold(boxes, rule):
    """密集图按候选分数自适应。仅使用预测，绝不读取场景、标注或图像编号。"""
    ref = boxes[boxes[:, 4] >= 0.25, 4]
    if len(ref) < 5:
        return rule.get("sparse", rule["base"])
    density = np.clip(np.log2(len(ref) / 80), -2, 2)
    cut = rule["base"] + rule["slope"] * (ref.mean() - 0.5) + rule.get("density", 0) * density
    return float(np.clip(cut, 0.08, 0.55))


def calibrated_counts(boxes, rule, conf):
    raw = boxes[boxes[:, 4] >= conf]
    fixed = boxes[boxes[:, 4] >= count_threshold(boxes, rule)]
    return raw, raw, fixed
