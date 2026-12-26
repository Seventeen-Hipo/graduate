"""原生硬 NMS 和分类别高斯 Soft-NMS，均直接读取解码候选框。"""

import numpy as np
import torch

from src import NAMES
from src.postprocess.boxes import as_boxes


def gaussian_soft_nms(boxes, sigma=0.5, floor=0.001, max_det=600):
    """逐次取当前最高分，重算同类余框的分数。不会修改输入或先做硬抑制。"""
    if sigma <= 0 or not 0 < floor <= 1 or max_det < 1:
        raise ValueError("Soft-NMS 参数无效")
    a = as_boxes(boxes)
    valid = (a[:, 4] >= floor) & np.isfinite(a).all(axis=1) & (a[:, 2] > a[:, 0]) & (a[:, 3] > a[:, 1])
    a = a[valid]
    out = np.empty((min(len(a), max_det), 6), dtype=np.float32)
    if not len(a):
        return out
    x1, y1, x2, y2, scores, classes = a.T
    areas = (x2 - x1) * (y2 - y1)
    # 不同类别没有交互，按全局最大值选取等价于分组执行后合并取前 K。
    for i in range(len(out)):
        best = int(scores.argmax())
        if scores[best] < floor:
            return out[:i]
        out[i] = a[best]
        scores[best] = -1
        ids = np.flatnonzero(
            (classes == classes[best])
            & (scores >= floor)
            & (x1 < x2[best])
            & (y1 < y2[best])
            & (x2 > x1[best])
            & (y2 > y1[best])
        )
        if ids.size:
            inter = (np.minimum(x2[ids], x2[best]) - np.maximum(x1[ids], x1[best])) * (
                np.minimum(y2[ids], y2[best]) - np.maximum(y1[ids], y1[best])
            )
            overlap = inter / np.maximum(areas[best] + areas[ids] - inter, 1e-9)
            scores[ids] *= np.exp(-(overlap * overlap) / sigma)
    return out


def suppress(raw, mode, post, floor):
    """单图 YOLOv8 的输出形状为 [1, 4+nc, N]，每个位置使用分数最大的类别。"""
    from ultralytics.utils.ops import non_max_suppression, xywh2xyxy

    if raw.ndim != 3 or raw.shape[:2] != (1, 4 + len(NAMES)):
        raise ValueError(f"检测头输出尺寸错误 {tuple(raw.shape)}")
    if mode == "nms":
        # 库内使用严格大于，向下取相邻的 float32 值以实现 >=，原张量供消融实验复用。
        threshold = float(np.nextafter(np.float32(floor), np.float32(0)))
        out = non_max_suppression(
            raw,
            threshold,
            post["iou"],
            multi_label=False,
            max_det=post["max_det"],
            nc=len(NAMES),
            in_place=False,
        )[0]
        return out.detach().float().cpu().numpy()
    if mode != "soft":
        raise ValueError(mode)
    scores, classes = raw[0, 4:].max(0)
    valid = scores >= floor
    xyxy = xywh2xyxy(raw[0, :4].T[valid])
    boxes = torch.cat((xyxy, scores[valid, None], classes[valid, None].float()), dim=1)
    return gaussian_soft_nms(boxes.detach().float().cpu().numpy(), post["sigma"], floor, post["max_det"])
