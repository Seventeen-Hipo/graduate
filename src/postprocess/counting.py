"""计数的三种状态。阈值输出、近重合框合并、堆叠区候选补回。"""

import numpy as np
from src import NAMES
from src.postprocess.boxes import as_boxes, iou_matrix


def counts(boxes):
    ids = as_boxes(boxes)[:, 5]
    if np.any((ids < 0) | (ids >= len(NAMES)) | (ids != np.floor(ids))):
        raise ValueError("检测结果出现非法类别")
    return np.bincount(ids.astype(int), minlength=len(NAMES))


def correct(boxes, post):
    """所有阈值均针对后处理后的分数。补回框不能作为继续补回的依据。"""
    a = as_boxes(boxes)
    a = a[a[:, 4] >= post["rescue_conf"]]
    a = a[np.argsort(-a[:, 4], kind="stable")]
    n = int(np.sum(a[:, 4] >= post["conf"]))
    if n == 0:
        return a[:0], a[:0], a[:0]
    # 一次构造至多 600×600 的关系矩阵，低分补回也遵循同样的去重规则。
    iou = iou_matrix(a[:, :4], a[:, :4])
    centers = (a[:, :2] + a[:, 2:4]) / 2
    diag = np.linalg.norm(a[:, 2:4] - a[:, :2], axis=1)
    distance = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
    ratio = distance / np.maximum(np.minimum(diag[:, None], diag[None, :]), 1e-9)
    same = a[:, 5, None] == a[None, :, 5]
    duplicate = same & (iou >= post["dup_iou"]) & (ratio < post["dup_dist"])
    candidates = same & (iou > 0) & (ratio > post["rescue_dist"])
    kept = []
    for i in range(n):
        if not duplicate[i, kept].any():
            kept.append(i)
    main = kept.copy()
    for i in range(n, len(a)):
        if candidates[i, main].any() and not duplicate[i, kept].any():
            kept.append(i)
    return a[:n], a[main], a[kept]


def summary(boxes):
    nums = counts(boxes)
    return {"total": int(nums.sum()), "counts": dict(zip(NAMES, nums.tolist()))}
