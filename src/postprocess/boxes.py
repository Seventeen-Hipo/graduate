"""检测框的通用几何操作，内部统一使用原图像素单位的 xyxy。"""

import numpy as np


def iou_matrix(a, b):
    """返回 N×M 的交并比。退化框的 IoU 为零。"""
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(hi - lo, 0).prod(axis=2)
    sa = np.maximum(a[:, 2:] - a[:, :2], 0).prod(axis=1)
    sb = np.maximum(b[:, 2:] - b[:, :2], 0).prod(axis=1)
    return inter / np.maximum(sa[:, None] + sb[None, :] - inter, 1e-9)


def ground_truth(row):
    """标准 YOLO 标签转为 N×6 格式，真值的分数列统一为 1。"""
    h, w = row["size"]
    arr = np.asarray(row["labels"], dtype=np.float32).reshape(-1, 5)
    xy = arr[:, 1:3] * (w, h)
    half = arr[:, 3:] * (w / 2, h / 2)
    return np.column_stack((xy - half, xy + half, np.ones(len(arr)), arr[:, 0])).astype(np.float32)


def as_boxes(boxes):
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 6)
