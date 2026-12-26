"""单张总数误差、分类计数误差与配对区间。"""

import numpy as np

from src import NAMES


def measure(errors):
    """errors 每行给出一张图的 12 个预测数减标注数。"""
    if len(errors) == 0:
        return None
    errors = np.asarray(errors, dtype=np.float64).reshape(-1, len(NAMES))
    total = errors.sum(axis=1)
    absolute = np.abs(errors)
    return dict(
        images=len(total),
        mae=float(np.abs(total).mean()),
        rmse=float(np.sqrt((total**2).mean())),
        bias=float(total.mean()),
        class_mae=float(absolute.mean()),
        per_class=dict(zip(NAMES, absolute.mean(axis=0).tolist())),
        exact=float((absolute.sum(axis=1) == 0).mean()),
        total_exact=float((total == 0).mean()),
        under=int((total < 0).sum()),
        over=int((total > 0).sum()),
    )


def paired_interval(before, after, repeats, seed, groups=None):
    """以原图组为抽样单位。有放回地成对抽样，正差代表后者总数 MAE 更低。"""
    left = np.asarray(before, dtype=np.float64)
    right = np.asarray(after, dtype=np.float64)
    if left.ndim != 1 or left.shape != right.shape or repeats < 1:
        raise ValueError("前后结果必须一一配对，抽样次数须为正")
    if left.size == 0:
        return None
    diff = np.abs(left) - np.abs(right)
    if groups is None:
        groups = np.arange(len(diff))
    if len(groups) != len(diff):
        raise ValueError("分组数量错误")
    _, indices = np.unique(groups, return_inverse=True)
    sizes = np.bincount(indices)
    delta = np.bincount(indices, weights=diff)
    rng = np.random.default_rng(seed)
    boot = np.empty(repeats)
    for start in range(0, repeats, 512):
        ids = rng.integers(len(delta), size=(min(repeats - start, 512), len(delta)))
        boot[start : start + len(ids)] = delta[ids].sum(1) / sizes[ids].sum(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(
        mean=float(diff.mean()),
        low=float(lo),
        high=float(hi),
        images=len(diff),
        groups=len(delta),
        repeats=repeats,
        seed=seed,
    )
