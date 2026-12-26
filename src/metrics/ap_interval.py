"""冻结预测的配对 Bootstrap。以原图组为单位，保留同图 TP、FP 的相关性。"""

import numpy as np

from src import NAMES
from src.metrics.detection import match
from src.postprocess.boxes import ground_truth


def group_draws(rows, repeats, seed):
    _, ids = np.unique([r["group"] for r in rows], return_inverse=True)
    n = int(ids.max()) + 1
    rng = np.random.default_rng(seed)
    draws = rng.integers(n, size=(repeats, n))
    freq = np.array([np.bincount(row, minlength=n) for row in draws], dtype=np.int32)
    # 首行校验未重采样时与原有 101 点 AP 完全一致。
    return np.vstack((np.ones(len(rows), dtype=np.int32), freq[:, ids]))


def weighted_ap50(records, weights):
    """按置信度固定排列。每个命中位置计算累计预测数、命中数及其覆盖的召回网格。"""
    scores = np.concatenate([r["conf"] for r in records])
    labels = np.concatenate([r["cls"] for r in records])
    hits = np.concatenate([r["hits"][:, 0] for r in records])
    images = np.repeat(np.arange(len(records)), [len(r["conf"]) for r in records])
    targets = np.array([np.bincount(r["gt"], minlength=len(NAMES)) for r in records], dtype=np.int32)
    totals = weights @ targets
    ap = np.zeros(totals.shape, dtype=np.float64)
    for c in range(len(NAMES)):
        idx = np.flatnonzero(labels == c)
        order = idx[np.argsort(-scores[idx], kind="stable")]
        tp = hits[order]
        if not tp.any():
            continue
        order = order[: np.flatnonzero(tp)[-1] + 1]
        tp = hits[order]
        for start in range(0, len(weights), 32):
            sl = slice(start, start + 32)
            mult = weights[sl][:, images[order]]
            ranks = np.cumsum(mult, axis=1, dtype=np.int32)[:, tp]
            successes = np.cumsum(mult[:, tp], axis=1, dtype=np.int32)
            p = np.where(mult[:, tp] > 0, successes / np.maximum(ranks, 1), 0)
            envelope = np.maximum.accumulate(p[:, ::-1], axis=1)[:, ::-1]
            # 达到的召回点包括 0，未达到的点贡献零。
            grid = (100 * successes) // np.maximum(totals[sl, c, None], 1) + (successes > 0)
            ap[sl, c] = (np.diff(grid, axis=1, prepend=0) * envelope).sum(axis=1) / 101
    present = (totals > 0).sum(axis=1)
    return ap.sum(axis=1) / np.maximum(present, 1), present


def paired_map50(rows, predictions, expected, seed, repeats=2000):
    weights = group_draws(rows, repeats, seed)
    series = {}
    for name, file in predictions.items():
        with np.load(file, allow_pickle=False) as boxes:
            records = [match(boxes[r["id"]], ground_truth(r), 0.25) for r in rows]
        draws, nc = weighted_ap50(records, weights)
        if not np.isclose(draws[0], expected[name], atol=1e-10, rtol=0):
            raise ValueError(f"{name} 的加权 AP 与原始 AP 不一致")
        series[name] = draws
    interval = {}
    for name, draws in series.items():
        if name == "baseline":
            continue
        delta = (draws - series["baseline"]) * 100
        low, high = np.quantile(delta[1:], [0.025, 0.975])
        interval[name] = dict(delta_pp=float(delta[0]), low_pp=float(low), high_pp=float(high))
    return dict(
        seed=seed,
        repeats=repeats,
        groups=len({r["group"] for r in rows}),
        missing_classes=int((nc[1:] < len(NAMES)).sum()),
        intervals=interval,
    )
