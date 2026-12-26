"""统一的分数优先一对一匹配、AP、PR 曲线、F1 及含背景混淆矩阵。"""

import numpy as np

from src import NAMES
from src.postprocess.boxes import as_boxes, iou_matrix

IOUS = np.round(np.linspace(0.50, 0.95, 10), 2).astype(np.float32)
RECALL_GRID = np.linspace(0, 1, 101)
CONF_GRID = np.linspace(0, 1, 201)
NC = len(NAMES)


def match(boxes, truth, conf):
    """按检测置信度排序，每个 IoU 阈值分别匹配同类、尚未占用的最大 IoU 真值。"""
    det, gt = as_boxes(boxes), as_boxes(truth)
    det = det[np.argsort(-det[:, 4], kind="stable")]
    ci, cg = det[:, 5].astype(int), gt[:, 5].astype(int)
    if any(((c < 0) | (c >= NC)).any() for c in (ci, cg)):
        raise ValueError("类别超出范围")
    ov = iou_matrix(det[:, :4], gt[:, :4])
    same = ci[:, None] == cg[None, :]
    valid = (ov >= 0.50) & same
    used = np.zeros((len(gt), len(IOUS)), dtype=bool)
    hits = np.zeros((len(det), len(IOUS)), dtype=bool)
    gt50 = np.full(len(det), -1, dtype=int)
    for d in np.flatnonzero(valid.any(axis=1)):
        ids = np.flatnonzero(valid[d])
        for g in ids[np.argsort(-ov[d, ids], kind="stable")]:
            can = (ov[d, g] >= IOUS) & ~used[g] & ~hits[d]
            if can[0]:
                gt50[d] = g
            hits[d, can] = True
            used[g, can] = True
            if hits[d].all():
                break
    # 混淆矩阵以真实类为行、预测类为列。先固定 TP，再分析剩余错误。
    n = int(np.sum(det[:, 4] >= conf))
    cm = np.zeros((NC + 1, NC + 1), dtype=np.int64)
    taken = np.zeros(len(gt), dtype=bool)
    paired = gt50[:n][gt50[:n] >= 0]
    taken[paired] = True
    np.add.at(cm, (cg[paired], cg[paired]), 1)
    duplicates = 0
    for d in np.flatnonzero(gt50[:n] < 0):
        ids = np.flatnonzero(~taken & (ov[d] >= 0.50))
        if ids.size:
            g = ids[np.argmax(ov[d, ids])]
            cm[cg[g], ci[d]] += 1
            taken[g] = True
        else:
            cm[NC, ci[d]] += 1
            duplicates += int(valid[d].any())
    np.add.at(cm[:, NC], cg[~taken], 1)
    errors = dict(
        tp=len(paired),
        miss=int(cm[:, NC].sum()),
        spurious=int(cm[NC, :].sum()) - duplicates,
        duplicate=duplicates,
        confused=int(cm[:NC, :NC].sum()) - len(paired),
    )
    return dict(conf=det[:, 4].copy(), cls=ci, hits=hits, gt=cg, cm=cm, errors=errors)


def precision_envelope(hits, total):
    """101 点插值。无法达到的召回率对应的精度固定为零。"""
    curve = np.zeros((len(RECALL_GRID), len(IOUS)))
    if not len(hits) or total == 0:
        return curve
    tp = hits.cumsum(0)
    precision = tp / np.arange(1, len(tp) + 1)[:, None]
    envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    for j in range(len(IOUS)):
        # 用整数目标个数确定召回率阈值，避免浮点误差跳过刚好命中的点。
        needed = np.ceil(RECALL_GRID * total - 1e-10).astype(int)
        idx = np.searchsorted(tp[:, j], needed)
        ok = idx < len(tp)
        curve[ok, j] = envelope[idx[ok], j]
    return curve


def aggregate(records, conf, curves=False):
    if not records:
        return None
    scores = np.concatenate([r["conf"] for r in records])
    order = np.argsort(-scores, kind="stable")
    scores = scores[order]
    cls = np.concatenate([r["cls"] for r in records])[order]
    hits = np.concatenate([r["hits"] for r in records])[order]
    targets = np.bincount(np.concatenate([r["gt"] for r in records]), minlength=NC)
    totals = int(targets.sum())
    idx = scores >= conf
    tp = int(hits[idx, 0].sum())
    n = int(idx.sum())
    per_class, envelopes = {}, []
    for c, name in enumerate(NAMES):
        cls_hits = hits[cls == c]
        gt = int(targets[c])
        curve = precision_envelope(cls_hits, gt)
        if gt:
            envelopes.append(curve)
        keep = idx & (cls == c)
        num = int(keep.sum())
        ntp = int(hits[keep, 0].sum())
        per_class[name] = dict(
            targets=gt,
            predictions=num,
            tp=ntp,
            precision=ntp / max(1, num),
            recall=ntp / max(1, gt),
            ap50=float(curve[:, 0].mean()) if gt else None,
            ap=float(curve.mean()) if gt else None,
        )
        if curves:
            per_class[name]["pr"] = curve[:, 0].tolist()
    result = dict(
        images=len(records),
        targets=totals,
        predictions=n,
        tp=tp,
        fp=n - tp,
        fn=totals - tp,
        precision=tp / max(1, n),
        recall=tp / max(1, totals),
        f1=2 * tp / max(1, n + totals),
        map50=float(np.mean(envelopes, axis=0)[:, 0].mean()) if envelopes else None,
        map=float(np.mean(envelopes)) if envelopes else None,
        classes=per_class,
        nc_present=int((targets > 0).sum()),
        confusion=np.sum([r["cm"] for r in records], axis=0).tolist(),
    )
    if curves:
        # F1 是微平均，在各候选置信度下重新计数，匹配不受低分候选移除影响。
        sorted_tp = np.concatenate(([0], hits[:, 0].cumsum()))
        positions = np.searchsorted(-scores, -CONF_GRID.astype(scores.dtype), side="right")
        f1 = 2 * sorted_tp[positions] / np.maximum(1, positions + totals)
        result.update(
            pr=np.mean(envelopes, axis=0)[:, 0].tolist() if envelopes else [0.0] * 101,
            recall_grid=RECALL_GRID.tolist(),
            conf_grid=CONF_GRID.tolist(),
            f1_curve=f1.tolist(),
        )
    return result
