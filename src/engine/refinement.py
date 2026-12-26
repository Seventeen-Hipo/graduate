"""从第一阶段 EMA 起步，按训练图的类别频率重复采样，按统一的验证 AP50 选轮。"""

from collections import Counter

import numpy as np
import torch
from torch.utils.data import Subset

from src import ROOT
from src.engine.inference import Detector, letterbox
from src.metrics.detection import aggregate, match
from src.models.detector import attach_cbam, load
from src.postprocess.boxes import ground_truth
from src.utils.io import imread, read_json, sha256


def initialize(cfg, variant, manifest):
    path = ROOT / cfg["finetune"]["initial"]
    complete = read_json(path.parents[1] / "complete.json")
    if complete["sha256"] != sha256(path) or complete["manifest"] != manifest:
        raise ValueError("微调起点的清单或权重摘要不符")
    model, meta = load(path, "cpu")
    if meta["variant"] != "baseline" or meta["manifest"] != manifest:
        raise ValueError("需要同一划分的基线最佳权重")
    if variant in ("rcbam", "cbam"):
        attach_cbam(model, residual=variant == "rcbam")
    return model.train()


def repeat_indices(labels, repeat_below, max_repeat):
    # 一张图中重复出现的同种水果只贡献一次频率。保留全部负样本。
    categories = [set(r["cls"].reshape(-1).tolist()) for r in labels]
    freq = Counter(c for ids in categories for c in ids)
    indices = []
    for i, ids in enumerate(categories):
        factor = max(((repeat_below / freq[c]) ** 0.5 for c in ids), default=1)
        indices.extend([i] * min(max_repeat, max(1, round(factor))))
    return indices


def balanced_dataset(dataset, opts):
    indices = repeat_indices(dataset.labels, opts["repeat_below"], opts["max_repeat"])
    sample = Subset(dataset, indices)
    sample.collate_fn = dataset.collate_fn
    print(f"微调训练图 {len(dataset)} 张，每轮采样 {len(sample)} 次", flush=True)
    return sample


@torch.inference_mode()
def validation(model, cfg, rows, device):
    """与最终测试一样使用方形 letterbox、FP32、硬 NMS 和 101 点插值。"""
    if not rows or any(r["split"] != "val" for r in rows):
        raise ValueError("微调选轮只能使用验证集")
    model.eval()
    post = cfg["post"]
    root = ROOT / cfg["dataset"] / "val/images"
    records, overlap_errors, errors = [], [], []
    batch = cfg["train"]["batch"]
    for start in range(0, len(rows), batch):
        part = rows[start : start + batch]
        frames, geoms = zip(*[letterbox(imread(root / (r["id"] + ".jpg")), cfg["imgsz"]) for r in part])
        rgb = np.ascontiguousarray(np.stack(frames)[..., ::-1].transpose(0, 3, 1, 2))
        raw = model(torch.from_numpy(rgb).to(device).float().div_(255))[0]
        for r, geom, item in zip(part, geoms, raw):
            boxes = Detector.decode(item[None], geom, "nms", post, post["floor"])
            records.append(match(boxes, ground_truth(r), post["conf"]))
            err = abs(int((boxes[:, 4] >= post["conf"]).sum()) - len(r["labels"]))
            errors.append(err)
            if r["overlap"]:
                overlap_errors.append(err)
    report = aggregate(records, post["conf"])
    return {
        "metrics/precision(B)": report["precision"],
        "metrics/recall(B)": report["recall"],
        "metrics/mAP50(B)": report["map50"],
        "metrics/mAP50-95(B)": report["map"],
        "val/mae": float(np.mean(errors)),
        "val/overlap_mae": float(np.mean(overlap_errors)) if overlap_errors else 0.0,
    }
