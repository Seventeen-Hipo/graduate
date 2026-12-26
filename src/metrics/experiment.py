"""同一批候选框复算检测、计数、分场景和配对误差。"""

from pathlib import Path

import numpy as np

from src import NAMES
from src.metrics.counting import measure, paired_interval
from src.metrics.detection import aggregate, match
from src.postprocess.boxes import ground_truth
from src.postprocess.counting import correct, counts
from src.utils.io import write_csv, write_json


GROUPS = {"A": ("baseline", "nms"), "B": ("cbam", "nms"), "C": ("baseline", "soft"), "D": ("cbam", "soft")}
STAGES = ("raw", "dedup", "corrected")


def subsets(rows, scenes):
    return {
        "all": list(range(len(rows))),
        "positive": [i for i, r in enumerate(rows) if r["labels"]],
        "negative": [i for i, r in enumerate(rows) if not r["labels"]],
        "overlap": [i for i, r in enumerate(rows) if r["overlap"]],
        "stacked": [i for i, r in enumerate(rows) if scenes[r["id"]]["stacked"] == "1"],
        "ordinary": [i for i, r in enumerate(rows) if scenes[r["id"]]["stacked"] == "0" and r["labels"]],
        "dense": [i for i, r in enumerate(rows) if len(r["labels"]) >= 50],
        "sparse": [i for i, r in enumerate(rows) if 0 < len(r["labels"]) < 50],
        "fruits": [i for i, r in enumerate(rows) if r["source"] == "fruits"],
        "lvis": [i for i, r in enumerate(rows) if r["source"] == "lvis"],
    }


def summarize_group(rows, scenes, predictions, post, output, *, counter=correct):
    if set(predictions) != {r["id"] for r in rows}:
        raise ValueError("原始预测与测试集清单不符")
    details, records = [], []
    errors = {s: [] for s in STAGES}
    for row in rows:
        key = row["id"]
        boxes = predictions[key]
        if boxes.ndim != 2 or boxes.shape[1] != 6 or not np.isfinite(boxes).all():
            raise ValueError(f"{key} 预测数据非法")
        gt = ground_truth(row)
        record = match(boxes, gt, post["conf"])
        records.append(record)
        truth = counts(gt)
        info = dict(
            id=key,
            source=row["source"],
            group=row["group"],
            scene=scenes[key]["scene"],
            quality=scenes[key]["quality"],
            overlap=int(row["overlap"]),
            stacked=int(scenes[key]["stacked"]),
            target=len(gt),
            **record["errors"],
        )
        info.update({f"gt_{c}": v for c, v in zip(NAMES, truth.tolist())})
        for step, result in zip(STAGES, counter(boxes, post)):
            estimate = counts(result)
            errors[step].append(estimate - truth)
            info[step] = len(result)
            info[step + "_error"] = len(result) - len(gt)
            info[step + "_exact"] = int(np.array_equal(truth, estimate))
            info.update({f"{step}_{c}": v for c, v in zip(NAMES, estimate.tolist())})
        details.append(info)
    write_csv(output, details)
    result = {}
    for name, ids in subsets(rows, scenes).items():
        det = aggregate([records[i] for i in ids], post["conf"], curves=name == "all")
        stages = {k: measure([values[i] for i in ids]) for k, values in errors.items()}
        result[name] = dict(n=len(ids), detection=det, **stages)
    return result, details


def comparisons(details, cfg):
    intervals = {}
    for label, g1, stage1, g2, stage2 in (
        ("A-D", "A", "raw", "D", "raw"),
        ("A-D_corrected", "A", "raw", "D", "corrected"),
        ("D-D_corrected", "D", "raw", "D", "corrected"),
        ("A-B", "A", "raw", "B", "raw"),
        ("A-C", "A", "raw", "C", "raw"),
        ("B-D", "B", "raw", "D", "raw"),
        ("C-D", "C", "raw", "D", "raw"),
    ):
        left = [i for i in details[g1] if i["stacked"]]
        right = [i for i in details[g2] if i["stacked"]]
        if [i["id"] for i in left] != [i["id"] for i in right]:
            raise ValueError("堆叠子集未按图片对齐")
        intervals[label] = paired_interval(
            [i[stage1 + "_error"] for i in left],
            [i[stage2 + "_error"] for i in right],
            cfg["benchmark"]["bootstrap"],
            cfg["seed"],
            [i["group"] for i in left],
        )
    return intervals


def recompute(cfg, rows, scenes, frozen, speed, target, *, pred_dir=None):
    target = Path(target)
    pred_dir = Path(pred_dir) if pred_dir else target / "raw"
    results, details, flat, counts_table = {}, {}, [], []
    for group, (variant, mode) in GROUPS.items():
        with np.load(pred_dir / (group + ".npz"), allow_pickle=False) as predictions:
            result, data = summarize_group(
                rows, scenes, predictions, frozen["post"], target / "raw" / (group + "_images.csv")
            )
        results[group] = result
        details[group] = data
        for subset, entry in result.items():
            det = entry["detection"]
            if det:
                flat.append(
                    dict(
                        group=group,
                        variant=variant,
                        mode=mode,
                        subset=subset,
                        **{k: v for k, v in det.items() if not isinstance(v, (dict, list))},
                        fps=speed[group]["fps"] if subset == "all" else None,
                    )
                )
                for stage in STAGES:
                    c = entry[stage].copy()
                    per_class = c.pop("per_class")
                    counts_table.append(dict(group=group, subset=subset, stage=stage, **c, **per_class))
    write_csv(target / "detection.csv", flat)
    write_csv(target / "counting.csv", counts_table)
    intervals = comparisons(details, cfg)
    metrics = dict(frozen=frozen, groups=results, paired=intervals, speed=speed)
    write_json(target / "metrics.json", metrics)
    return metrics
