"""从本次独立保存的预测复算微调对照、分类结果与配对区间。"""

from pathlib import Path

import numpy as np

from src import CN, NAMES
from src.metrics.ap_interval import paired_map50
from src.metrics.counting import paired_interval
from src.metrics.experiment import subsets, summarize_group
from src.postprocess.fusion import calibrated_counts
from src.utils.io import read_json, sha256, write_csv, write_json


GROUPS = ("baseline", "tuned", "rcbam", "baseline_fused", "tuned_fused", "rcbam_fused")


def recompute_refined(raw, dest):
    raw, dest = Path(raw), Path(dest)
    meta = read_json(raw / "index.json")
    for name, digest in meta["files"].items():
        if sha256(raw / name) != digest:
            raise ValueError(f"微调预测文件校验失败 {name}")
    frozen = meta["frozen"]
    post, rule = frozen["post"], frozen["recipe"]["count"]
    truth = read_json(raw / "targets.json")
    rows, scenes = truth["rows"], truth["scenes"]
    if not rows or any(r["split"] != "test" or r["augmented"] for r in rows):
        raise ValueError("复算只接受原始测试图")
    if len(rows) != len(scenes) or {r["id"] for r in rows} != set(scenes):
        raise ValueError("复核表与测试集不匹配")

    def counter(boxes, p):
        return calibrated_counts(boxes, rule, p["conf"])

    results, details, scores, classes = {}, {}, [], []
    for group in GROUPS:
        fused = group.endswith("_fused")
        with np.load(raw / (group + ".npz"), allow_pickle=False) as data:
            metrics, images = summarize_group(
                rows,
                scenes,
                data,
                post,
                dest / "raw" / (group + "_images.csv"),
                **({"counter": counter} if fused else {}),
            )
        results[group] = metrics
        details[group] = images
        for name, subset in metrics.items():
            det = subset["detection"]
            if not det:
                continue
            scores.append(
                dict(
                    group=group,
                    subset=name,
                    images=subset["n"],
                    targets=det["targets"],
                    precision=det["precision"],
                    recall=det["recall"],
                    f1=det["f1"],
                    map50=det["map50"],
                    map=det["map"],
                    **{
                        f"{stage}_{k}": subset[stage][k]
                        for stage in ("raw", "corrected")
                        for k in ("mae", "rmse", "bias", "class_mae", "exact")
                    },
                )
            )
        for c, cn in zip(NAMES, CN):
            det = metrics["all"]["detection"]["classes"][c]
            classes.append(
                dict(
                    group=group,
                    name=c,
                    label=cn,
                    **det,
                    raw_mae=metrics["all"]["raw"]["per_class"][c],
                    corrected_mae=metrics["all"]["corrected"]["per_class"][c],
                )
            )
    write_csv(dest / "comparison.csv", scores)
    write_csv(dest / "per_class.csv", classes)

    intervals = {}
    split = subsets(rows, scenes)
    for subset in ("all", "stacked", "overlap", "dense"):
        ids = split[subset]
        for group in GROUPS:
            for stage in ("raw", "corrected") if group.endswith("_fused") else ("raw",):
                if group == "baseline":
                    continue
                result = paired_interval(
                    [details["baseline"][i]["raw_error"] for i in ids],
                    [details[group][i][stage + "_error"] for i in ids],
                    meta["bootstrap"],
                    meta["seed"],
                    [rows[i]["group"] for i in ids],
                )
                intervals[f"{subset}/{group}/{stage}"] = result
    write_csv(dest / "paired.csv", [dict(comparison=k, **v) for k, v in intervals.items() if v])
    predictions = {k: raw / (k + ".npz") for k in ("baseline", "rcbam", "rcbam_fused")}
    expected = {k: results[k]["all"]["detection"]["map50"] for k in predictions}
    ap = paired_map50(rows, predictions, expected, meta["seed"])
    out = dict(frozen=frozen, groups=results, paired=intervals, ap50_bootstrap=ap)
    write_json(dest / "metrics.json", out)
    return out
