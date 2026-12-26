"""事后检查零标注争议图的影响，仅读取冻结预测及审核记录。"""

import csv
from pathlib import Path

import numpy as np

from src import ROOT
from src.metrics.detection import aggregate, match
from src.metrics.experiment import GROUPS
from src.postprocess.boxes import ground_truth
from src.utils.io import read_json


def review_flags():
    with (ROOT / "configs/negative_recheck.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def retained_rows(truth, flags):
    """限定为预先冻结的零框测试项，不允许从正样本或堆叠子集中排除图片。"""
    rows = truth["rows"]
    by_id = {r["id"]: r for r in rows}
    omit = {f["id"] for f in flags}
    if not omit or len(omit) != len(flags) or not omit < by_id.keys():
        raise ValueError("争议清单有重复、空集或不在当前测试集中的编号")
    for f in flags:
        key = f["id"]
        r = by_id[key]
        if (
            r["split"] != "test"
            or r["labels"]
            or r["overlap"]
            or truth["scenes"][key]["stacked"] != "0"
            or f["source"] != r["source"]
            or f["filename"] != Path(r["member"]).name
        ):
            raise ValueError(f"争议记录与零标注测试图不符 {key}")
    return [r for r in rows if r["id"] not in omit]


def sensitivity(dest, flags):
    """AP 要按剩余图片的所有检测分数重新排序，不能对各图 AP 做减法。"""
    raw = dest / "raw"
    truth = read_json(raw / "targets.json")
    rows = retained_rows(truth, flags)
    conf = read_json(raw / "index.json")["frozen"]["post"]["conf"]
    results = []
    for k in GROUPS:
        with np.load(raw / f"{k}.npz", allow_pickle=False) as pred:
            det = aggregate([match(pred[r["id"]], ground_truth(r), conf) for r in rows], conf)
        with (raw / f"{k}_images.csv").open(encoding="utf-8-sig", newline="") as f:
            table = {r["id"]: r for r in csv.DictReader(f)}
        selected = [table[r["id"]] for r in rows]
        result = dict(group=k, omitted=len(flags))
        result.update(
            {
                field: det[field]
                for field in ("images", "targets", "precision", "recall", "f1", "map50", "map")
            }
        )
        for stage in ("raw", "corrected"):
            result[stage + "_mae"] = sum(abs(int(r[stage + "_error"])) for r in selected) / len(rows)
            result[stage + "_exact"] = sum(int(r[stage + "_exact"]) for r in selected) / len(rows)
        results.append(result)
    return results
