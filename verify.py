"""校验数据或从测试真值和原始预测离线复算实验结果，不覆写论文文件。"""

import argparse
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src import NAMES, ROOT
from src.data.prepare import scenes, verify
from src.metrics.experiment import GROUPS, recompute
from src.metrics.sensitivity import review_flags, sensitivity
from src.utils.io import config, read_json, sha256, write_csv


def check_timing(folder, speed, ids):
    for group in GROUPS:
        with (folder / f"{group}_timing.csv").open(encoding="utf-8-sig", newline="") as stream:
            samples = list(csv.DictReader(stream))
        summary = speed[group]
        repeats = len(summary["rounds"])
        if [r["id"] for r in samples] != ids * repeats or not repeats:
            raise ValueError(f"{group} 组计时样本未对齐")
        for i, r in enumerate(samples):
            total = sum(float(r[k]) for k in ("preprocess_ms", "forward_ms", "post_ms"))
            if (
                not math.isclose(total, float(r["total_ms"]))
                or total <= 0
                or int(r["repeat"]) != 1 + i // len(ids)
            ):
                raise ValueError(f"{group} 组计时记录异常")
        for i, result in enumerate([*summary["rounds"], summary]):
            frames = samples[i * len(ids) : (i + 1) * len(ids)] if i < repeats else samples
            fps = 1000 * len(frames) / sum(float(r["total_ms"]) for r in frames)
            if not math.isclose(fps, result["fps"]):
                raise ValueError(f"{group} 组 FPS 复算不符")


def check_results(dest):
    folder = dest / "raw"
    meta = read_json(folder / "index.json")
    for name, digest in meta["files"].items():
        if sha256(folder / name) != digest:
            raise ValueError(f"原始文件校验失败 {name}")
    frozen = meta["frozen"]
    truth = read_json(folder / "targets.json")
    rows = truth["rows"]
    ids = [r["id"] for r in rows]
    if (
        len(ids) != len(set(ids))
        or set(ids) != set(truth["scenes"])
        or any(r["split"] != "test" or r["augmented"] for r in rows)
    ):
        raise ValueError("测试集编号、复核表或划分异常")
    for row in rows:
        record = truth["scenes"][row["id"]]
        actual = np.bincount([b[0] for b in row["labels"]], minlength=len(NAMES))
        if int(record["total"]) != len(row["labels"]) or actual.tolist() != [int(record[c]) for c in NAMES]:
            raise ValueError(f"{row['id']} 的计数真值不符")
    speed = read_json(folder / "timing.json")
    check_timing(folder, speed, ids)
    stats = meta["statistics"]
    cfg = dict(seed=stats["seed"], benchmark=dict(bootstrap=stats["bootstrap"]))
    with TemporaryDirectory(dir=ROOT) as tmp:
        actual = recompute(cfg, rows, truth["scenes"], frozen, speed, tmp, pred_dir=folder)
        if actual != read_json(dest / "metrics.json"):
            raise ValueError("JSON 汇总与复算结果不一致")
        for path in ("detection.csv", "counting.csv", *(f"raw/{k}_images.csv" for k in GROUPS)):
            if (Path(tmp) / path).read_text(encoding="utf-8-sig") != (dest / path).read_text(
                encoding="utf-8-sig"
            ):
                raise ValueError(f"CSV 复算不一致 {path}")
        extra = dest / "tables/negative_sensitivity.csv"
        if extra.is_file():
            trial = Path(tmp) / extra.name
            write_csv(trial, sensitivity(dest, review_flags()))
            if trial.read_text(encoding="utf8") != extra.read_text(encoding="utf8"):
                raise ValueError("零标注敏感性分析复算不一致")
            print("事后敏感性分析复算通过")
    for label, interval in actual["paired"].items():
        left, right = label.split("-")
        a = actual["groups"][left]["stacked"]["raw"]["mae"]
        stage = "corrected" if right.endswith("_corrected") else "raw"
        b = actual["groups"][right[0]]["stacked"][stage]["mae"]
        if not math.isclose(a - b, interval["mean"], abs_tol=1e-10):
            raise ValueError("配对差与两组绝对误差的均值不符")
    print(f"核验通过，4 组 × {len(ids)} 图，计时、逐图计数、汇总指标及配对区间均可复算")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--data", action="store_true", help="校验标准数据集、复核表和分组，无需预测文件")
    args = parser.parse_args()
    cfg = config(args.config)
    if args.data:
        audit = verify(cfg)
        items = read_json(ROOT / cfg["dataset"] / "manifest.json")
        review = scenes(cfg, items)
        if not review:
            raise ValueError("缺少复核表")
        print(f"数据集核验通过，{len(items)} 张图片，{len(review)} 张测试图")
        print("划分清单 SHA-256", audit["manifest"])
    elif cfg["finetune"]["initial"]:
        from src.metrics.refinement import recompute_refined

        dest = ROOT / cfg["results"]
        with TemporaryDirectory(dir=ROOT) as tmp:
            recompute_refined(dest / "raw", tmp)
            for path in Path(tmp).rglob("*"):
                if path.is_file() and path.read_bytes() != (dest / path.relative_to(tmp)).read_bytes():
                    raise ValueError(f"微调结果复算不一致 {path.name}")
        print("微调实验验证通过，原始预测、逐图误差、汇总与配对区间一致")
    else:
        check_results(ROOT / cfg["results"])


if __name__ == "__main__":
    main()
