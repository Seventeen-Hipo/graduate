"""只在验证集比较多视角检测和计数阈值，保留每个候选的完整结果。"""

import numpy as np

from src import ROOT
from src.engine.inference import Detector, combine_views
from src.metrics.detection import aggregate, match
from src.postprocess.boxes import ground_truth
from src.postprocess.fusion import contextual_scores, count_threshold, fuse
from src.utils.io import imread, read_json, sha256, write_csv, write_json


VIEWS = [
    [640],
    [640, -640],
    [960, -960],
    [640, -640, 960, -960],
    [640, -640, 960, -960, 1280, -1280],
    [512, -512, 640, -640, 960, -960, 1280, -1280],
]


def require_val(rows):
    if not rows or any(r["split"] != "val" for r in rows):
        raise ValueError("只允许在验证集选择推理参数")


def evaluate_counts(rows, outputs, rule):
    require_val(rows)
    if len(rows) != len(outputs):
        raise ValueError("验证样本与预测数量不匹配")
    err = np.array(
        [int((b[:, 4] >= count_threshold(b, rule)).sum()) - len(r["labels"]) for r, b in zip(rows, outputs)]
    )
    overlap = np.array([r["overlap"] for r in rows], dtype=bool)
    return dict(mae=float(abs(err).mean()), overlap_mae=float(abs(err[overlap]).mean()))


def count_grid(rows, outputs, *, density=False):
    """向量化逐图阈值比较。目标为全体 MAE + 高重叠 MAE / 2。"""
    require_val(rows)
    rules = [
        dict(base=b / 100, slope=s)
        for b in (12, 15, 18, 20, 22, 25, 28, 30, 33, 36)
        for s in (0, 0.25, 0.5, 0.75)
    ]
    if density:
        rules = [
            dict(base=b / 100, slope=s, density=d, sparse=0.35)
            for b in (18, 20, 22, 24, 26, 28, 30)
            for s in (0, 0.2, 0.4, 0.6)
            for d in (0, 0.025, 0.05)
        ]
    errors = np.empty((len(rows), len(rules)))
    base = np.array([r["base"] for r in rules])
    slopes = np.array([r["slope"] for r in rules])
    densities = np.array([r.get("density", 0) for r in rules])
    sparse = np.array([r.get("sparse", r["base"]) for r in rules])
    for i, (row, boxes) in enumerate(zip(rows, outputs, strict=True)):
        ref = boxes[boxes[:, 4] >= 0.25, 4]
        if len(ref) < 5:
            cuts = sparse
        else:
            adjustment = densities * np.clip(np.log2(len(ref) / 80), -2, 2)
            cuts = base + slopes * (ref.mean() - 0.5) + adjustment
        cuts = np.clip(cuts, 0.08, 0.55).astype(np.float32)
        n = np.searchsorted(-boxes[:, 4], -cuts, side="right")
        errors[i] = np.abs(n - len(row["labels"]))
    overlap = np.array([r["overlap"] for r in rows], dtype=bool)
    if not overlap.any():
        raise ValueError("验证集中没有高重叠图")
    return [
        dict(**rule, mae=float(a), overlap_mae=float(b), objective=float(a + 0.5 * b))
        for rule, a, b in zip(rules, errors.mean(0), errors[overlap].mean(0))
    ]


def validation_views(cfg, rows, signature):
    require_val(rows)
    base = ROOT / cfg["runs"]
    path, info = base / "val_views.npz", base / "val_views.json"
    sizes = list(dict.fromkeys(v for ids in VIEWS for v in ids))
    if info.is_file():
        saved = read_json(info)
        if saved["signature"] != signature or saved["sha256"] != sha256(path):
            raise ValueError("验证缓存与本次实验不符")
        with np.load(path, allow_pickle=False) as data:
            return [{v: data[f"{r['id']}_{v}"] for v in sizes} for r in rows]
    detector = Detector(cfg, "rcbam")
    outputs = []
    for i, row in enumerate(rows, 1):
        image = imread(ROOT / cfg["dataset"] / "val/images" / (row["id"] + ".jpg"))
        views, _ = detector.views(image, sizes, cfg["post"])
        outputs.append(views)
        if i % 100 == 0:
            print(f"验证推理 {i}/{len(rows)}", flush=True)
    np.savez_compressed(path, **{f"{r['id']}_{v}": out[v] for r, out in zip(rows, outputs) for v in sizes})
    write_json(info, dict(signature=signature, sha256=sha256(path)))
    return outputs


def select_recipe(cfg, rows, manifest, weight):
    require_val(rows)
    base = ROOT / cfg["runs"]
    post = cfg["post"]
    if cfg["imgsz"] != 640 or post["conf"] != 0.25:
        raise ValueError("验证候选以 640 像素与固定置信度 0.25 为参照")
    dest = base / "selection.json"
    signature = dict(manifest=manifest, rcbam=weight, views=VIEWS, post=post)
    if dest.is_file():
        saved = read_json(dest)
        if saved["signature"] != signature:
            raise ValueError("已选择的推理方案与当前实验不符")
        return saved["recipe"]
    preds = validation_views(cfg, rows, signature)
    truths = [ground_truth(r) for r in rows]
    trials, counts = [], []
    for views in VIEWS:
        for iou in [post["iou"]] if len(views) == 1 else [0.50, 0.60]:
            merged = [fuse([p[v] for v in views], post, iou) for p in preds]
            for strength in (0.0, 0.5):
                boxes = [contextual_scores(b, strength, post["floor"]) for b in merged]
                records = [match(b, gt, post["conf"]) for b, gt in zip(boxes, truths)]
                metrics = aggregate(records, post["conf"])
                grid = count_grid(rows, boxes)
                best = min(grid, key=lambda r: (r["objective"], r["slope"]))
                rule = dict(base=best["base"], slope=best["slope"])
                check = evaluate_counts(rows, boxes, rule)
                if any(check[k] != best[k] for k in check):
                    raise RuntimeError("计数选参与逐图校验不一致")
                fixed = evaluate_counts(rows, boxes, dict(base=post["conf"], slope=0))
                idx = len(trials)
                counts.extend(dict(trial=idx, **r) for r in grid)
                result = dict(
                    trial=idx,
                    views=views,
                    iou=iou,
                    context=strength,
                    map50=metrics["map50"],
                    map=metrics["map"],
                    raw_mae=fixed["mae"],
                    raw_overlap=fixed["overlap_mae"],
                    **best,
                )
                trials.append(result)
                print(
                    f"候选 {idx} {views} IoU={iou} context={strength} "
                    f"AP50={metrics['map50']:.5f} overlap={best['overlap_mae']:.3f}",
                    flush=True,
                )
            write_csv(base / "validation.csv", trials)
            write_csv(base / "thresholds.csv", counts)
    # 接近最高 AP50 时优先减小高重叠图与全图的联合计数误差。
    floor = max(t["map50"] for t in trials) - 0.003
    selected = min(
        (t for t in trials if t["map50"] >= floor),
        key=lambda t: (t["objective"], -t["map50"], len(t["views"])),
    )
    recipe = {k: selected[k] for k in ("views", "iou", "context")}
    recipe["count"] = {k: selected[k] for k in ("base", "slope")}
    write_json(
        dest,
        dict(
            signature=signature,
            selected=selected,
            recipe=recipe,
            images=len(rows),
            overlap=sum(r["overlap"] for r in rows),
        ),
    )
    return recipe


def refine_counts(cfg, rows, initial):
    """在验证集比较初选方案和去掉最大分辨率的方案，校准计数阈值后再冻结。"""
    require_val(rows)
    base = ROOT / cfg["runs"]
    path = base / "calibration.json"
    digest = sha256(base / "selection.json")
    if path.is_file():
        saved = read_json(path)
        if saved["selection"] != digest:
            raise ValueError("计数校准与初选记录不符")
        return saved["recipe"]
    selection = read_json(base / "selection.json")
    preds = validation_views(cfg, rows, selection["signature"])
    post = cfg["post"]
    sizes = initial["views"]
    choices = [sizes]
    if len(set(map(abs, sizes))) > 1:
        choices.append([v for v in sizes if abs(v) < max(map(abs, sizes))])
    trials, table = [], []
    for idx, views in enumerate(choices):
        recipe = dict(initial, views=views)
        outputs = [combine_views(p, recipe, post) for p in preds]
        records = [match(b, ground_truth(r), post["conf"]) for r, b in zip(rows, outputs)]
        det = aggregate(records, post["conf"])
        grid = count_grid(rows, outputs, density=True)
        table.extend(dict(trial=idx, **r) for r in grid)
        chosen = min(grid, key=lambda r: (r["objective"], r["density"], r["slope"]))
        rule = {k: chosen[k] for k in ("base", "slope", "density", "sparse")}
        check = evaluate_counts(rows, outputs, rule)
        if any(check[k] != chosen[k] for k in check):
            raise RuntimeError("计数选参与逐图校验不一致")
        fixed = evaluate_counts(rows, outputs, dict(base=post["conf"], slope=0))
        trials.append(
            dict(
                recipe=dict(recipe, count=rule),
                map50=det["map50"],
                map=det["map"],
                raw=fixed,
                corrected=check,
                objective=chosen["objective"],
            )
        )
        print("计数校准", trials[-1], flush=True)
    first = selection["selected"]
    trials.append(
        dict(
            recipe=initial,
            map50=first["map50"],
            map=first["map"],
            raw=dict(mae=first["raw_mae"], overlap_mae=first["raw_overlap"]),
            corrected=dict(mae=first["mae"], overlap_mae=first["overlap_mae"]),
            objective=first["objective"],
        )
    )
    minimum = max(t["map50"] for t in trials) - 0.003
    winner = min((t for t in trials if t["map50"] >= minimum), key=lambda t: (t["objective"], -t["map50"]))
    write_csv(base / "calibration.csv", table)
    write_json(path, dict(selection=digest, trials=trials, **winner))
    return winner["recipe"]
