"""验证集调参后冻结模型与后处理，独立测试集只用于最终评估。"""

import gc

import numpy as np
import torch

from src import ROOT
from src.data.prepare import scenes, verify
from src.engine.inference import Detector
from src.engine.training import environment
from src.metrics.detection import aggregate, match
from src.metrics.experiment import GROUPS, recompute
from src.postprocess.boxes import ground_truth
from src.utils.io import device, imread, read_json, sha256, write_csv, write_json


def read_frame(cfg, row):
    return imread(ROOT / cfg["dataset"] / row["split"] / "images" / (row["id"] + ".jpg"))


def training_info(cfg, manifest):
    base = ROOT / cfg["runs"]
    specs, weights = {}, {}
    for variant in ("baseline", "cbam"):
        root = base / variant
        spec = read_json(root / "experiment.json")["signature"]
        stats = read_json(root / "complete.json")
        if (
            spec["smoke"]
            or spec["manifest"] != manifest
            or stats["manifest"] != manifest
            or spec["variant"] != variant
            or stats["variant"] != variant
            or spec["imgsz"] != cfg["imgsz"]
        ):
            raise ValueError(f"{variant} 的训练记录不符合本次评价要求")
        weight = sha256(root / "weights/best.pt")
        if weight != stats["sha256"]:
            raise ValueError(f"{variant} 最佳权重摘要不一致")
        specs[variant] = {k: v for k, v in spec.items() if k != "variant"}
        weights[variant] = weight
    if specs["baseline"] != specs["cbam"]:
        raise ValueError("基线与 CBAM 训练条件不同")
    return weights


def sweep(cfg, rows, variant, detector):
    """只输入验证集，三个 σ 复用同一次模型前向结果。"""
    if not rows or any(r["split"] != "val" for r in rows):
        raise ValueError("超参数选择仅允许使用验证集")
    trials = {float(s): [] for s in cfg["tune"]["sigmas"]}
    p = cfg["post"]
    errors = {s: [] for s in trials}
    for i, row in enumerate(rows, 1):
        gt = ground_truth(row)
        raw, geom = detector.forward(read_frame(cfg, row))
        for sigma in trials:
            boxes = detector.decode(raw, geom, "soft", dict(p, sigma=sigma), p["floor"])
            trials[sigma].append(match(boxes, gt, p["conf"]))
            errors[sigma].append(abs(int((boxes[:, 4] >= p["conf"]).sum()) - len(gt)))
        if i % 100 == 0:
            print(f"验证集 {variant} {i}/{len(rows)}", flush=True)
    out = []
    for sigma, records in trials.items():
        result = aggregate(records, p["conf"])
        out.append(
            dict(
                variant=variant,
                sigma=sigma,
                images=len(rows),
                map50=result["map50"],
                map=result["map"],
                mae=float(np.mean(errors[sigma])),
            )
        )
    return out


def freeze_config(cfg, rows, manifest, weights):
    base = ROOT / cfg["runs"]
    path = base / "frozen.json"
    settings = dict(
        manifest=manifest,
        weights=weights,
        imgsz=cfg["imgsz"],
        initial_post=cfg["post"],
        sigmas=cfg["tune"]["sigmas"],
    )
    if path.exists():
        frozen = read_json(path)
        if any(frozen[k] != v for k, v in settings.items()):
            raise ValueError("冻结配置与当前实验不一致，请使用独立实验目录")
        return frozen
    val = [r for r in rows if r["split"] == "val"]
    trials = []
    for variant in ("baseline", "cbam"):
        detector = Detector(cfg, variant)
        trials.extend(sweep(cfg, val, variant, detector))
        del detector
        gc.collect()
        torch.cuda.empty_cache()

    # 选两种骨干平均 mAP50 最高者。相同则看计数 MAE，仍相同优先较小 σ。
    def rank(sigma):
        selected = [x for x in trials if x["sigma"] == sigma]
        return (-sum(x["map50"] for x in selected), sum(x["mae"] for x in selected), sigma)

    sigma = min(cfg["tune"]["sigmas"], key=rank)
    out = dict(settings, post=dict(cfg["post"], sigma=sigma), trials=trials)
    write_csv(base / "sigma_selection.csv", trials)
    write_json(path, out)
    print("已冻结统一后处理参数 sigma", sigma, flush=True)
    return out


def infer_test(cfg, test, variant, detector, frozen, raw_dir):
    """分别计算硬 NMS、Soft-NMS，不在其中一类的输出上再次抑制。"""
    if not test or any(r["split"] != "test" for r in test):
        raise ValueError("仅允许独立测试集")
    groups = {k: m for k, (v, m) in GROUPS.items() if v == variant}
    outputs = {k: {} for k in groups}
    post = frozen["post"]
    for i, row in enumerate(test, 1):
        raw, geom = detector.forward(read_frame(cfg, row))
        for k, mode in groups.items():
            outputs[k][row["id"]] = detector.decode(raw, geom, mode, post, post["floor"])
        if i % 100 == 0:
            print(f"测试集 {variant} {i}/{len(test)}", flush=True)
    for k in groups:
        tmp = raw_dir / (k + ".tmp.npz")
        np.savez_compressed(tmp, **outputs[k])
        tmp.replace(raw_dir / (k + ".npz"))


def benchmark(cfg, test, detector, mode, post):
    """每张图先完成磁盘读取与解码，计时范围是 letterbox 至原图坐标检测框。"""
    bench = cfg["benchmark"]
    if not test or bench["repeats"] < 1:
        raise ValueError("测速图像数与重复轮数应为正")
    warmup = [read_frame(cfg, row) for row in test[: max(1, min(len(test), 10))]]
    for j in range(bench["warmup"]):
        detector.predict(warmup[j % len(warmup)], mode, post["conf"], post)
    rounds, series = [], []
    for repeat in range(bench["repeats"]):
        times = []
        for row in test:
            _, elapsed = detector.predict(read_frame(cfg, row), mode, post["conf"], post)
            times.append(elapsed)
            series.append(dict(repeat=repeat + 1, id=row["id"], **elapsed))
        avg = {k: float(np.mean([v[k] for v in times])) for k in times[0]}
        rounds.append(dict(**avg, fps=1000 / avg["total_ms"]))
    avg = {k: float(np.mean([v[k] for v in rounds])) for k in times[0]}
    return dict(
        **avg,
        fps=1000 / avg["total_ms"],
        forward_fps=1000 / avg["forward_ms"],
        rounds=rounds,
        warmup=bench["warmup"],
        n=len(test),
        conf=post["conf"],
    ), series


def evaluate(cfg, recalc=False, val_only=False):
    audit = verify(cfg)
    data = ROOT / cfg["dataset"]
    rows = read_json(data / "manifest.json")
    weights = training_info(cfg, audit["manifest"])
    if recalc and not (ROOT / cfg["runs"] / "frozen.json").exists():
        raise FileNotFoundError("缺少冻结配置，无法复算")
    frozen = freeze_config(cfg, rows, audit["manifest"], weights)
    if val_only:
        return
    test = [r for r in rows if r["split"] == "test"]
    review = scenes(cfg, rows)
    if not review:
        raise ValueError("缺少测试场景复核记录")
    dest = ROOT / cfg["results"]
    raw_dir = dest / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    index = raw_dir / "index.json"
    context = dict(frozen=frozen, scenes=audit["scenes"])
    if index.exists():
        meta = read_json(index)
        if any(meta[key] != val for key, val in context.items()):
            raise ValueError("原始结果属于其他实验，请另设 results 目录")
    if recalc:
        meta = read_json(index)
        if meta.get("statistics") != dict(seed=cfg["seed"], bootstrap=cfg["benchmark"]["bootstrap"]):
            raise ValueError("请按原定抽样种子与次数复算")
        for file, digest in meta["files"].items():
            if sha256(raw_dir / file) != digest:
                raise ValueError(f"文件校验失败 {file}")
        speed = read_json(raw_dir / "timing.json")
    else:
        speed = {}
        for variant in ("baseline", "cbam"):
            detector = Detector(cfg, variant)
            infer_test(cfg, test, variant, detector, frozen, raw_dir)
            for group, (v, mode) in GROUPS.items():
                if v == variant:
                    speed[group], timing = benchmark(cfg, test, detector, mode, frozen["post"])
                    write_csv(raw_dir / (group + "_timing.csv"), timing)
                    print(f"{group} 端到端 {speed[group]['fps']:.2f} FPS", flush=True)
            del detector
            gc.collect()
            torch.cuda.empty_cache()
        write_json(raw_dir / "timing.json", speed)
        # 仅保留复算所需的测试真值。离线核验不需要原图、训练权重或 GPU。
        write_json(raw_dir / "targets.json", dict(rows=test, scenes=review))
        files = ["timing.json", "targets.json"] + [
            k + suffix for k in GROUPS for suffix in (".npz", "_timing.csv")
        ]
        write_json(
            index,
            dict(
                context,
                device=device(cfg),
                env=environment(),
                statistics=dict(seed=cfg["seed"], bootstrap=cfg["benchmark"]["bootstrap"]),
                files={k: sha256(raw_dir / k) for k in files},
            ),
        )
    metrics = recompute(cfg, test, review, frozen, speed, dest)
    for k, subsets in metrics["groups"].items():
        values = subsets["all"]
        print(f"{k} mAP@0.5={values['detection']['map50']:.5f} MAE={values['raw']['mae']:.4f}")
