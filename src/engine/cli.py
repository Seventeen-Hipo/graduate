"""检测与计数脚本共用入口。支持文件夹、中文路径、CPU 与 GPU。"""

import argparse
import math
from pathlib import Path
from time import perf_counter

from src import CN, NAMES, ROOT
from src.engine.inference import Detector
from src.postprocess.counting import correct, summary
from src.postprocess.fusion import calibrated_counts, count_threshold
from src.utils.drawing import result_image
from src.utils.io import config, imread, imwrite, write_csv, write_json


def detections(boxes):
    return [
        dict(
            xyxy=[round(float(i), 3) for i in b[:4]],
            confidence=float(b[4]),
            class_id=int(b[5]),
            name=NAMES[int(b[5])],
            label=CN[int(b[5])],
        )
        for b in boxes
    ]


def files(source):
    src = Path(source)
    if src.is_file():
        return [src]
    if not src.is_dir():
        raise FileNotFoundError(src)
    images = sorted(
        f
        for f in src.iterdir()
        if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".bmp", ".png", ".tif", ".tiff", ".webp"}
    )
    if not images:
        raise ValueError("目录中没有可处理的图像")
    return images


def main(counting=False):
    kind = "count" if counting else "predict"
    parser = argparse.ArgumentParser(description="多类水果自动计数" if counting else "多类水果检测")
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config")
    parser.add_argument("--device", help="cpu 或 0")
    parser.add_argument("--weights", type=Path, help="由 train.py 生成的权重")
    parser.add_argument("--variant", choices=["baseline", "cbam", "rcbam"])
    parser.add_argument("--mode", choices=["nms", "soft", "fused"])
    parser.add_argument("--conf", type=float, help="覆盖默认置信度阈值")
    parser.add_argument("--sigma", type=float, help="覆盖高斯 Soft-NMS 的衰减参数")
    if counting:
        parser.add_argument("--no-correction", action="store_true", help="只使用置信度阈值")
    args = parser.parse_args()
    paths = files(args.source)
    # 正常情况下输出以文件主名命名。输入同时含同名 JPG 和 PNG 时保留扩展名以避免覆盖。
    keep_suffix = len({p.stem.casefold() for p in paths}) != len(paths)
    cfg = config(args.config)
    if args.device:
        cfg["device"] = args.device
    out = args.output or ROOT / cfg["results"] / kind
    if out.resolve() == paths[0].parent.resolve():
        parser.error("请将结果输出到与原图不同的目录，避免覆盖原文件")
    refine = bool(cfg["finetune"]["initial"])
    detector = Detector(cfg, args.variant or ("rcbam" if refine else "cbam"), args.weights)
    args.mode = args.mode or ("fused" if detector.recipe else "nms" if refine else "soft")
    if args.mode == "fused" and not detector.recipe:
        parser.error("请先使用微调配置完成验证冻结，或指定 --mode nms")
    post = detector.post.copy()
    if args.conf is not None:
        if not 0 < args.conf <= 1:
            parser.error("conf 应在 (0, 1] 范围内")
        post["conf"] = args.conf
        post["rescue_conf"] = min(args.conf, post["rescue_conf"])
    if args.sigma is not None:
        if not args.sigma > 0 or not math.isfinite(args.sigma):
            parser.error("sigma 应为正数")
        post["sigma"] = args.sigma
    use_correction = counting and not args.no_correction
    threshold = post["rescue_conf"] if counting else post["conf"]
    if args.mode == "fused":
        threshold = post["floor"]
        if args.conf is not None and counting:
            use_correction = False  # 用户明确设置的固定阈值优先。
    # 提前加载硬 NMS 扩展，避免将模块首次导入时间归入单张检测。
    if args.mode == "nms":
        from torchvision import ops

        if not hasattr(ops, "nms"):
            raise RuntimeError("torchvision 缺少 NMS 算子")
    rows = []
    for path in paths:
        img = imread(path)
        preds, times = detector.predict(img, args.mode, threshold, post)
        start = perf_counter()
        if args.mode == "fused":
            raw, dedup, fixed = calibrated_counts(preds, detector.recipe["count"], post["conf"])
        else:
            raw, dedup, fixed = correct(preds, post) if counting else (preds, preds, preds)
        selected = fixed if use_correction else raw
        totals = summary(selected)
        times["count_ms"] = (perf_counter() - start) * 1000 if counting else 0.0
        meta = dict(
            source=str(path.resolve()),
            size_hw=list(img.shape[:2]),
            model=detector.meta,
            device=str(detector.device),
            mode=args.mode,
            post=post,
            corrected=use_correction,
            frozen_weights=detector.frozen,
            weights=str(detector.path),
            imgsz=cfg["imgsz"],
            **totals,
            timing=times,
            boxes=detections(selected),
        )
        if args.mode == "fused":
            meta["recipe"] = detector.recipe
            meta["threshold_used"] = (
                count_threshold(preds, detector.recipe["count"]) if use_correction else post["conf"]
            )
        if counting:
            meta.update(
                before=summary(raw),
                deduplicated=summary(dedup),
                after=summary(fixed),
                candidates=detections(preds),
            )
        name = path.name if keep_suffix else path.stem
        write_json(out / (name + ".json"), meta)
        marked = result_image(img, selected, counting=counting, before=len(raw) if use_correction else None)
        imwrite(out / (name + ".jpg"), marked)
        rows.append(
            dict(
                image=path.name,
                **totals["counts"],
                total=totals["total"],
                before=len(raw),
                after=len(fixed),
                **times,
            )
        )
        breakdown = " ".join(
            f"{cn} {totals['counts'][en]}" for cn, en in zip(CN, NAMES) if totals["counts"][en]
        )
        print(f"{path.name} 共 {len(selected)} 个  {breakdown}  检测 {times['total_ms']:.2f} ms")
    write_csv(out / "summary.csv", rows)
    print("结果已保存至", out)


if __name__ == "__main__":
    main()
