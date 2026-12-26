"""第二阶段实验。验证参数锁定后，原基线、同配方微调和残差 CBAM 共用推理方案。"""

import gc
from time import perf_counter

import numpy as np
import torch

from src import ROOT
from src.data.prepare import scenes, verify
from src.engine.calibration import refine_counts, select_recipe
from src.engine.evaluation import read_frame
from src.engine.inference import Detector, combine_views
from src.engine.training import environment
from src.metrics.refinement import GROUPS, recompute_refined
from src.utils.io import device, read_json, sha256, write_csv, write_json


def check_training(cfg, variant, manifest):
    folder = ROOT / cfg["runs"] / variant
    spec = read_json(folder / "experiment.json")["signature"]
    complete = read_json(folder / "complete.json")
    if (
        spec["smoke"]
        or spec["variant"] != variant
        or complete["variant"] != variant
        or spec["manifest"] != manifest
        or complete["manifest"] != manifest
        or spec["weights"] != sha256(ROOT / cfg["finetune"]["initial"])
        or complete["sha256"] != sha256(folder / "weights/best.pt")
        or any(spec[k] != cfg[k] for k in ("finetune", "seed", "imgsz", "train", "occlusion", "post"))
    ):
        raise ValueError(f"{variant} 的微调记录、权重或划分与配置不符")
    return complete["sha256"]


def freeze_refined(cfg, rows, audit, val_only):
    base = ROOT / cfg["runs"]
    manifest = audit["manifest"]
    refined = check_training(cfg, "rcbam", manifest)
    val = [r for r in rows if r["split"] == "val"]
    initial = select_recipe(cfg, val, manifest, refined)
    recipe = refine_counts(cfg, val, initial)
    print("验证集选定", recipe, flush=True)
    if val_only and not (base / "baseline/complete.json").exists():
        print("计数校准和推理参数已写入 calibration.json，待无注意力对照训练完成后冻结两份权重。")
        return
    control = check_training(cfg, "baseline", manifest)
    frozen = dict(
        manifest=manifest,
        scenes=audit["scenes"],
        imgsz=cfg["imgsz"],
        post=cfg["post"],
        initial=sha256(ROOT / cfg["finetune"]["initial"]),
        weights=dict(rcbam=refined, baseline=control),
        recipe=recipe,
        selection=sha256(base / "selection.json"),
        calibration=sha256(base / "calibration.json"),
    )
    dest = base / "frozen.json"
    if dest.exists() and read_json(dest) != frozen:
        raise ValueError("微调冻结配置已变更，请另设实验目录")
    if not dest.exists():
        write_json(dest, frozen)
    return frozen


def infer_groups(cfg, rows, frozen, raw):
    if not rows or any(r["split"] != "test" for r in rows):
        raise ValueError("只允许使用测试集")
    recipe, post = frozen["recipe"], frozen["post"]
    sizes = list(dict.fromkeys([cfg["imgsz"], *recipe["views"]]))
    for name, variant, initial in (
        ("baseline", "baseline", ROOT / cfg["finetune"]["initial"]),
        ("tuned", "baseline", None),
        ("rcbam", "rcbam", None),
    ):
        model = Detector(cfg, variant, initial)
        single, fused, elapsed = {}, {}, []
        for row in rows[:10]:
            model.views(read_frame(cfg, row), sizes, post)
        for i, row in enumerate(rows, 1):
            img = read_frame(cfg, row)
            start = perf_counter()
            outputs, _ = model.views(img, sizes, post)
            single[row["id"]] = outputs[cfg["imgsz"]]
            fused[row["id"]] = combine_views(outputs, recipe, post)
            elapsed.append(dict(id=row["id"], total_ms=1000 * (perf_counter() - start)))
            if i % 100 == 0:
                print(f"测试推理 {name} {i}/{len(rows)}", flush=True)
        for tag, values in ((name, single), (name + "_fused", fused)):
            tmp = raw / f"{tag}.tmp.npz"
            np.savez_compressed(tmp, **values)
            tmp.replace(raw / f"{tag}.npz")
        write_csv(raw / f"{name}_time.csv", elapsed)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def evaluate_refined(cfg, recalc=False, val_only=False):
    dest = ROOT / cfg["results"]
    raw = dest / "raw"
    index = raw / "index.json"
    if not recalc:
        audit = verify(cfg)
        rows = read_json(ROOT / cfg["dataset"] / "manifest.json")
        frozen = freeze_refined(cfg, rows, audit, val_only)
        if val_only:
            return
        if index.is_file():
            raise FileExistsError("已完成本轮测试，可用 --recompute 复算或另设结果目录")
        test = [r for r in rows if r["split"] == "test"]
        review = scenes(cfg, rows)
        if not review:
            raise ValueError("缺少堆叠场景复核表")
        raw.mkdir(parents=True, exist_ok=True)
        infer_groups(cfg, test, frozen, raw)
        write_json(raw / "targets.json", dict(rows=test, scenes=review))
        files = [
            "targets.json",
            *(k + ".npz" for k in GROUPS),
            *(k + "_time.csv" for k in ("baseline", "tuned", "rcbam")),
        ]
        write_json(
            index,
            dict(
                frozen=frozen,
                device=device(cfg),
                env=environment(),
                bootstrap=cfg["benchmark"]["bootstrap"],
                seed=cfg["seed"],
                files={k: sha256(raw / k) for k in files},
            ),
        )
    print("正在按图复算检测、计数和配对区间", flush=True)
    out = recompute_refined(raw, dest)
    for name, data in out["groups"].items():
        print(
            f"{name} mAP50={data['all']['detection']['map50']:.5f} "
            f"堆叠 MAE={data['stacked']['raw']['mae']:.3f} "
            f"校正后={data['stacked']['corrected']['mae']:.3f}",
            flush=True,
        )
