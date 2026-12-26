"""在同一验证集、同一硬 NMS 下测量各模型的 AP 和 CBAM 输入输出范数。"""

import argparse

import numpy as np
import torch

from src import NAMES, ROOT
from src.data.prepare import verify
from src.engine.evaluation import read_frame
from src.engine.inference import Detector
from src.engine.refinement import repeat_indices
from src.metrics.detection import aggregate, match
from src.postprocess.boxes import ground_truth
from src.utils.io import config, read_json, sha256, write_json


def training_check(cfg, train):
    opts = cfg["finetune"]
    labels = [{"cls": np.array([b[0] for b in r["labels"]])} for r in train]
    indices = repeat_indices(labels, opts["repeat_below"], opts["max_repeat"])
    freq = np.bincount(indices, minlength=len(train))
    images = {}
    for i, name in enumerate(NAMES):
        selected = [i in r["cls"] for r in labels]
        images[name] = dict(before=sum(selected), after=int(freq[selected].sum()))
    a = torch.load(ROOT / opts["initial"], map_location="cpu", weights_only=True)["ema"]
    b = torch.load(ROOT / cfg["runs"] / "rcbam/weights/best.pt", map_location="cpu", weights_only=True)["ema"]
    return dict(
        train=len(train),
        samples=len(indices),
        repeats=np.bincount(freq).tolist(),
        images=images,
        attention_norms={k: float(t.norm()) for k, t in b.items() if k.startswith("model.9.1.")},
        frozen_layer_max_change=max(
            (float((t - a[k]).abs().max()) for k, t in b.items() if int(k.split(".")[1]) < opts["freeze"]),
            default=0.0,
        ),
        head_max_weight_change=max(
            float((t - a[k]).abs().max())
            for k, t in b.items()
            if k.startswith("model.22.") and k.endswith(".weight")
        ),
    )


def probe(cfg, rows, variant):
    if not rows or any(r["split"] != "val" for r in rows):
        raise ValueError("诊断只使用验证集")
    detector = Detector(cfg, variant)
    stats, records = [], []

    def inspect(layer, inputs, output):
        x = inputs[0]
        channels = layer.gate(layer.shared(x.mean((2, 3), True)) + layer.shared(x.amax((2, 3), True)))
        t = x * channels
        spatial = layer.gate(layer.spatial(torch.cat([t.mean(1, True), t.amax(1, True)], dim=1)))
        stats.append(torch.stack([channels.mean(), spatial.mean(), output.norm() / x.norm().clamp_min(1e-9)]))

    if variant != "baseline":
        detector.model.model[9][1].register_forward_hook(inspect)
    for row in rows:
        boxes, _ = detector.predict(read_frame(cfg, row), "nms", cfg["post"]["floor"])
        records.append(match(boxes, ground_truth(row), cfg["post"]["conf"]))
    result = aggregate(records, cfg["post"]["conf"])
    result.update(model=detector.meta, sha256=sha256(detector.path))
    if stats:
        vals = torch.stack(stats).mean(0).cpu().tolist()
        result["gates"] = dict(zip(("channel_mean", "spatial_mean", "l2_ratio"), vals))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/refine.yaml")
    args = parser.parse_args()
    cfg = config(args.config)
    base = config()
    audit = verify(cfg)
    if base["dataset"] != cfg["dataset"] or base["imgsz"] != cfg["imgsz"] or base["post"] != cfg["post"]:
        raise ValueError("诊断需要统一数据与推理设置")
    manifest = read_json(ROOT / cfg["dataset"] / "manifest.json")
    train = [r for r in manifest if r["split"] == "train"]
    write_json(ROOT / cfg["results"] / "diagnosis/training.json", training_check(cfg, train))
    rows = [r for r in manifest if r["split"] == "val"]
    for name, settings, variant in (
        ("baseline", base, "baseline"),
        ("cbam", base, "cbam"),
        ("rcbam", cfg, "rcbam"),
        ("tuned", cfg, "baseline"),
    ):
        result = probe(settings, rows, variant)
        if result["model"]["manifest"] != audit["manifest"]:
            raise ValueError("权重与数据不匹配")
        print(name, result["map50"], result.get("gates"), flush=True)
        write_json(ROOT / cfg["results"] / "diagnosis" / (name + ".json"), result)


if __name__ == "__main__":
    main()
