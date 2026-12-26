"""配置、文件校验和通用 I/O。"""

import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml

from src import ROOT


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))


def config(path=None):
    cfg = load_yaml(ROOT / "configs/default.yaml")
    if path:
        for key, value in load_yaml(path).items():
            if key not in cfg:
                raise KeyError(key)
            if isinstance(value, dict):
                if value.keys() - cfg[key].keys():
                    raise KeyError(value.keys() - cfg[key].keys())
                cfg[key].update(value)
            else:
                cfg[key] = value
    p = cfg["post"]
    if (
        not all(math.isfinite(v) for v in p.values())
        or not 0 < p["floor"] <= p["rescue_conf"] <= p["conf"] <= 1
        or p["sigma"] <= 0
    ):
        raise ValueError("检查置信度阈值及 sigma")
    if not isinstance(p["max_det"], int) or p["max_det"] <= 0:
        raise ValueError("最大检测数必须为正整数")
    if not 0 <= p["iou"] <= 1 or not 0 <= p["dup_iou"] <= 1 or min(p["dup_dist"], p["rescue_dist"]) < 0:
        raise ValueError("检查 IoU 和相对距离阈值")
    if not isinstance(cfg["imgsz"], int) or cfg["imgsz"] % 32 or cfg["imgsz"] < 64:
        raise ValueError("输入尺寸需为 32 的倍数")
    for key in ("rates", "sigmas"):
        values = cfg["tune"][key]
        if (
            not values
            or len(set(values)) != len(values)
            or any(v <= 0 or not math.isfinite(v) for v in values)
        ):
            raise ValueError(f"调参候选应为互不相同的有限正数 {key}")
    if not 0 <= cfg["occlusion"]["probability"] <= 1 or not 0 <= cfg["occlusion"]["max_fraction"] <= 1:
        raise ValueError("遮挡概率和面积比例须在 0 到 1 之间")
    if not 0 <= cfg["data"]["overlap"] <= 1:
        raise ValueError("标注框重叠阈值超出范围")
    if min(cfg["train"]["epochs"], cfg["train"]["batch"], cfg["tune"]["epochs"]) < 1:
        raise ValueError("训练轮数和批大小须为正数")
    fine = cfg["finetune"]
    if fine["initial"] is not None:
        if not isinstance(fine["initial"], str) or not fine["initial"].strip():
            raise ValueError("微调需要起始权重路径")
        if not isinstance(fine["freeze"], int) or not 0 <= fine["freeze"] <= 9:
            raise ValueError("冻结层数须在 0 到 9 之间")
        if any(not isinstance(fine[k], int) or fine[k] < 1 for k in ("max_repeat", "repeat_below")):
            raise ValueError("采样次数和频率阈值应为正整数")
    return cfg


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def imread(file):
    img = cv2.imdecode(np.fromfile(file, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法解码 {file}")
    return img


def imwrite(path, img):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    cv2.imencode(path.suffix, img)[1].tofile(path)


def device(cfg):
    import torch

    d = str(cfg["device"])
    if d == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return "cuda:0" if d in ("0", "cuda") else d
