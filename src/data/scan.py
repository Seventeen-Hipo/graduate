"""读取 ZIP 内容，不解压路径。缓存原图与初筛记录以便离线复核。"""

from collections import Counter, defaultdict
import hashlib
import math
from pathlib import PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

from src import NAMES, ROOT
from src.utils.io import read_json, sha256, write_json

CACHE = ROOT / "datasets/.audit"


def parse(text, nc, mapping):
    rows, duplicates = [], 0
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5 or not fields[0].isdigit() or int(fields[0]) >= nc:
            raise ValueError(f"非法类别或列数，行 {lineno}")
        k = int(fields[0])
        x, y, w, h = map(float, fields[1:])
        edges = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        if not all(map(math.isfinite, edges)) or min(w, h) <= 0:
            raise ValueError(f"尺寸非法，行 {lineno}")
        if min(edges) < -1e-5 or max(edges) > 1.00001:
            raise ValueError(f"框越界，行 {lineno}")
        if k not in mapping:
            continue
        left, top, right, bottom = [min(1.0, max(0.0, z)) for z in edges]
        if min(right - left, bottom - top) < 1e-7:
            raise ValueError(f"框退化，行 {lineno}")
        row = [
            mapping[k],
            *[round(v, 8) for v in ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)],
        ]
        if row in rows:
            duplicates += 1
        else:
            rows.append(row)
    return rows, duplicates


def features(img):
    # 统一亮度、尺寸后比较水平与垂直翻转。低频 DCT 先筛选，再比较相关性。
    gray = cv2.cvtColor(cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.float32)
    hashes = []
    for a in (1, -1):
        for b in (1, -1):
            dct = cv2.dct(gray[::a, ::b])[:8, :8]
            hashes.append(int.from_bytes(np.packbits(dct > np.median(dct)).tobytes(), "big"))
    gray -= gray.mean()
    return hashes, gray / max(np.linalg.norm(gray), 1e-8)


class Union:
    def __init__(self, keys):
        self.parent = {k: k for k in keys}

    def root(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, *keys):
        roots = [self.root(k) for k in keys]
        if roots:
            rep = min(roots)
            for key in roots:
                self.parent[key] = rep


def group_photos(records, thumbs, issues):
    groups = Union(records)
    pixels, triples, sequences = defaultdict(list), defaultdict(list), defaultdict(list)
    for k, item in records.items():
        pixels[item["pixels"]].append(k)
        prefix = PurePosixPath(item["member"]).stem.split(".rf.")[0]
        if item["source"] == "fruits" and item["original"] == "train":
            triples[prefix].append(k)
        if item["source"] == "lvis" and item["original"] == "test":
            sequences[prefix.split("_")[1]].append(k)
    for ids in sequences.values():
        groups.join(*ids)
    for ids in triples.values():
        if len(ids) > 1:
            groups.join(*ids)
            for k in ids[1:]:
                issues.append([k, "离线增强副本", ids[0]])
                records[k]["skip"] = True

    # 优先保留非离线增强版本。不同视角只合组，不移除。
    def priority(k):
        return records[k]["augmented"], k

    for ids in pixels.values():
        groups.join(*ids)
        for k in sorted(ids, key=priority)[1:]:
            records[k]["skip"] = True
            issues.append([k, "像素相同", min(ids, key=priority)])
    keys = sorted((k for k in records if not records[k].get("skip")), key=priority)
    # 将 64 位分为 9 块；若汉明距离 <=8，至少有 1 块相同。
    buckets = defaultdict(set)
    pairs = []
    for k in keys:
        h = records[k]["hashes"][0]
        found = set()
        for i in range(9):
            found.update(buckets[i, (h >> (7 * i)) & (255 if i == 8 else 127)])
        for j in sorted(found, key=priority):
            if min((h ^ v).bit_count() for v in records[j]["hashes"]) > 8:
                continue
            corr = max(float(np.sum(thumbs[k] * thumbs[j][::a, ::b])) for a in (1, -1) for b in (1, -1))
            if corr < 0.87:
                continue
            groups.join(k, j)
            pairs.append([j, k, round(corr, 5)])
            if corr >= 0.975 and not records[j].get("skip") and not records[k].get("skip"):
                records[k]["skip"] = True
                issues.append([k, "近重复", j])
        for v in records[k]["hashes"]:
            for i in range(9):
                buckets[i, (v >> (7 * i)) & (255 if i == 8 else 127)].add(k)
    for k, item in records.items():
        item["group"] = groups.root(k)
    return pairs


def scan(cfg, refresh=False):
    cv2.setNumThreads(1)
    sources = cfg["data"]["sources"]
    fingerprint = {s: dict(o, sha256=sha256(ROOT / o["file"])) for s, o in sources.items()}
    dest = CACHE / "index.json"
    if not refresh and dest.exists():
        cached = read_json(dest)
        if cached["sources"] == fingerprint:
            return cached
    (CACHE / "images").mkdir(parents=True, exist_ok=True)
    records, thumbs, issues, stats = {}, {}, [], Counter()
    for source, opts in sources.items():
        with ZipFile(ROOT / opts["file"]) as z:
            yamls = {z.read(f) for f in z.infolist() if f.filename.endswith("data.yaml")}
            if len(yamls) != 1:
                raise ValueError(f"{source} 类别文件冲突")
            names = yaml.safe_load(yamls.pop())["names"]
            mapping = {v: i for i, v in enumerate(opts["ids"]) if v is not None}
            for raw, new in mapping.items():
                if names[raw] not in {
                    NAMES[new],
                    "kiwi fruit" if new == 7 else "orange/orange fruit" if new == 2 else NAMES[new],
                }:
                    raise ValueError(f"{source} 类别表发生变化 {raw} {names[raw]}")
            files = set(z.namelist())
            photos = sorted(n for n in files if n.lower().endswith(".jpg"))
            stats[source + "_images"] = len(photos)
            for i, n in enumerate(photos):
                label = n.replace("images/", "labels/")[:-4] + ".txt"
                k = ("F" if source == "fruits" else "L") + f"{i:04d}"
                try:
                    if label not in files:
                        raise ValueError("缺失标注")
                    labels, dup = parse(z.read(label).decode("utf-8-sig"), len(names), mapping)
                    stats["duplicate_boxes"] += dup
                    if not labels:
                        stats["no_target"] += 1
                        # 仅收集 Roboflow 其他类供复核，最终只纳入经确认的困难负样本。
                        if source != "fruits":
                            continue
                    raw = z.read(n)
                    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    if img is None or min(img.shape[:2]) < 10 or not raw.endswith(b"\xff\xd9"):
                        raise ValueError("图片损坏或过小")
                    hashes, thumbs[k] = features(img)
                    split = next(p for p in n.split("/") if p in {"train", "val", "valid", "test"})
                    records[k] = dict(
                        id=k,
                        source=source,
                        original=split,
                        member=n,
                        labels=labels,
                        size=list(img.shape[:2]),
                        hashes=hashes,
                        pixels=hashlib.sha256(img).hexdigest(),
                        augmented=source == "fruits" and split == "train",
                    )
                    (CACHE / "images" / f"{k}.jpg").write_bytes(raw)
                    if labels:
                        stats[source + "_positive"] += 1
                except (ValueError, OSError) as exc:
                    stats["bad"] += 1
                    issues.append([k, str(exc), n])
            for n in sorted(files):
                if (
                    n.endswith(".txt")
                    and "labels/" in n
                    and n.replace("labels/", "images/")[:-4] + ".jpg" not in files
                ):
                    issues.append(["", "孤立标签", n])
    pairs = group_photos(records, thumbs, issues)
    info = dict(sources=fingerprint, stats=dict(stats), records=records, issues=issues, pairs=pairs)
    write_json(dest, info)
    print(stats, "近似对", len(pairs), "初筛剩余", sum(not r.get("skip") for r in records.values()))
    return info
