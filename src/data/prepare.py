"""按原图组贪心分层，导出独立、可审计的标准 YOLO 数据集。"""

import csv
import random
from collections import Counter, defaultdict

import numpy as np
import yaml

from src import NAMES, ROOT, SPLITS
from src.data.scan import CACHE, Union, parse, scan
from src.utils.io import load_yaml, read_json, sha256, write_csv, write_json


def max_overlap(labels):
    best = 0.0
    if len(labels) < 2:
        return best
    arr = np.array(labels)
    for c in set(arr[:, 0]):
        rows = arr[arr[:, 0] == c]
        if len(rows) < 2:
            continue
        xy, wh = rows[:, 1:3], rows[:, 3:]
        a, b = xy - wh / 2, xy + wh / 2
        area = wh.prod(1)
        inter = (np.minimum(b[:, None], b) - np.maximum(a[:, None], a)).clip(0).prod(2)
        iou = inter / (area[:, None] + area - inter)
        np.fill_diagonal(iou, 0)
        best = max(best, float(iou.max()))
    return best


def partition(items, ratios, seed, fixed_test=None):
    if not np.isclose(sum(ratios), 1) or min(ratios) <= 0 or len(ratios) != 3:
        raise ValueError("划分比例之和应为 1")
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in items:
        groups[row["group"]].append(row)
    if fixed_test is not None and fixed_test - {r["id"] for r in items}:
        raise ValueError("锁定的测试样本已被移除，请核查复核表")

    def tokens(row):
        n = len(row["labels"])
        return [
            "total",
            row["source"],
            "overlap" + str(row["overlap"]),
            "density" + str(sum(n >= s for s in (2, 5, 20, 100, 301))),
            *sorted({b[0] for b in row["labels"]}),
        ]

    feats = {g: Counter(t for row in rows for t in tokens(row)) for g, rows in groups.items()}
    total = Counter(t for r in items for t in tokens(r))
    sizes = [Counter() for _ in ratios]
    keys = sorted(groups)
    rng.shuffle(keys)

    # 仅剩离线增强版的组全部进训练集。剩余按罕见类优先、目标缺口最大分配。
    def rank(g):
        return (
            not any(r["augmented"] for r in groups[g]),
            min((total[c] for c in feats[g] if isinstance(c, int)), default=len(items)),
            -len(groups[g]),
        )

    for g in sorted(keys, key=rank):
        if fixed_test is not None:
            # 复核完成后锁定独立测试集，按相同规则分配剩余组。
            test_ids = [r["id"] in fixed_test for r in groups[g]]
            if any(test_ids) and (not all(test_ids) or not rank(g)[0]):
                raise ValueError(f"复核表拆散了原图组或包含离线增强图 {g}")
            candidates = [2] if all(test_ids) else [0, 1] if rank(g)[0] else [0]
        else:
            candidates = range(3) if rank(g)[0] else [0]

        def score(i):
            def delta(t):
                target = total[t] * ratios[i]
                return (target - sizes[i][t]) / max(1, target)

            def weight(t):
                return 4 if isinstance(t, int) else 0.65

            deficit = sum(weight(t) * delta(t) * v for t, v in feats[g].items()) / len(groups[g])
            return (
                sizes[i]["total"] + len(groups[g]) <= round(ratios[i] * len(items)),
                deficit + 4 * delta("total"),
                ratios[i],
            )

        i = max(candidates, key=score)
        sizes[i].update(feats[g])
        for row in groups[g]:
            row["split"] = SPLITS[i]
    if fixed_test is not None:
        # 离线增强组被限制在训练集，可能挤压稀有类。交换等大的单图组降低分层误差。
        # 测试集保持锁定，优化仅考虑 train 与 val 的相对比例。
        singles = [
            g
            for g in keys
            if len(groups[g]) == 1 and not groups[g][0]["augmented"] and groups[g][0]["split"] != "test"
        ]
        features = list(total)

        def vec(c):
            return np.array([c[t] for t in features], dtype=float)

        counts = vec(sizes[0]) + vec(sizes[1])
        target = counts * ratios[1] / (ratios[0] + ratios[1])
        weights = np.array([4.0 if isinstance(t, int) else 1.0 for t in features]) / np.maximum(1.0, target)
        diff = vec(sizes[1]) - target
        matrix = np.array([vec(feats[g]) for g in singles])
        for _ in range(3):
            changed = False
            in_train = np.array([groups[g][0]["split"] == "train" for g in singles])
            for i in np.flatnonzero(~in_train):
                cost = ((diff + matrix - matrix[i]) ** 2) @ weights
                cost[~in_train] = np.inf
                j = int(cost.argmin())
                if cost[j] + 1e-9 >= (diff**2) @ weights:
                    continue
                left, right = singles[i], singles[j]
                groups[left][0]["split"], groups[right][0]["split"] = "train", "val"
                in_train[i], in_train[j] = True, False
                for counter, add, remove in ((sizes[0], left, right), (sizes[1], right, left)):
                    counter.update(feats[add])
                    counter.subtract(feats[remove])
                diff += matrix[j] - matrix[i]
                changed = True
            if not changed:
                break
    return sizes


def label_text(labels):
    return "".join(" ".join(map(str, row)) + "\n" for row in labels)


def filter_records(index, cfg):
    data = cfg["data"]
    review = load_yaml(ROOT / data["review"])
    if review.get("sources") and review["sources"] != {k: v["sha256"] for k, v in index["sources"].items()}:
        raise ValueError("原始压缩包已变化，禁止套用旧复核编号")
    issues = list(index["issues"])
    records = index["records"]
    groups = Union(records)
    for k, row in records.items():
        groups.join(k, row["group"])
    for group in review["groups"]:
        groups.join(*group)
    excluded = set(review["exclude"])
    for reason, keys in review.get("reasons", {}).items():
        excluded.update(keys)
    allowed = set(review.get("keep_units", []))
    background = set(review.get("background", []))
    additions = review.get("add_boxes", {})
    unknown = (excluded | allowed | background | set(review["remove_boxes"]) | set(additions)) - set(
        records
    )
    if unknown:
        raise ValueError(f"复核编号未命中 {unknown}")
    selected = []
    for k, row in records.items():
        if row.get("skip"):
            continue
        if k in excluded and k not in background:
            reason = next((s for s, keys in review.get("reasons", {}).items() if k in keys), "目检剔除")
            issues.append([k, reason, row["member"]])
            continue
        drop = set(review["remove_boxes"].get(k, []))
        if drop - set(range(len(row["labels"]))):
            raise ValueError(f"框序号无效 {k}")
        labels = [b for j, b in enumerate(row["labels"]) if j not in drop]
        if drop:
            issues.append([k, "移除非整果框", str(sorted(drop))])
        if k in additions:
            labels, dup = parse(
                label_text(labels + additions[k]), len(NAMES), dict(enumerate(range(len(NAMES))))
            )
            if dup:
                raise ValueError(f"复核新增框重复 {k}")
            issues.append([k, "补充漏标框", str(len(additions[k]))])
        if k in background:
            labels = []
            issues.append([k, "复核为无整果背景", row["member"]])
        elif not labels or (
            row["source"] == "fruits" and k not in allowed and any(b[0] in (1, 3) for b in labels)
        ):
            issues.append([k, "计数单位不一致或无整果", row["member"]])
            continue
        ov = max_overlap(labels)
        selected.append(
            dict(
                id=k,
                group=groups.root(k),
                source=row["source"],
                member=row["member"],
                augmented=row["augmented"],
                size=row["size"],
                labels=labels,
                max_iou=ov,
                overlap=ov >= data["overlap"],
            )
        )
    return selected, issues


def scenes(cfg, items):
    path = ROOT / cfg["data"]["scenes"]
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig") as f:
        entries = list(csv.DictReader(f))
        rows = {r["id"]: r for r in entries}
        if len(entries) != len(rows):
            raise ValueError("场景复核表出现重复图片编号")
    test = {r["id"]: r for r in items if r["split"] == "test"}
    if test.keys() != rows.keys():
        raise ValueError("复核表与测试集编号不匹配")
    for k, rec in rows.items():
        if int(rec["total"]) != len(test[k]["labels"]) or rec["stacked"] not in ("0", "1"):
            raise ValueError(f"复核记录与标注不一致 {k}")
        counts = Counter(b[0] for b in test[k]["labels"])
        if any(counts[i] != int(rec[name]) for i, name in enumerate(NAMES)):
            raise ValueError(f"分项计数与复核表不符 {k}")
    return rows


def build(cfg, refresh=False, audit_only=False):
    index = scan(cfg, refresh)
    rows, issues = filter_records(index, cfg)
    path = ROOT / cfg["data"]["scenes"]
    fixed_test = None
    if path.is_file():
        with path.open(encoding="utf-8-sig") as f:
            fixed_test = {r["id"] for r in csv.DictReader(f)}
    sizes = partition(rows, cfg["data"]["ratios"], cfg["seed"], fixed_test)
    for row in rows:
        row["sha256"] = sha256(CACHE / "images" / (row["id"] + ".jpg"))
    out = ROOT / cfg["dataset"]
    print("总量", len(rows), "划分", [v["total"] for v in sizes])
    per_class = []
    for i, name in enumerate(NAMES):
        rec = {"class": name}
        for s, cnt in zip(SPLITS, sizes):
            rec[s + "_images"] = cnt[i]
            rec[s + "_boxes"] = sum(b[0] == i for r in rows if r["split"] == s for b in r["labels"])
        print(rec)
        per_class.append(rec)
    if audit_only:
        write_json(CACHE / "preview.json", rows)
        return
    if any(not counter[i] for counter in sizes for i in range(len(NAMES))):
        raise ValueError("划分后存在缺失类，核对原始数据和复核表")
    if out.exists() and (out / "manifest.json").exists() and read_json(out / "manifest.json") != rows:
        raise FileExistsError(f"已有不同划分，请指定新 dataset 目录以保留 {out}")
    if out.exists() and not (out / "manifest.json").exists() and any(out.iterdir()):
        raise FileExistsError("目标目录非空且没有清单，请更换输出路径")
    review = scenes(cfg, rows)
    write_json(out / "manifest.json", rows)
    for split in SPLITS:
        for folder in ("images", "labels"):
            (out / split / folder).mkdir(parents=True, exist_ok=True)
    for r in rows:
        k = r["id"]
        base = out / r["split"]
        dst = base / "images" / f"{k}.jpg"
        if not dst.exists() or sha256(dst) != r["sha256"]:
            dst.write_bytes((CACHE / "images" / f"{k}.jpg").read_bytes())
        (base / "labels" / f"{k}.txt").write_text(label_text(r["labels"]), encoding="ascii")
    spec = {
        "path": out.as_posix(),
        **{s: s + "/images" for s in SPLITS},
        "names": list(NAMES),
        "nc": len(NAMES),
    }
    (out / "data.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf8")
    write_json(
        out / "audit.json",
        dict(
            seed=cfg["seed"],
            ratios=cfg["data"]["ratios"],
            sources=index["sources"],
            initial=index["stats"],
            counts={s: c["total"] for s, c in zip(SPLITS, sizes)},
            manifest=sha256(out / "manifest.json"),
            review=sha256(ROOT / cfg["data"]["review"]),
            review_count=len(review),
            scenes=sha256(path) if review else None,
            near_pairs=index["pairs"],
            reasons=dict(Counter(i[1] for i in issues)),
        ),
    )
    write_csv(out / "class_stats.csv", per_class)
    write_csv(out / "issues.csv", [dict(id=k, reason=r, detail=d) for k, r, d in issues])
    write_csv(
        out / "files.csv",
        [{k: v for k, v in r.items() if k != "labels"} | {"count": len(r["labels"])} for r in rows],
    )
    print("生成", out)


def verify(cfg):
    out = ROOT / cfg["dataset"]
    audit = read_json(out / "audit.json")
    if audit["manifest"] != sha256(out / "manifest.json"):
        raise ValueError("数据集清单已更改")
    if audit["seed"] != cfg["seed"] or audit["ratios"] != cfg["data"]["ratios"]:
        raise ValueError("划分比例或种子已变化，请为新实验生成独立数据集")
    if audit["review"] != sha256(ROOT / cfg["data"]["review"]) or (
        audit.get("scenes") and audit["scenes"] != sha256(ROOT / cfg["data"]["scenes"])
    ):
        raise ValueError("复核表与数据集版本不符")
    rows = read_json(out / "manifest.json")
    seen = {}
    for row in rows:
        if row["overlap"] != (row["max_iou"] >= cfg["data"]["overlap"]):
            raise ValueError("高重叠子集阈值与清单不一致")
        if seen.setdefault(row["group"], row["split"]) != row["split"]:
            raise ValueError("同一场景跨集合")
        if row["augmented"] and row["split"] != "train":
            raise ValueError("离线增强图只可用于训练")
        if row["sha256"] != sha256(out / row["split"] / "images" / (row["id"] + ".jpg")):
            raise ValueError(f"图像与清单不符 {row['id']}")
        label = out / row["split"] / "labels" / (row["id"] + ".txt")
        if label.read_text(encoding="ascii") != label_text(row["labels"]):
            raise ValueError(f"标签与清单不符 {label}")
    for s in SPLITS:
        ids = {r["id"] for r in rows if r["split"] == s}
        for folder in ("images", "labels"):
            ext = ".jpg" if folder == "images" else ".txt"
            if {k + ext for k in ids} != {p.name for p in (out / s / folder).iterdir()}:
                raise ValueError(f"{s}/{folder} 与清单不符")
    return audit
