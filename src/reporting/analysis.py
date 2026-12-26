"""从同一份逐图结果计算论文中的对比表、消融差值和误差分析。"""

from collections import Counter

from src import CN, NAMES
from src.reporting.style import md_table, number, percent
from src.utils.io import write_csv

MODELS = {
    "A": "YOLOv8s",
    "B": "YOLOv8s + CBAM",
    "C": "YOLOv8s + Soft-NMS",
    "D": "YOLOv8s + CBAM + Soft-NMS",
}
SUBSETS = {
    "all": "全部",
    "positive": "含目标",
    "negative": "零标注",
    "stacked": "堆叠遮挡",
    "overlap": "高重叠",
    "ordinary": "非堆叠正样本",
    "dense": "至少 50 个目标",
    "sparse": "1～49 个目标",
    "fruits": "Roboflow",
    "lvis": "LVIS",
}
STAGE = {"raw": "仅阈值", "dedup": "去重后", "corrected": "补回后"}


def detection(metrics):
    table = []
    groups = metrics["groups"]
    for k, sub in groups.items():
        d = sub["all"]["detection"]
        table.append(
            [
                k + " " + MODELS[k],
                *[percent(d[n]) for n in ("precision", "recall", "f1", "map50", "map")],
                number(metrics["speed"][k]["fps"], 2),
            ]
        )
    return md_table(["组别及模型", "P", "R", "F1", "mAP@0.5", "mAP@0.5:0.95", "FPS"], table)


def counting(groups):
    rows = []
    for k, subsets in groups.items():
        raw = subsets["all"]["raw"]
        rows.append(
            [
                k,
                number(raw["mae"]),
                number(raw["rmse"]),
                number(raw["class_mae"]),
                percent(raw["exact"]),
                percent(raw["total_exact"]),
                number(subsets["stacked"]["raw"]["mae"]),
                number(subsets["overlap"]["raw"]["mae"]),
            ]
        )
    return md_table(
        ["组别", "总数 MAE", "RMSE", "分类 MAE", "完全正确率", "总数正确率", "堆叠 MAE", "高重叠 MAE"], rows
    )


def per_subset(groups):
    rows = []
    for key, name in SUBSETS.items():
        subset = groups["A"][key]
        if not subset["n"]:
            continue
        det = subset["detection"]
        row = [name, subset["n"], det["targets"], det["nc_present"]]
        for k in ("A", "D"):
            g = groups[k][key]
            row.extend(
                [percent(g["detection"]["map50"]), number(g["raw"]["mae"]), percent(g["raw"]["exact"])]
            )
        rows.append(row)
    return md_table(
        ["子集", "图", "框", "类", "A mAP50", "A MAE", "A 完全正确", "D mAP50", "D MAE", "D 完全正确"], rows
    )


def overlap_table(groups):
    """在预设的两个子集上分别报告四组的召回和计数，便于分辨抑制策略的影响。"""
    rows = []
    for subset in ("stacked", "overlap"):
        for group, data in groups.items():
            item = data[subset]
            det, raw = item["detection"], item["raw"]
            rows.append(
                [
                    SUBSETS[subset],
                    group,
                    item["n"],
                    percent(det["precision"]),
                    percent(det["recall"]),
                    percent(det["map50"]),
                    number(raw["mae"]),
                    number(raw["rmse"]),
                    percent(raw["exact"]),
                ]
            )
    return md_table(["子集", "组别", "图", "P", "R", "mAP50", "MAE", "RMSE", "完全正确率"], rows)


def scenes_table(tables, path):
    """按复核表中的主要场景标签分层。每张图只进入一个主要场景。"""
    rows, output = [], []
    for scene in sorted({r["scene"] for r in tables["A"]}):
        groups = {}
        for key, items in tables.items():
            selected = [r for r in items if r["scene"] == scene]
            n = len(selected)
            target = sum(int(r["target"]) for r in selected)
            tp = sum(int(r["tp"]) for r in selected)
            predicted = sum(int(r["raw"]) for r in selected)
            stat = dict(
                scene=scene,
                group=key,
                images=n,
                targets=target,
                predictions=predicted,
                recall=tp / target if target else None,
                mae=sum(abs(int(r["raw_error"])) for r in selected) / n,
                exact=sum(int(r["raw_exact"]) for r in selected) / n,
                corrected_mae=sum(abs(int(r["corrected_error"])) for r in selected) / n,
            )
            groups[key] = stat
            output.append(stat)
        rows.append(
            [
                scene,
                groups["A"]["images"],
                groups["A"]["targets"],
                *[number(groups[k]["mae"]) for k in MODELS],
                percent(groups["A"]["exact"]),
                percent(groups["D"]["exact"]),
            ]
        )
    write_csv(path, output)
    return md_table(
        ["主要场景", "图", "框", "A MAE", "B MAE", "C MAE", "D MAE", "A 完全正确", "D 完全正确"], rows
    )


def export_tables(metrics, dest):
    """将图表所用的未舍入数值单独导出，便于核对和论文排版。"""
    classes, pr, f1 = [], [], []
    axes = (*NAMES, "background")
    for group, datasets in metrics["groups"].items():
        all_data = datasets["all"]
        det = all_data["detection"]
        for title, name in zip(CN, NAMES):
            entry = det["classes"][name]
            classes.append(
                dict(
                    group=group,
                    name=name,
                    label=title,
                    **{k: v for k, v in entry.items() if k != "pr"},
                    **{stage + "_mae": all_data[stage]["per_class"][name] for stage in STAGE},
                )
            )
        cm = [
            dict(truth=name, **dict(zip(axes, row, strict=True)))
            for name, row in zip(axes, det["confusion"], strict=True)
        ]
        write_csv(dest / f"confusion_{group}.csv", cm)
        pr.extend(
            dict(group=group, recall=r, precision=p)
            for r, p in zip(det["recall_grid"], det["pr"], strict=True)
        )
        f1.extend(
            dict(group=group, confidence=c, f1=f)
            for c, f in zip(det["conf_grid"], det["f1_curve"], strict=True)
        )
    write_csv(dest / "per_class.csv", classes)
    write_csv(dest / "pr.csv", pr)
    write_csv(dest / "f1.csv", f1)
    write_csv(dest / "paired.csv", [dict(comparison=k, **v) for k, v in metrics["paired"].items() if v])


def ablation(groups):
    rows = []
    for label, start, end in (
        ("加入 CBAM", "A", "B"),
        ("加入 CBAM", "C", "D"),
        ("改用 Soft-NMS", "A", "C"),
        ("改用 Soft-NMS", "B", "D"),
        ("联合变化", "A", "D"),
    ):
        g, h = groups[start], groups[end]
        pp = [
            100 * (h["all"]["detection"][n] - g["all"]["detection"][n])
            for n in ("map50", "map", "precision", "recall")
        ]
        errors = [h[t]["raw"]["mae"] - g[t]["raw"]["mae"] for t in ("all", "stacked")]
        rows.append(
            [f"{start} → {end} {label}", *[f"{v:+.2f}" for v in pp], *[f"{v:+.3f}" for v in errors]]
        )
    return md_table(["对比", "ΔmAP50", "ΔmAP50:95", "ΔP", "ΔR", "ΔMAE", "Δ堆叠 MAE"], rows)


def by_class(groups):
    rows = []
    for name, title in zip(NAMES, CN):
        base = groups["A"]["all"]["detection"]["classes"][name]
        full = groups["D"]["all"]["detection"]["classes"][name]
        err = [groups[k]["all"]["raw"]["per_class"][name] for k in ("A", "D")]
        rows.append(
            [
                title,
                base["targets"],
                percent(base["ap50"]),
                percent(full["ap50"]),
                f"{100 * (full['ap50'] - base['ap50']):+.2f}",
                percent(full["precision"]),
                percent(full["recall"]),
                number(err[0]),
                number(err[1]),
            ]
        )
    return md_table(
        ["类别", "框", "A AP50", "D AP50", "ΔAP50（百分点）", "D P", "D R", "A MAE", "D MAE"], rows
    )


def correction(groups):
    data = []
    for k, g in groups.items():
        for stage, title in STAGE.items():
            x, y = g["all"][stage], g["stacked"][stage]
            data.append(
                [
                    k + " " + title,
                    number(x["mae"]),
                    number(x["rmse"]),
                    number(x["class_mae"]),
                    percent(x["exact"]),
                    x["under"],
                    x["over"],
                    number(y["mae"]),
                    number(y["bias"]),
                ]
            )
    return md_table(
        [
            "组别及阶段",
            "总数 MAE",
            "RMSE",
            "分类 MAE",
            "完全正确",
            "少计图",
            "多计图",
            "堆叠 MAE",
            "堆叠偏差",
        ],
        data,
    )


def intervals(paired):
    rows = []
    for comparison, stats in paired.items():
        if stats:
            name = comparison.replace("_corrected", " 校正").replace("-", " − ")
            rows.append(
                [
                    name,
                    stats["images"],
                    stats["groups"],
                    number(stats["mean"]),
                    f"[{stats['low']:.3f}, {stats['high']:.3f}]",
                ]
            )
    return md_table(["堆叠 MAE 之差", "图像", "分组", "点估计", "配对 Bootstrap 95% CI"], rows)


def timing(speed):
    table = []
    for k in MODELS:
        m = speed[k]
        fps = " / ".join(number(r["fps"], 2) for r in m["rounds"])
        table.append(
            [
                k,
                *[number(m[t]) for t in ("preprocess_ms", "forward_ms", "post_ms", "total_ms")],
                number(m["forward_fps"], 2),
                number(m["fps"], 2),
                fps,
            ]
        )
    return md_table(
        ["组别", "预处理", "前向", "后处理", "总耗时", "前向 FPS", "检测 FPS", "分轮 FPS"], table
    )


def errors(tables):
    data = []
    for k, values in tables.items():
        row = [k]
        for key in ("tp", "miss", "spurious", "duplicate", "confused"):
            row.append(sum(int(r[key]) for r in values))
        data.append(row)
    return md_table(["组别", "正确框", "未匹配真值", "其他误检", "同类重复", "类别混淆"], data)


def changes(before, after):
    """符号由后者误差减前者误差确定，按图像计数。"""
    delta = Counter((b > a) - (b < a) for a, b in zip(before, after, strict=True))
    return f"{delta[-1]} 张误差减小，{delta[0]} 张不变，{delta[1]} 张增大"


def summary_text(metrics, tables):
    groups = metrics["groups"]
    a, d = groups["A"]["all"], groups["D"]["all"]
    det = [a["detection"], d["detection"]]
    amap, dmap = [v["map50"] for v in det]
    delta = 100 * (dmap - amap)
    outcome = (
        "未达到预设的 2～5 个百分点增幅"
        if delta < 2
        else "超过预设的 2～5 个百分点增幅"
        if delta > 5
        else "达到预设的 2～5 个百分点增幅"
    )
    ci = metrics["paired"]["A-D"]
    interpret = (
        "区间包含零，无法据此断言堆叠计数误差稳定下降"
        if ci["low"] <= 0 <= ci["high"]
        else "区间完全高于零，支持本批堆叠样本上计数误差下降"
        if ci["low"] > 0
        else "区间完全低于零，提示本批堆叠样本上计数误差上升"
    )
    base, improved = groups["A"]["stacked"]["raw"], groups["D"]["stacked"]["raw"]
    return (
        f"在 {a['n']} 张独立测试图上，基线和完整方案的 mAP@0.5 分别为 {percent(amap)} 和 {percent(dmap)}，"
        f"变化为 **{delta:+.2f} 个百分点**，{outcome}。未经额外计数校正时，"
        f"总数 MAE 由 {a['raw']['mae']:.3f} 变为 {d['raw']['mae']:.3f} 个/图。\n\n"
        f"在 {ci['images']} 张堆叠遮挡图上，基线与完整方案的总数 MAE 分别为 {base['mae']:.3f} 和 "
        f"{improved['mae']:.3f} 个/图。按基线减完整方案计算，配对差为 {ci['mean']:+.3f} 个/图，"
        f"95% 置信区间为 [{ci['low']:.3f}, {ci['high']:.3f}]。{interpret}。"
        f"进一步加入计数校正后，完整方案的堆叠 MAE 为 {groups['D']['stacked']['corrected']['mae']:.3f} 个/图。"
    )


def effects(groups):
    ap = {k: s["all"]["detection"]["map50"] * 100 for k, s in groups.items()}
    att, soft = ap["B"] - ap["A"], ap["C"] - ap["A"]
    both = ap["D"] - ap["A"]
    cls = [
        (
            100
            * (
                groups["D"]["all"]["detection"]["classes"][en]["ap50"]
                - groups["A"]["all"]["detection"]["classes"][en]["ap50"]
            ),
            cn,
        )
        for cn, en in zip(CN, NAMES)
    ]
    lo, hi = min(cls), max(cls)
    return (
        f"使用硬 NMS 时，加入 CBAM 使 mAP@0.5 变化 {att:+.2f} 个百分点。"
        f"使用原始骨干时，改用 Soft-NMS 使其变化 {soft:+.2f} 个百分点。"
        f"两者联合变化量与上述两项之和相差 {both - att - soft:+.2f} 个百分点。"
        "该差值描述单次训练下的交互，尚不足以推断普遍的协同效应。"
        f"以 D 的 AP50 减去 A 的 AP50，差值最高的是{hi[1]}（{hi[0]:+.2f} 个百分点），"
        f"最低的是{lo[1]}（{lo[0]:+.2f} 个百分点）。"
    )


def error_text(groups, tables):
    d = groups["D"]
    a_err, d_err, c_err = (
        [abs(int(r[s + "_error"])) for r in tables[k]]
        for k, s in (("A", "raw"), ("D", "raw"), ("D", "corrected"))
    )
    total = sum(d_err)
    dense = sum(x for x, r in zip(d_err, tables["D"]) if int(r["target"]) >= 50)
    bg = d["negative"]
    same = sum(int(r["raw_error"]) == 0 and r["raw_exact"] != "1" for r in tables["D"])
    return (
        f"按单图总数绝对误差比较，D 相对 A 有 {changes(a_err, d_err)}。"
        f"D 组中有 {same} 张图总数正确但分类计数错误，说明只看总数会掩盖类别间的误差抵消。"
        f"在 {bg['n']} 张零标注图片中，有 {bg['raw']['over']} 张产生检测结果。"
        f"含至少 50 个实例的 {d['dense']['n']} 张测试图贡献了 D 组总绝对误差的 "
        f"{percent(dense / max(1, total))}（{dense}/{total}）。低密度与高密度子集应分开解释。\n\n"
        f"校正对 D 组的影响为 {changes(d_err, c_err)}。低分补回允许新增相邻目标，也可能引入背景候选或"
        "同一水果的偏移框。去重后再补回的净效应取决于两类误差的相对数量。"
    )
