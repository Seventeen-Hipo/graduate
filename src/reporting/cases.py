"""固定场景与由匹配记录筛出的典型错误，绘制真实的原图、真值、基线、改进四联图。"""

from contextlib import ExitStack

from matplotlib.patches import Patch, Rectangle
from matplotlib import patheffects
import numpy as np

from src import CN, ROOT
from src.metrics.sensitivity import review_flags
from src.postprocess.boxes import ground_truth
from src.postprocess.counting import counts
from src.reporting.style import BLUE, INK, MUTED, TEAL, md_table, plt, save
from src.utils.drawing import COLORS
from src.utils.io import imread, load_yaml, write_csv


def choose_errors(tables, used=()):
    """优先选目标数较少、错误类型单一的样本，再按差错数量选取。"""
    base = {r["id"]: r for r in tables["A"]}
    skip = set(used)
    result = []
    types = {
        "miss": "漏检",
        "spurious": "误检",
        "duplicate": "同类重复框",
        "confused": "类别混淆",
        "worse": "总数误差增大",
        "better": "总数误差减小",
        "rescue": "计数校正有益",
        "rescue_worse": "计数校正有损",
    }
    for field, title in types.items():
        options = []
        for row in tables["D"]:
            key = row["id"]
            initial, current = abs(int(base[key]["raw_error"])), abs(int(row["raw_error"]))
            fixed = abs(int(row["corrected_error"]))
            if field in ("worse", "better"):
                delta = current - initial if field == "worse" else initial - current
                note = f"A、D 绝对误差分别为 {initial} 和 {current}"
            elif field in ("rescue", "rescue_worse"):
                delta = current - fixed if field == "rescue" else fixed - current
                note = f"D 组校正后计数为 {row['corrected']}，绝对误差由 {current} 变为 {fixed}"
            else:
                delta = int(row[field])
                note = f"D 组匹配记录中有 {delta} 个{title}"
            if delta <= 0:
                continue
            other = sum(
                int(row[t]) > 0 for t in ("miss", "spurious", "duplicate", "confused") if t != field
            )
            size = max(int(row["raw"]), int(row["target"]), int(row["corrected"]))
            rank = (key in skip, size > 24, other, -delta, size, key)
            options.append((rank, key, note))
        if options:
            _, key, note = min(options)
            skip.add(key)
            result.append((field, title, key, note))
    return result


def draw_comparison(path, frame, truth, base, full, title, key, fixed=None):
    # 只在图下方标类名，不让文字挡住密集果实。框的颜色在所有图片中保持一致。
    colors = [tuple(x / 255 for x in c[::-1]) for c in COLORS]
    h, w = frame.shape[:2]
    arrays = [None, truth, base, full]
    labels = ["原图", "参考标注", "A  基线", "D  完整改进"]
    headings = [MUTED, INK, BLUE, TEAL]
    if fixed is not None:
        arrays.append(fixed)
        labels.append("D  校正计数")
        headings.append(TEAL)
    classes = sorted({int(i) for arr in arrays[1:] for i in arr[:, 5]})
    ratio = max(0.47, min(h / w, 1.5))
    max_count = max(map(len, arrays[1:]))
    width = 2.65
    fig, axes = plt.subplots(1, len(arrays), figsize=(width * len(arrays), width * ratio + 1.23))
    fig.subplots_adjust(
        wspace=0.035,
        top=1 - 0.72 / fig.get_figheight(),
        bottom=0.45 / fig.get_figheight(),
        left=0.01,
        right=0.99,
    )
    fig.text(
        0.01,
        1 - 0.15 / fig.get_figheight(),
        f"{title}   ·   {key}",
        ha="left",
        va="center",
        fontsize=12,
        weight="bold",
        color=INK,
    )
    for ax, arr, name, color in zip(axes, arrays, labels, headings):
        ax.imshow(frame[:, :, ::-1])
        ax.set(xlim=(-0.5, w - 0.5), ylim=(h - 0.5, -0.5))
        ax.axis("off")
        if arr is None:
            label = name
        else:
            label = f"{name}   {len(arr)}"
            lw = 0.32 if max_count >= 80 else 0.68 if max_count >= 15 else 1.05
            for x1, y1, x2, y2, _, c in arr[::-1]:
                rect = Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    color=None,
                    fill=False,
                    linewidth=lw,
                    edgecolor=colors[int(c)],
                )
                if max_count < 80:
                    rect.set_path_effects(
                        [patheffects.withStroke(linewidth=lw + 0.55, foreground="#202F3E")]
                    )
                ax.add_patch(rect)
        ax.set_title(label, fontsize=10, color=color, pad=5, loc="left")
    if classes:
        handles = [Patch(facecolor=colors[c], label=CN[c]) for c in classes]
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.005),
            ncol=len(classes),
            fontsize=9,
            borderaxespad=0.1,
            handlelength=1.15,
            columnspacing=1.35,
        )
    save(fig, path)


def breakdown(boxes):
    nums = counts(boxes)
    labels = [f"{c}{n}" for c, n in zip(CN, nums) if n]
    return "、".join(labels) if labels else "无"


def examples(cfg, rows, tables, post):
    from src.postprocess.counting import correct

    dest = ROOT / cfg["results"]
    manifest = {r["id"]: r for r in rows if r["split"] == "test"}
    choices = load_yaml(ROOT / "configs/examples.yaml")
    failures = choose_errors(tables, [s[2] for s in choices])
    disputes = {r["id"]: r["issue"] for r in review_flags()}
    # 辅助解释易混的非目标类。该图在查看预测后选定，不混入预先指定的八个样例。
    if "F2867" in manifest and "F2867" not in {r[2] for r in choices + failures}:
        failures.append(
            ("other", "非目标类干扰", "F2867", "测试后选取的补充案例，石榴不属于本实验的 12 类")
        )
    table, notes = [], []
    with ExitStack() as stack:
        predictions = {
            k: stack.enter_context(np.load(dest / "raw" / (k + ".npz"), allow_pickle=False))
            for k in ("A", "D")
        }
        for i, (name, title, key, note) in enumerate(choices + failures):
            if key not in manifest:
                raise ValueError(f"样例 {key} 不在测试集，请核对 configs/examples.yaml")
            if key in disputes:
                title += "（标注待核）"
                note += f"。{disputes[key]}。按冻结标注统计的误检中可能包含正确检测"
            row = manifest[key]
            frame = imread(ROOT / cfg["dataset"] / "test" / "images" / (key + ".jpg"))
            gt = ground_truth(row)
            base = correct(predictions["A"][key], post)[0]
            full, _, corrected = correct(predictions["D"][key], post)
            url = f"cases/{name}_{key}.png"
            show_fixed = corrected if name.startswith("rescue") else None
            draw_comparison(dest / url, frame, gt, base, full, title, key, show_fixed)
            table.append(
                dict(
                    example=name,
                    title=title,
                    id=key,
                    source=row["source"],
                    member=row["member"],
                    target=len(gt),
                    A=len(base),
                    D=len(full),
                    corrected=len(corrected),
                    note=note,
                    file=url,
                )
            )
            if i == len(choices):
                notes.append(
                    "## 由实测误差选取的案例\n\n"
                    "以下按 D 组匹配结果和总数绝对误差变化选图。优先选未展示、目标数不超过 24、"
                    "错误类型较单一的图片，再比较差错数量。只展示存在对应情形的案例。"
                    "这些示例用于解释误差，错误频率以完整测试集统计为准。"
                )
            text = (
                f"### {title}（{key}）\n\n{note}。标注为{breakdown(gt)}，"
                f"A 组为{breakdown(base)}，D 组为{breakdown(full)}。"
            )
            if show_fixed is not None:
                text += f"经校正后为{breakdown(corrected)}。"
            notes.append(text + f"\n\n![{title} {key}]({url})")
    write_csv(dest / "examples.csv", table)
    header = "# 典型场景与误差案例\n\n" + (
        "A 为 YOLOv8s 加硬 NMS，D 为加入 CBAM 并使用 Soft-NMS 的模型。"
        "各列上方数字为整图总数。两组主结果均仅使用固定置信度阈值。计数校正案例在最右侧另列校正结果。"
        "图像编号、源文件名及数量见 [样例清单](examples.csv)。\n\n"
    )
    summary = md_table(
        ["场景或误差", "编号", "标注", "A", "D", "D 校正后"],
        [
            [f"[{r['title']}]({r['file']})", r["id"], r["target"], r["A"], r["D"], r["corrected"]]
            for r in table
        ],
    )
    clause = "\n\n## 预先选定的场景\n\n按图像内容、光照和目标密度选取，编号见 [固定示例清单](../configs/examples.yaml)。"
    (dest / "cases.md").write_text(
        header + summary + clause + "\n\n" + "\n\n".join(notes) + "\n", encoding="utf8"
    )
    return table
