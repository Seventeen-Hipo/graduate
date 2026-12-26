"""BGR 图片上的检测可视化。密集图简化文字，避免遮住水果。"""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src import CN, NAMES
from src.postprocess.boxes import as_boxes
from src.postprocess.counting import counts

COLORS = [
    (68, 69, 220),
    (12, 188, 248),
    (29, 115, 252),
    (216, 98, 161),
    (120, 56, 228),
    (179, 170, 8),
    (58, 166, 253),
    (72, 166, 58),
    (106, 128, 16),
    (212, 140, 12),
    (213, 148, 222),
    (38, 213, 177),
]


def annotate(image, boxes, labels=True):
    result = image.copy()
    h, w = result.shape[:2]
    a = as_boxes(boxes)
    occupied = []
    lw = 1 if len(a) > 40 else max(1, round(max(h, w) / 460))
    for x1, y1, x2, y2, conf, cls in a[::-1]:
        x1, y1, x2, y2 = map(round, (x1, y1, x2, y2))
        color = COLORS[int(cls)]
        cv2.rectangle(result, (x1, y1), (x2, y2), color, lw, cv2.LINE_AA)
        if labels and len(a) <= 10 and min(w, h) >= 100:
            name = NAMES[int(cls)]
            text = f"{name} {conf:.2f}" if conf < 1 else name
            scale = max(0.35, min(0.8, max(h, w) / 1300))
            (tw, th), _ = cv2.getTextSize(text, 0, scale, 1)
            # 标签优先放在框外。没有空位时只画框，类别可通过下方图例识别。
            x = min(max(0, w - tw - 5), x1)
            for y in (y1, y2 + th + 6, y1 + th + 6, y2):
                top, right = y - th - 5, x + tw + 4
                if top < 0 or y >= h or right >= w:
                    continue
                if any(x < r and right > lft and y > t and top < b for lft, t, r, b in occupied):
                    continue
                occupied.append((x, top, right, y + 2))
                cv2.rectangle(result, (x, top), (right, y + 1), color, -1)
                cv2.putText(result, text, (x + 2, y - 2), 0, scale, (20, 20, 20), 1, cv2.LINE_AA)
                break
    return result


@lru_cache(maxsize=24)
def _font(size):
    """复用本机字体。无中文字体的环境用英文图例，无需联网。"""
    from matplotlib import font_manager

    fonts = {f.name: f.fname for f in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC", "DejaVu Sans"):
        if name in fonts:
            try:
                return ImageFont.truetype(fonts[name], size), name != "DejaVu Sans"
            except OSError:
                continue
    return ImageFont.load_default(), False


def result_image(image, boxes, *, counting, before=None):
    """在下方加总数和同色图例。左上角坐标不变，稠密图避免文字遮挡。"""
    marked = annotate(image, boxes, labels=not counting)
    h, w = marked.shape[:2]
    width = max(w, 320)
    size = max(15, min(48, round(width / 36)))
    title_font, cn = _font(round(size * 1.28))
    font, _ = _font(size)
    pad = size
    total = len(boxes)
    if counting:
        title = f"计数结果   {total} 个" if cn else f"Count   {total}"
    else:
        title = f"检出目标   {total} 个" if cn else f"Detected   {total}"
    note = (f"校正前 {before} 个" if cn else f"Before  {before}") if before is not None else ""
    x, y = pad, round(size * 3)
    items = []
    for i, n in enumerate(counts(boxes)):
        if not n:
            continue
        text = f"{(CN if cn else NAMES)[i]}  {n}"
        item_width = round(font.getlength(text)) + size * 2
        if x + item_width > width and x > pad:
            x, y = pad, y + size * 2
        items.append((x, y, COLORS[i][::-1], text))
        x += item_width + size
    footer = Image.new("RGB", (width, y + size if items else round(size * 2.6)), "#172C41")
    painter = ImageDraw.Draw(footer)
    painter.text((pad, round(size * 1.3)), title, font=title_font, fill="white", anchor="lm")
    painter.text((width - pad, round(size * 1.3)), note, font=font, fill="#BFDDD9", anchor="rm")
    for x, y, color, text in items:
        painter.rounded_rectangle(
            (x, y - size * 0.35, x + size * 0.7, y + size * 0.35), radius=2, fill=color
        )
        painter.text((x + size, y), text, font=font, fill="#F2F7FA", anchor="lm")
    if w < width:
        marked = cv2.copyMakeBorder(marked, 0, 0, 0, width - w, cv2.BORDER_CONSTANT, value=(65, 44, 23))
    return np.vstack([marked, np.asarray(footer)[:, :, ::-1]])
