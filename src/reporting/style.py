"""全套图表使用统一配色、中文字体和 300 DPI 导出。"""

from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
import matplotlib.pyplot as plt


INK = "#172C41"
MUTED = "#466175"
TEAL = "#007E78"
GOLD = "#C86D27"
BLUE = "#4473B1"
PLUM = "#905D98"
LINES = {"A": BLUE, "B": GOLD, "C": PLUM, "D": TEAL}
LABELS = {"A": "A  基线", "B": "B  CBAM", "C": "C  Soft-NMS", "D": "D  完整改进"}
SPLIT_COLORS = (TEAL, BLUE, GOLD)


def setup():
    fonts = [f.name for f in font_manager.fontManager.ttflist]
    for font in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei", "PingFang SC"):
        if font in fonts:
            break
    else:
        raise RuntimeError("未检测到可用中文字体。Windows 可使用 Microsoft YaHei。")
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [font, "DejaVu Sans"],
            "axes.unicode_minus": False,
            "text.color": INK,
            "font.size": 10,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": "#BFCAD3",
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlepad": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.axisbelow": True,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "grid.color": "#DEE7EC",
            "grid.linewidth": 0.65,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.13, dpi=300)
    plt.close(fig)


def md_table(headers, rows):
    def line(row):
        return "| " + " | ".join(str(c).replace("|", r"\|") for c in row) + " |"

    return "\n".join(
        [line(headers), line(["---"] + ["---:"] * (len(headers) - 1)), *(line(r) for r in rows)]
    )


def number(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def percent(value):
    return "—" if value is None else f"{100 * value:.2f}%"
