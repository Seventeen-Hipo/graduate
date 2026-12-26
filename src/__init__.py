"""复杂背景多类水果检测与计数。"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = (
    "apple",
    "banana",
    "orange",
    "grape",
    "strawberry",
    "pineapple",
    "mango",
    "kiwi",
    "watermelon",
    "pear",
    "peach",
    "lemon",
)
CN = ("苹果", "香蕉", "橙子", "葡萄", "草莓", "菠萝", "芒果", "猕猴桃", "西瓜", "梨", "桃子", "柠檬")
SPLITS = ("train", "val", "test")
# 关闭在线检查，避免训练时自动安装和下载其他模型。
os.environ.update(
    YOLO_OFFLINE="true",
    YOLO_AUTOINSTALL="false",
    YOLO_VERBOSE="false",
    MPLBACKEND="Agg",
    MPLCONFIGDIR=str(ROOT / "runs/.mpl"),
    YOLO_CONFIG_DIR=str(ROOT / "runs/.ultra"),
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
)
