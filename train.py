"""本地 YOLOv8s 基线和 CBAM 训练。"""

import argparse

from src.engine.training import train
from src.utils.io import config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", help="局部覆盖默认 YAML")
    p.add_argument("--variant", choices=["both", "baseline", "cbam", "rcbam"], default="both")
    p.add_argument("--device", help="0 或 cpu")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--tune", action="store_true", help="先比较两个学习率")
    mode.add_argument("--smoke", action="store_true", help="单轮小样本训练，独立输出目录")
    p.add_argument("--resume", action="store_true", help="从同配置最近一次完整轮次继续")
    args = p.parse_args()
    cfg = config(args.config)
    if args.device:
        cfg["device"] = args.device
    train(cfg, args.variant, args.tune, args.resume, args.smoke)


if __name__ == "__main__":
    main()
