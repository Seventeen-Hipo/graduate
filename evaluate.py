"""从验证集冻结 σ，运行 A/B/C/D 四组实验，或离线复算已保存的预测。"""

import argparse

from src.engine.evaluation import evaluate
from src.utils.io import config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config")
    p.add_argument("--device")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--recompute", action="store_true", help="校验文件后从测试预测复算指标")
    group.add_argument("--validation-only", action="store_true", help="只比较并冻结 Soft-NMS 参数")
    args = p.parse_args()
    cfg = config(args.config)
    if args.device:
        cfg["device"] = args.device
    if cfg["finetune"]["initial"]:
        from src.engine.refine_evaluation import evaluate_refined

        evaluate_refined(cfg, args.recompute, args.validation_only)
    else:
        evaluate(cfg, args.recompute, args.validation_only)


if __name__ == "__main__":
    main()
