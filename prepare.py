"""清洗并划分本地两份水果检测 ZIP。"""

import argparse
from src.data.prepare import build
from src.utils.io import config

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--refresh", action="store_true", help="重建原图索引")
    ap.add_argument("--audit-only", action="store_true", help="仅在缓存内预览划分")
    args = ap.parse_args()
    build(config(args.config), args.refresh, args.audit_only)
