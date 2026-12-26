"""批量复核联系表。编号与源图清单对应，支持放大查看框序号。"""

import argparse
from collections import Counter
import cv2
import numpy as np
from src import ROOT
from src.data.scan import CACHE
from src.utils.io import config, imread, imwrite, read_json, write_json


def contact(keys, records, cols, width, height, boxes=False, numbering=False, image_dir=None):
    board = np.zeros((((len(keys) + cols - 1) // cols) * height, cols * width, 3), np.uint8)
    for i, k in enumerate(keys):
        img = imread((image_dir or CACHE / "images") / f"{k}.jpg")
        labels = records[k]["labels"]
        h, w = img.shape[:2]
        ratio = min(width / w, (height - 15) / h)
        img = cv2.resize(
            img, (max(1, round(w * ratio)), max(1, round(h * ratio))), interpolation=cv2.INTER_AREA
        )
        h, w = img.shape[:2]
        if boxes or numbering:
            for j, (c, x, y, bw, bh) in enumerate(labels):
                x1, y1 = int((x - bw / 2) * w), int((y - bh / 2) * h)
                x2, y2 = int((x + bw / 2) * w), int((y + bh / 2) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 140), 1)
                if numbering and len(labels) < 60:
                    cv2.putText(img, str(j), (x1, y1 + 11), 0, 0.42, (0, 0, 255), 1, cv2.LINE_AA)
        r = i // cols * height
        left = i % cols * width
        col = left + (width - w) // 2
        board[r + 15 : r + 15 + h, col : col + w] = img
        cv2.putText(
            board, f"{k} {len(labels)}", (left + 2, r + 12), 0, 0.39, (255, 245, 160), 1, cv2.LINE_AA
        )
    return board


def sheets(keys, records, folder, cols=12, rows=12, width=92, height=95, boxes=False, image_dir=None):
    write_json(folder / "keys.json", keys)
    for i in range(0, len(keys), cols * rows):
        imwrite(
            folder / f"{i // (cols * rows):02d}.jpg",
            contact(keys[i : i + cols * rows], records, cols, width, height, boxes, image_dir=image_dir),
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--negative", action="store_true")
    args = ap.parse_args()
    if args.test:
        cfg = config(args.config)
        data = ROOT / cfg["dataset"]
        items = read_json(data / "manifest.json")
        records = {r["id"]: r for r in items if r["split"] == "test"}
        keys = sorted(records, key=lambda k: (-records[k]["max_iou"], k))
        folder = ROOT / cfg["results"] / "review"
        if args.ids:
            imwrite(
                folder / "detail.jpg",
                contact(
                    args.ids,
                    records,
                    min(3, len(args.ids)),
                    600,
                    490,
                    numbering=True,
                    image_dir=data / "test/images",
                ),
            )
        else:
            for sub, boxes in (("images", False), ("labels", True)):
                sheets(keys, records, folder / sub, 6, 5, 270, 222, boxes, data / "test/images")
        print("测试集复核图", folder)
        return
    records = read_json(CACHE / "index.json")["records"]
    if args.ids:
        imwrite(
            CACHE / "detail.jpg",
            contact(args.ids, records, min(3, len(args.ids)), 540, 435, numbering=True),
        )
    elif args.negative:
        keys = sorted(k for k, r in records.items() if not r.get("skip") and not r["labels"])
        sheets(keys, records, CACHE / "negative")
    else:

        def order(k):
            cnt = Counter(b[0] for b in records[k]["labels"])
            return cnt.most_common(1)[0][0], sum(cnt.values()), k

        keys = sorted([k for k, r in records.items() if not r.get("skip") and r["labels"]], key=order)
        sheets(keys, records, CACHE / "sheets")


if __name__ == "__main__":
    main()
