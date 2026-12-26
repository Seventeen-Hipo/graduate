"""在 Mosaic、MixUp、HSV 之后对训练图做受限局部遮挡。"""

import random


def occlude(batch, probability, max_fraction):
    # 在送入 GPU 前处理 uint8 BCHW。框采用归一化中心点和宽高。
    images = batch["img"]
    height, width = images.shape[-2:]
    for index, img in enumerate(images):
        if random.random() >= probability:
            continue
        targets = batch["bboxes"][batch["batch_idx"].view(-1) == index].tolist()
        if not targets:
            continue
        boxes = [(x * width, y * height, w * width, h * height) for x, y, w, h in targets]
        for _ in range(6):
            x, y, w, h = random.choice(boxes)
            px, py = x + w * random.uniform(-0.35, 0.35), y + h * random.uniform(-0.35, 0.35)
            dx, dy = w * random.uniform(0.13, 0.31), h * random.uniform(0.13, 0.31)
            x1, y1 = max(0, int(px - dx)), max(0, int(py - dy))
            x2, y2 = min(width, int(px + dx)), min(height, int(py + dy))
            if x2 <= x1 or y2 <= y1:
                continue
            # 同时约束邻近水果，避免把小物体完全抹掉。
            for cx, cy, bw, bh in boxes:
                iw = max(0, min(x2, cx + bw / 2) - max(x1, cx - bw / 2))
                ih = max(0, min(y2, cy + bh / 2) - max(y1, cy - bh / 2))
                if iw * ih > max_fraction * bw * bh:
                    break
            else:
                img[:, y1:y2, x1:x2] = random.randint(40, 210)
                break
    return batch
