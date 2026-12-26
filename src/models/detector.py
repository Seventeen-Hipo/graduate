"""先加载原始 SPPF 权重，再将 CBAM 串接在同一个网络节点内。"""

from pathlib import Path

import torch
from torch import nn

from src import NAMES
from src.utils.io import sha256

OFFICIAL_SHA = "268e5bb54c640c96c3510224833bc2eeacab4135c6deb41502156e39986b562d"


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.shared = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def gate(self, logits):
        return torch.sigmoid(logits)

    def forward(self, x):
        # 通道注意力。平均池化和最大池化共用两层映射。
        avg, peak = x.mean((2, 3), keepdim=True), x.amax((2, 3), keepdim=True)
        x = x * self.gate(self.shared(avg) + self.shared(peak))
        # 空间注意力。通道维降为两张图，再生成每个空间位置的权重。
        desc = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)
        return x * self.gate(self.spatial(desc))


class ResidualCBAM(CBAM):
    """以恒等映射开始微调。每级保留 x，并加上 x * tanh(logit / 2)。"""

    def __init__(self, channels, reduction=16):
        super().__init__(channels, reduction)
        nn.init.zeros_(self.shared[-1].weight)
        nn.init.zeros_(self.spatial.weight)

    def gate(self, logits):
        return 2 * torch.sigmoid(logits)


def attach_cbam(model, residual=False):
    i = len(model.yaml["backbone"]) - 1
    sppf = model.model[i]
    if type(sppf).__name__ != "SPPF":
        raise ValueError("预期 YOLOv8s 骨干网络末层为 SPPF")
    attention = ResidualCBAM if residual else CBAM
    block = nn.Sequential(sppf, attention(sppf.cv2.conv.out_channels))
    block.i, block.f, block.type = sppf.i, sppf.f, "SPPF+" + attention.__name__
    block.np = sum(p.numel() for p in block.parameters())
    model.model[i] = block


def build(variant, pretrained=None):
    from ultralytics.nn.tasks import DetectionModel

    if variant not in ("baseline", "cbam", "rcbam"):
        raise ValueError(variant)
    model = DetectionModel("yolov8s.yaml", nc=len(NAMES), verbose=False)
    if pretrained is not None:
        # 旧格式仅限本项目已核对的官方资产，不对未知模型放开反序列化。
        if not Path(pretrained).is_file() or sha256(pretrained) != OFFICIAL_SHA:
            raise ValueError("缺少或不匹配的官方 v8.1.0 yolov8s.pt")
        ckpt = torch.load(pretrained, map_location="cpu", weights_only=False)
        model.load(ckpt["model"].float())
    if variant in ("cbam", "rcbam"):
        attach_cbam(model, residual=variant == "rcbam")
    model.names = dict(enumerate(NAMES))
    return model


def load(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(ckpt["names"]) != NAMES:
        raise ValueError("权重类别顺序不符")
    model = build(ckpt["variant"])
    model.load_state_dict(ckpt["ema"], strict=True)
    return model.to(device).eval(), {
        k: ckpt[k] for k in ("variant", "epoch", "manifest", "fitness", "params")
    }
