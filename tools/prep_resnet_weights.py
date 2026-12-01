#!/usr/bin/env python3
"""为 CSC-PA / RA-BUSSeg 生成可与自定义 ResNet(3x3 stem, inplanes=128) 对齐的 ImageNet 权重。

背景:
- 两个仓库的 `resnet50(pretrained=True)` 读取 `./path/to/resnet50.pth`（占位路径），
  且其主干是 HRNet/PSPNet 风格的 “3 个 3x3 卷积 + inplanes=128”，
  与 torchvision 官方 resnet50（7x7 stem, inplanes=64）键名/形状不完全一致。
- 本脚本用 torchvision 官方权重做“除 stem 与 layer1 首块外的全量迁移”，
  覆盖率约 99%，剩余少量层使用仓库自身的 kaiming 初始化。

用法:
    python tools/prep_resnet_weights.py
输出:
    weights/resnet50_u2pl_style.pth
"""

import torch
import torchvision
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "weights" / "resnet50_u2pl_style.pth"

def main():
    net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    sd = net.state_dict()

    # torchvision 的 stem: conv1(7x7) / bn1 / layer1[0] 与目标结构不同, 其余逐键同名同形状
    skip_prefix = ("conv1.", "bn1.")
    skip_keys = {"layer1.0.conv1.weight", "layer1.0.downsample.0.weight"}

    out, skipped = {}, []
    for k, v in sd.items():
        if k.startswith(skip_prefix) or k in skip_keys or k.startswith("fc."):
            skipped.append(k)
            continue
        out[k] = v

    OUT.parent.mkdir(exist_ok=True)
    torch.save(out, OUT)

    total = sum(p.numel() for p in net.parameters())
    loaded = sum(v.numel() for v in out.values())
    print(f"保存: {OUT}")
    print(f"迁移 {len(out)} 个张量, 覆盖 {loaded/1e6:.1f}M / {total/1e6:.1f}M 参数 ({loaded/total:.1%})")
    print(f"故意跳过: {skipped}")


if __name__ == "__main__":
    main()
