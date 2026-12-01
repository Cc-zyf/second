#!/usr/bin/env python3
"""CPU-only structural smoke test; does not train or touch result files."""
import sys
from pathlib import Path
import torch

root = Path(__file__).resolve().parent.parent

ssl = root / "对比" / "SSL4MIS" / "code"
sys.path.insert(0, str(ssl))
from networks.unet import UNet_URPC
m = UNet_URPC(in_chns=1, class_num=2).eval()
with torch.no_grad():
    outs = m(torch.zeros(1, 1, 64, 64))
assert len(outs) == 4 and all(tuple(x.shape) == (1, 2, 64, 64) for x in outs)
print("URPC_OK", [tuple(x.shape) for x in outs])
for name in list(sys.modules):
    if name == "networks" or name.startswith("networks."):
        del sys.modules[name]
sys.path.remove(str(ssl))

mc = root / "对比" / "MC-Net" / "code"
sys.path.insert(0, str(mc))
from networks.unet import MCNet2d_v2
m = MCNet2d_v2(in_chns=1, class_num=2).eval()
with torch.no_grad():
    outs = m(torch.zeros(1, 1, 64, 64))
assert len(outs) == 3 and all(tuple(x.shape) == (1, 2, 64, 64) for x in outs)
print("MCNET_PLUS_OK", [tuple(x.shape) for x in outs])
