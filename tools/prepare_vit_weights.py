#!/usr/bin/env python3
import argparse
from pathlib import Path
import urllib.request
import timm
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--show-source", action="store_true")
args = parser.parse_args()
root = Path(__file__).resolve().parent.parent
target = root / "weights" / "vit_base_patch16_224.pth"
target.parent.mkdir(parents=True, exist_ok=True)
if args.show_source:
    model = timm.create_model("vit_base_patch16_224.augreg_in21k_ft_in1k", pretrained=False)
    print(model.pretrained_cfg)
    raise SystemExit(0)
npz = target.with_suffix(".npz")
url = "https://storage.googleapis.com/vit_models/augreg/B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.01-res_224.npz"
if not npz.is_file():
    print(f"downloading {url} -> {npz}")
    urllib.request.urlretrieve(url, npz)
model = timm.create_model("vit_base_patch16_224.augreg_in21k_ft_in1k", pretrained=False)
model.load_pretrained(str(npz))
torch.save(model.state_dict(), target)
print(f"saved {target} parameters={sum(p.numel() for p in model.parameters())}")
