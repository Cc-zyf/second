#!/usr/bin/env python3
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms

project = Path(__file__).resolve().parent.parent
code = project / "对比" / "ABD" / "code"
sys.path.insert(0, str(project))
sys.path.insert(0, str(code))
os.environ["SEMI_CFG"] = json.dumps({
    "root": str(project / "数据集" / "当前" / "BUSI"),
    "split_dir": str(project / "semi_supervised_splits" / "BUSI" / "seed1337"),
    "ratio_tag": "10",
})

from semi.common import PNGBaseDataSets
from dataloaders.dataset import WeakStrongAugment

random.seed(1337)
np.random.seed(1337)
torch.manual_seed(1337)
ds = PNGBaseDataSets(split="train", transform=transforms.Compose([WeakStrongAugment([256, 256])]))
for idx in range(8):
    sample = ds[idx]
    weak = sample["image"].float()
    strong = sample["image_strong"].float()
    print(idx,
          "weak", float(weak.min()), float(weak.max()), float(weak.mean()),
          "strong", float(strong.min()), float(strong.max()), float(strong.mean()))
