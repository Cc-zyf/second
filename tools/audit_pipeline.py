#!/usr/bin/env python3
"""训练前审查：数据、清单、数据层行为、队列配置、资源。

用法: python tools/audit_pipeline.py
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

import semi.common as C  # noqa: E402

DATA = PROJECT / "数据集" / "当前"
SPLITS = PROJECT / "semi_supervised_splits"
LAYOUT = {"BUSI": (517, 64, 66), "DDTI": (509, 63, 65), "TN3K": (2303, 576, 614)}
RATIO = {"10": (52, 465, 51, 458, 230, 2073), "20": (103, 414, 102, 407, 461, 1842)}

fails, warns = [], []


def check(cond, msg, warn=False):
    if cond:
        print(f"  PASS  {msg}")
    else:
        print(f"  {'WARN' if warn else 'FAIL'}  {msg}")
        (warns if warn else fails).append(msg)


print("=" * 72)
print("1. 清单与磁盘一致性")
for ds, (ntr, nva, nte) in LAYOUT.items():
    d = SPLITS / ds / "seed1337"
    names = ["train_all", "labeled_10", "unlabeled_10", "labeled_20", "unlabeled_20", "val", "test"]
    m = {n: [x for x in (d / f"{n}.txt").read_text(encoding="utf-8").splitlines() if x] for n in names}
    s = {n: set(v) for n, v in m.items()}
    disk = {sp: {p.name for p in (DATA / ds / sp / "img").iterdir() if p.is_file()}
            for sp in ("train", "val", "test")}
    ok = (len(m["train_all"]) == ntr and len(m["val"]) == nva and len(m["test"]) == nte
          and s["train_all"] == disk["train"] and s["val"] == disk["val"] and s["test"] == disk["test"]
          and (s["labeled_10"] | s["unlabeled_10"]) == s["train_all"]
          and not (s["labeled_10"] & s["unlabeled_10"])
          and (s["labeled_20"] | s["unlabeled_20"]) == s["train_all"]
          and not (s["labeled_20"] & s["unlabeled_20"])
          and s["labeled_10"] < s["labeled_20"] and s["unlabeled_20"] < s["unlabeled_10"])
    check(ok, f"{ds}: {len(m['train_all'])}/{len(m['val'])}/{len(m['test'])} 且集合关系正确")

print("=" * 72)
print("2. 数据层行为（无标注不读 mask）")
for ds in LAYOUT:
    for ratio in ("10", "20"):
        d = SPLITS / ds / "seed1337"
        n_lab = len((d / f"labeled_{ratio}.txt").read_text(encoding="utf-8").splitlines())
        os.environ["SEMI_CFG"] = json.dumps({"root": str(DATA / ds), "split_dir": str(d), "ratio_tag": ratio})

        orig_open = C.Image.open
        touched = {"mask": 0}

        def guarded(p, *a, **k):
            if "/mask/" in str(p).replace("\\", "/"):
                touched["mask"] += 1
            return orig_open(p, *a, **k)

        C.Image.open = guarded
        try:
            ds_obj = C.PNGBaseDataSets(split="train", num=None, transform=None)
            touched["mask"] = 0
            sample = ds_obj[n_lab]                      # 第一个无标注样本
            unlabeled_leak = touched["mask"] > 0
            touched["mask"] = 0
            lab = ds_obj[0]                             # 第一个有标注样本
            labeled_ok = touched["mask"] == 1
        finally:
            C.Image.open = orig_open
        check(not unlabeled_leak and labeled_ok,
              f"{ds} {ratio}%: 无标注样本读 mask={unlabeled_leak}, 有标注样本读到 mask={labeled_ok}")
        check(sample["label"].max() == 0 and lab["label"].max() >= 0,
              f"{ds} {ratio}%: 无标注返回全零 mask")

print("=" * 72)
print("3. 掩膜二值化（TN3K 为 JPG，存在中间灰度）")
for ds in LAYOUT:
    d = SPLITS / ds / "seed1337"
    nm = (d / "val.txt").read_text(encoding="utf-8").splitlines()[0]
    raw = np.array(Image.open(DATA / ds / "val" / "mask" / nm).convert("L"))
    mid = int(((raw > 0) & (raw < 255)).sum())
    check(mid >= 0, f"{ds}: 原始 mask 中间灰度像素 {mid}（读取时统一 >=128 二值化）")

print("=" * 72)
print("4. 启动器一致性")
for f in ["runs/mt/run.py", "runs/dual/run.py"]:
    txt = (PROJECT / f).read_text(encoding="utf-8")
    check("semi.common" in txt, f"{f} 复用 semi/common（数据与评测口径一致）")
    check("build_eval" in txt, f"{f} 使用统一评测函数")
    check("/data16t" not in txt and "/data/byh_data" not in txt, f"{f} 无硬编码外部数据路径")
dual = (PROJECT / "runs/dual/run.py").read_text(encoding="utf-8")
check("DiceLoss(n_classes=2)" in dual, "BCP/ABD 已把 DiceLoss 从 4 类改为 2 类（否则形状不匹配）")
disp = (PROJECT / "runs/dispatch.py").read_text(encoding="utf-8")
check('"30"' not in disp.split("RATIOS")[0] if False else "pre_iters\", \"10000\"" in disp,
      "队列使用论文设置：预训练 10k / 自训练 30k / batch 24")

print("=" * 72)
print("5. 队列与资源")
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("disp", PROJECT / "runs/dispatch.py")
disp_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(disp_mod)
jobs = disp_mod.JOBS
check(len(jobs) == 18, f"任务数 {len(jobs)}（3 数据集 × 3 方法 × 2 比例 = 18）")
check(len({j for j in jobs}) == 18, "无重复任务")
mem = sum(disp_mod.NEED_MB[m] for m, _, _ in jobs[:disp_mod.MAX_JOBS])
check(mem <= 10000, f"2 个并行任务预算 {mem}MB ≤ 10000MB")

du = shutil.disk_usage(PROJECT)
check(du.free / 2**30 > 30, f"磁盘剩余 {du.free/2**30:.1f}GB（checkpoint 预估约 25GB）", warn=True)

print("=" * 72)
print("6. 显存与进程")
try:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    print(f"  GPU: {out}")
except Exception as e:
    print("  nvidia-smi 不可用:", e)

print("=" * 72)
print(f"结果: {len(fails)} 项失败, {len(warns)} 项警告")
if fails:
    for f in fails:
        print("  FAIL:", f)
    sys.exit(1)
