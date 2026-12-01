#!/usr/bin/env python3
"""清理中间检查点：每个目录只保留「最优权重」+「最后一次迭代权重」。

保留规则（按目录分别执行）：
- 文件名含 best_model 的（unet_best_model.pth / unet_best_model1.pth / ...）→ 保留
- iter_*.pth 中迭代号最大的 N 个（默认 1）→ 保留
- 其余 iter_*.pth → 删除

用法:
    python tools/prune_ckpts.py --dry-run          # 只看会删什么
    python tools/prune_ckpts.py                    # 实际删除
    python tools/prune_ckpts.py --root 对比/BCP/result --keep-last 2
"""

import argparse
import re
from pathlib import Path

ITER_RE = re.compile(r"(?:iter|ep)_(\d+)")
PROJECT = Path(__file__).resolve().parent.parent


def prune_dir(d: Path, keep_last=1, dry=False):
    files = [p for p in d.glob("*.pth") if p.is_file()]
    if not files:
        return 0, 0

    best = [p for p in files if "best_model" in p.name]
    iters = []
    for p in files:
        m = ITER_RE.search(p.name)
        if m:
            iters.append((int(m.group(1)), p))
    iters.sort(key=lambda x: x[0])

    # 只清理 iter_*.pth；不认识的文件（如官方发布权重 ACDC_10.pth）一律不碰
    keep = {p for p in best}
    keep |= {p for _, p in iters[-keep_last:]} if keep_last > 0 else set()
    drop = [p for _, p in iters if p not in keep]

    freed = 0
    for p in drop:
        freed += p.stat().st_size
        if not dry:
            p.unlink()
    if drop:
        print(f"  {'[dry] ' if dry else ''}{d}: 保留 {len(keep)} 个, 删除 {len(drop)} 个, "
              f"释放 {freed/2**20:.0f}MB")
    return len(drop), freed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(PROJECT / "对比"), help="扫描根目录")
    ap.add_argument("--keep-last", type=int, default=1, help="每个目录额外保留最近 N 个 iter 权重")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    dirs = sorted({p.parent for p in root.rglob("*.pth")})
    total_n = total_b = 0
    print(f"扫描 {root} 下 {len(dirs)} 个含权重的目录")
    for d in dirs:
        n, b = prune_dir(d, args.keep_last, args.dry_run)
        total_n += n
        total_b += b
    print(f"合计: {'将' if args.dry_run else '已'}删除 {total_n} 个文件, 释放 {total_b/2**20:.0f}MB "
          f"({total_b/2**30:.2f}GB)")


if __name__ == "__main__":
    main()
