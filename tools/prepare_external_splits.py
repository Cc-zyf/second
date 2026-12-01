#!/usr/bin/env python3
"""为 CSC-PA / RA-BUSSeg 生成数据软链与划分清单，复用本项目的固定 split。

两个上游仓库只发布了 data_list（CSC-PA 的还是空文件），且对目录名/文件名的
假设与本项目不同：

  CSC-PA    : data_root/img/<name> 与 data_root/label/<stem>_mask.png
              data_list 每行必须能 `split('\\t')[0].split('/')[1]` 解析出 <name>
  RA-BUSSeg : data_root + '/image/<name>' 与 data_root + '/label/<name>'
              data_list 每行就是裸文件名

本项目数据集是 train/val/test 下 img/ 与 mask/ 同名文件。因为
generate_semi_supervised_splits.py 已强制 train/val/test 文件名互不重叠，
可以安全地把三个 split 平铺进同一个软链目录。

用法:
    python tools/prepare_external_splits.py                # 全部生成
    python tools/prepare_external_splits.py --verify       # 只校验
"""

import argparse
import json
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "数据集" / "当前"
SPLITS = PROJECT / "semi_supervised_splits"
COMPARE = PROJECT / "对比"

DATASETS = ("BUSI", "DDTI", "TN3K")
RATIOS = ("10", "20")

# 每个上游仓库的目录布局与 data_list 行格式
LAYOUTS = {
    "CSC-PA": {
        "img_dir": "img",
        "label_dir": "label",
        "label_name": lambda name: Path(name).stem + "_mask.png",
        # 上游读 readlines() 后做 item.split('\t')[0].split('/')[1]，不 strip 换行；
        # 因此第一列之后必须还有一列，否则文件名会带着 '\n'。
        "list_line": lambda name: f"img/{name}\timg/{name}",
    },
    "RA-BUSSeg": {
        "img_dir": "image",
        "label_dir": "label",
        "label_name": lambda name: name,
        "list_line": lambda name: name,
    },
}


def read_list(path):
    return [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def link(src, dst):
    """相对软链，幂等。"""
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and Path(os.readlink(dst)) == src:
            return False
        dst.unlink()
    dst.symlink_to(os.path.relpath(src, dst.parent))
    return True


def build(method, dataset, verify_only=False):
    layout = LAYOUTS[method]
    root = COMPARE / method / "data" / "adapted" / dataset
    img_dir = root / layout["img_dir"]
    label_dir = root / layout["label_dir"]
    list_dir = root / "lists"

    split_dir = SPLITS / dataset / "seed1337"
    src_root = DATA / dataset

    # 汇总需要的文件名：训练用的 labeled/unlabeled + val + test
    # 键是相对 lists/ 的路径（不含 .txt）。必须用 labeled.txt 而非 labeled_10.txt，
    # 因为上游 loader 靠 str.replace("labeled.txt","unlabeled.txt") 推导无标注清单。
    groups = {}
    for ratio in RATIOS:
        groups[f"{ratio}pct/labeled"] = read_list(split_dir / f"labeled_{ratio}.txt")
        groups[f"{ratio}pct/unlabeled"] = read_list(split_dir / f"unlabeled_{ratio}.txt")
    groups["val"] = read_list(split_dir / "val.txt")
    groups["test"] = read_list(split_dir / "test.txt")

    # 文件名 -> 所属 split（用于定位源文件）；训练集清单名为 train_all.txt
    owner = {}
    for split, manifest in (("train", "train_all.txt"), ("val", "val.txt"), ("test", "test.txt")):
        for name in read_list(split_dir / manifest):
            owner[name] = split

    missing = []
    for group, names in groups.items():
        for name in names:
            if name not in owner:
                missing.append(f"{group}:{name}")
    if missing:
        raise SystemExit(f"{dataset} 清单引用了未知文件: {missing[:5]}")

    if verify_only:
        problems = []
        for name, split in owner.items():
            img = img_dir / name
            lab = label_dir / layout["label_name"](name)
            if not (img.exists() and lab.exists()):
                problems.append(name)
        for group, names in groups.items():
            p = list_dir / f"{group}.txt"
            if not p.is_file():
                problems.append("missing list " + str(p))
            elif read_list(p) != [layout["list_line"](n) for n in names]:
                problems.append("stale list " + str(p))
        status = "OK" if not problems else f"FAIL({len(problems)}): {problems[:5]}"
        print(f"{method}/{dataset}: {status}")
        return not problems

    img_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    list_dir.mkdir(parents=True, exist_ok=True)

    new_links = 0
    for name, split in owner.items():
        src_img = src_root / split / "img" / name
        src_mask = src_root / split / "mask" / name
        if not src_img.is_file():
            raise SystemExit(f"缺少图像: {src_img}")
        if not src_mask.is_file():
            raise SystemExit(f"缺少掩码: {src_mask}")
        new_links += link(src_img, img_dir / name)
        new_links += link(src_mask, label_dir / layout["label_name"](name))

    for group, names in groups.items():
        p = list_dir / f"{group}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(layout["list_line"](n) + "\n" for n in names), encoding="utf-8")

    info = {
        "method": method, "dataset": dataset,
        "source": str(src_root), "split_dir": str(split_dir),
        "n_images": len(owner),
        "groups": {k: len(v) for k, v in groups.items()},
        "list_format": "img/<name>" if method == "CSC-PA" else "<name>",
        "new_links": new_links,
    }
    (root / "adapt_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{method}/{dataset}: images={len(owner)} new_links={new_links} "
          f"groups={info['groups']}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=list(LAYOUTS), choices=list(LAYOUTS))
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    ok = True
    for method in args.methods:
        for dataset in args.datasets:
            ok &= build(method, dataset, verify_only=args.verify)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
