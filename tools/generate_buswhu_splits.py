#!/usr/bin/env python3
"""Generate deterministic semi-supervised manifests for BUSI-WHU.

BUSI-WHU differs from BUSI/DDTI/TN3K:
- Fixed outer split is the EMGANet official predefined split (647/139/141),
  NOT a project-side random.Random(42) split.
- Directory layout is images/ + masks/ + validation/ (not img/ mask/ val).
- Image and mask filenames differ (benign_0002.bmp vs benign_0002_mask.bmp),
  mapped via metadata.csv.
- Semi-supervised labeled subsets are stratified by benign/malignant and
  sampled with seed 1337; labeled_10 is guaranteed to be a subset of labeled_20.
"""

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MANIFEST_NAMES = (
    "train_all.txt",
    "labeled_10.txt",
    "unlabeled_10.txt",
    "labeled_20.txt",
    "unlabeled_20.txt",
    "val.txt",
    "test.txt",
)
EXPECTED = {"train": 647, "val": 139, "test": 141, "labeled_10": 65, "labeled_20": 129}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_split(dataset_root, split_name):
    """Return list of (image_filename, mask_filename, label) from metadata.csv."""
    split_dir = dataset_root / split_name
    meta_path = split_dir / "metadata.csv"
    if not meta_path.is_file():
        raise ValueError(f"missing metadata.csv in {split_dir}")

    image_dir = split_dir / "images"
    mask_dir = split_dir / "masks"
    records = []
    with meta_path.open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_rel = row["image_file_name"]  # e.g. images/benign_0002.bmp
            mask_rel = row["mask_file_name"]  # e.g. masks/benign_0002_mask.bmp
            img_name = Path(img_rel).name
            mask_name = Path(mask_rel).name
            label = row["label"].strip().lower()
            if label not in ("benign", "malignant"):
                raise ValueError(f"unexpected label {label!r} in {meta_path}")
            if not (image_dir / img_name).is_file():
                raise ValueError(f"missing image {img_name} in {split_dir}")
            if not (mask_dir / mask_name).is_file():
                raise ValueError(f"missing mask {mask_name} in {split_dir}")
            records.append((img_name, mask_name, label))
    return records


def stratified_sample(records, seed, count):
    """Stratified sampling by label; returns indices into records.

    Guarantees proportional allocation per class and uses a single seeded
    shuffle per class so that smaller subsets remain subsets of larger ones
    when both use the same seed and a proportional prefix.
    """
    by_label = {}
    for i, (_, _, label) in enumerate(records):
        by_label.setdefault(label, []).append(i)

    total = len(records)
    chosen = []
    for label, idxs in by_label.items():
        n_class = int(math.floor(count * len(idxs) / total + 0.5))
        shuffled = idxs[:]
        random.Random(seed).shuffle(shuffled)
        chosen.extend(shuffled[:n_class])
    return sorted(chosen)


def build_manifests(train_records, val_records, test_records, seed):
    # train_all = every image filename in train (in original metadata order)
    train_all = [r[0] for r in train_records]
    val = [r[0] for r in val_records]
    test = [r[0] for r in test_records]

    n20 = EXPECTED["labeled_20"]
    n10 = EXPECTED["labeled_10"]

    # Sample 20% first (larger), then take 10% as its prefix -> guaranteed subset.
    idx20 = stratified_sample(train_records, seed, n20)
    if len(idx20) != n20:
        raise ValueError(f"labeled_20 expected {n20}, got {len(idx20)}")

    labeled_20 = [train_records[i][0] for i in idx20]

    # For 10%, re-run stratified sampling on the SAME 20% subset so that the
    # per-class proportions are preserved and labeled_10 ⊆ labeled_20.
    sub20 = [train_records[i] for i in idx20]
    idx10_in_sub = stratified_sample(sub20, seed, n10)
    labeled_10 = [sub20[i][0] for i in idx10_in_sub]

    labeled_10_set = set(labeled_10)
    labeled_20_set = set(labeled_20)
    train_all_set = set(train_all)

    unlabeled_10 = [x for x in train_all if x not in labeled_10_set]
    unlabeled_20 = [x for x in train_all if x not in labeled_20_set]

    return {
        "train_all.txt": train_all,
        "labeled_10.txt": labeled_10,
        "unlabeled_10.txt": unlabeled_10,
        "labeled_20.txt": labeled_20,
        "unlabeled_20.txt": unlabeled_20,
        "val.txt": val,
        "test.txt": test,
    }


def validate_manifests(manifests, train_records, val_records, test_records):
    train = set(manifests["train_all.txt"])
    labeled10 = set(manifests["labeled_10.txt"])
    unlabeled10 = set(manifests["unlabeled_10.txt"])
    labeled20 = set(manifests["labeled_20.txt"])
    unlabeled20 = set(manifests["unlabeled_20.txt"])
    val = set(manifests["val.txt"])
    test = set(manifests["test.txt"])

    checks = [
        (len(train) == EXPECTED["train"], "train count"),
        (len(val) == EXPECTED["val"], "val count"),
        (len(test) == EXPECTED["test"], "test count"),
        (len(labeled10) == EXPECTED["labeled_10"], "labeled_10 count"),
        (len(labeled20) == EXPECTED["labeled_20"], "labeled_20 count"),
        (not (labeled10 & unlabeled10), "10% overlap"),
        (labeled10 | unlabeled10 == train, "10% covers train"),
        (not (labeled20 & unlabeled20), "20% overlap"),
        (labeled20 | unlabeled20 == train, "20% covers train"),
        (labeled10 < labeled20, "labeled_10 subset of labeled_20"),
        (unlabeled20 < unlabeled10, "unlabeled_20 subset of unlabeled_10"),
        (not (train & val or train & test or val & test), "outer split overlap"),
    ]
    for ok, msg in checks:
        if not ok:
            raise ValueError(f"BUSI-WHU: {msg}")

    # Every manifest entry must be a real image filename.
    train_img = {r[0] for r in train_records}
    val_img = {r[0] for r in val_records}
    test_img = {r[0] for r in test_records}
    if train != train_img or val != val_img or test != test_img:
        raise ValueError("BUSI-WHU: manifests do not match metadata image sets")


def manifest_bytes(items):
    return ("".join(f"{item}\n" for item in items)).encode("utf-8")


def write_dataset(output_dir, manifests, seed, dataset_root, counts):
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, items in manifests.items():
        (output_dir / filename).write_bytes(manifest_bytes(items))
    hashes = {filename: sha256(output_dir / filename) for filename in MANIFEST_NAMES}
    info = {
        "dataset": "BUSI-WHU",
        "seed": seed,
        "generation_time": datetime.now(timezone.utc).isoformat(),
        "source_root": str(dataset_root.resolve()),
        "manifest_format": "filename_only",
        "outer_split": "EMGANet official predefined split (no project random seed)",
        "sampling_method": (
            f"stratified by benign/malignant; independent random.Random({seed}).shuffle "
            "per class; labeled_10 selected as stratified prefix of labeled_20"
        ),
        "rounding_method": "floor(n * ratio + 0.5) per class",
        "train_count": counts["train"],
        "val_count": counts["val"],
        "test_count": counts["test"],
        "labeled_10_count": counts["labeled_10"],
        "unlabeled_10_count": counts["unlabeled_10"],
        "labeled_20_count": counts["labeled_20"],
        "unlabeled_20_count": counts["unlabeled_20"],
        "labeled_10_is_subset_of_labeled_20": True,
        "validation_passed": True,
        "manifest_sha256": hashes,
    }
    (output_dir / "split_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main():
    project = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path,
                        default=project / "数据集" / "当前" / "BUSI-WHU")
    parser.add_argument("--output-root", type=Path,
                        default=project / "semi_supervised_splits")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    train_records = load_split(args.dataset_root, "train")
    val_records = load_split(args.dataset_root, "validation")
    test_records = load_split(args.dataset_root, "test")

    manifests = build_manifests(train_records, val_records, test_records, args.seed)
    validate_manifests(manifests, train_records, val_records, test_records)

    output_dir = args.output_root / "BUSI-WHU" / f"seed{args.seed}"
    counts = {
        "train": len(train_records), "val": len(val_records), "test": len(test_records),
        "labeled_10": len(manifests["labeled_10.txt"]),
        "unlabeled_10": len(manifests["unlabeled_10.txt"]),
        "labeled_20": len(manifests["labeled_20.txt"]),
        "unlabeled_20": len(manifests["unlabeled_20.txt"]),
    }
    write_dataset(output_dir, manifests, args.seed, args.dataset_root, counts)

    # Report per-class breakdown of labeled subsets.
    train_by_name = {r[0]: r[2] for r in train_records}
    for tag in ("labeled_10", "labeled_20"):
        items = manifests[f"{tag}.txt"]
        cls = {}
        for name in items:
            cls[train_by_name[name]] = cls.get(train_by_name[name], 0) + 1
        print(f"BUSI-WHU {tag}: {cls}")

    print(
        "BUSI-WHU: PASS train={} val={} test={} labeled10={} unlabeled10={} "
        "labeled20={} unlabeled20={}".format(
            counts["train"], counts["val"], counts["test"],
            counts["labeled_10"], counts["unlabeled_10"],
            counts["labeled_20"], counts["unlabeled_20"],
        )
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
