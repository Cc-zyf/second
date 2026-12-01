#!/usr/bin/env python3
"""Generate deterministic semi-supervised manifests for BUSI, DDTI, and TN3K."""

import argparse
import hashlib
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
EXPECTED = {
    "BUSI": {"train": 517, "val": 64, "test": 66, "labeled_10": 52, "labeled_20": 103},
    "DDTI": {"train": 509, "val": 63, "test": 65, "labeled_10": 51, "labeled_20": 102},
    "TN3K": {"train": 2303, "val": 576, "test": 614, "labeled_10": 230, "labeled_20": 461},
}
MANIFEST_NAMES = (
    "train_all.txt",
    "labeled_10.txt",
    "unlabeled_10.txt",
    "labeled_20.txt",
    "unlabeled_20.txt",
    "val.txt",
    "test.txt",
)


def image_names(directory):
    if not directory.is_dir():
        raise ValueError("Missing directory: {}".format(directory))
    return sorted(
        p.name for p in directory.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_bytes(items):
    return ("".join("{}\n".format(item) for item in items)).encode("utf-8")


def validate_source(dataset, dataset_root):
    expected = EXPECTED[dataset]
    splits = {}
    for split in ("train", "val", "test"):
        image_dir = dataset_root / split / "img"
        mask_dir = dataset_root / split / "mask"
        names = image_names(image_dir)
        mask_names = set(image_names(mask_dir))
        if len(names) != expected[split]:
            raise ValueError(
                "{} {} count mismatch: expected {}, found {}".format(
                    dataset, split, expected[split], len(names)
                )
            )
        if len(names) != len(set(names)):
            raise ValueError("{} {} contains duplicate filenames".format(dataset, split))
        missing_masks = sorted(set(names) - mask_names)
        if missing_masks:
            raise ValueError(
                "{} {} has {} images without same-name masks; first: {}".format(
                    dataset, split, len(missing_masks), missing_masks[0]
                )
            )
        splits[split] = names

    # The fixed split directories are authoritative. Matching basenames across them
    # would still be ambiguous to filename-only manifests, so reject such overlap.
    train_set, val_set, test_set = map(set, (splits["train"], splits["val"], splits["test"]))
    if train_set & val_set or train_set & test_set or val_set & test_set:
        raise ValueError("{} has filename overlap between train/val/test".format(dataset))
    return splits


def build_manifests(dataset, splits, seed):
    expected = EXPECTED[dataset]
    shuffled = list(splits["train"])
    random.Random(seed).shuffle(shuffled)
    n10 = int(math.floor(len(shuffled) * 0.10 + 0.5))
    n20 = int(math.floor(len(shuffled) * 0.20 + 0.5))
    if (n10, n20) != (expected["labeled_10"], expected["labeled_20"]):
        raise ValueError(
            "{} labeled counts mismatch: calculated {}/{}, expected {}/{}".format(
                dataset, n10, n20, expected["labeled_10"], expected["labeled_20"]
            )
        )
    return {
        "train_all.txt": list(splits["train"]),
        "labeled_10.txt": shuffled[:n10],
        "unlabeled_10.txt": shuffled[n10:],
        "labeled_20.txt": shuffled[:n20],
        "unlabeled_20.txt": shuffled[n20:],
        "val.txt": list(splits["val"]),
        "test.txt": list(splits["test"]),
    }


def validate_manifests(dataset, dataset_root, manifests):
    train = set(manifests["train_all.txt"])
    labeled10 = set(manifests["labeled_10.txt"])
    unlabeled10 = set(manifests["unlabeled_10.txt"])
    labeled20 = set(manifests["labeled_20.txt"])
    unlabeled20 = set(manifests["unlabeled_20.txt"])
    val = set(manifests["val.txt"])
    test = set(manifests["test.txt"])

    checks = [
        (not (labeled10 & unlabeled10), "10% labeled/unlabeled overlap"),
        (labeled10 | unlabeled10 == train, "10% split does not cover train"),
        (not (labeled20 & unlabeled20), "20% labeled/unlabeled overlap"),
        (labeled20 | unlabeled20 == train, "20% split does not cover train"),
        (labeled10 < labeled20, "labeled_10 is not a proper subset of labeled_20"),
        (unlabeled20 < unlabeled10, "unlabeled_20 is not a proper subset of unlabeled_10"),
        (not (train & val or train & test or val & test), "train/val/test overlap"),
    ]
    for ok, message in checks:
        if not ok:
            raise ValueError("{}: {}".format(dataset, message))

    locations = {
        "train_all.txt": ("train", False),
        "labeled_10.txt": ("train", True),
        "unlabeled_10.txt": ("train", False),
        "labeled_20.txt": ("train", True),
        "unlabeled_20.txt": ("train", False),
        "val.txt": ("val", True),
        "test.txt": ("test", True),
    }
    for filename, items in manifests.items():
        if len(items) != len(set(items)):
            raise ValueError("{} {} contains duplicate lines".format(dataset, filename))
        split, require_mask = locations[filename]
        for name in items:
            if Path(name).name != name or Path(name).is_absolute():
                raise ValueError("{} {} is not filename-only: {}".format(dataset, filename, name))
            if not (dataset_root / split / "img" / name).is_file():
                raise ValueError("Missing image referenced by {}: {}".format(filename, name))
            if require_mask and not (dataset_root / split / "mask" / name).is_file():
                raise ValueError("Missing mask referenced by {}: {}".format(filename, name))


def load_manifests(output_dir):
    manifests = {}
    for filename in MANIFEST_NAMES:
        path = output_dir / filename
        if not path.is_file():
            raise ValueError("Missing manifest: {}".format(path))
        manifests[filename] = path.read_text(encoding="utf-8").splitlines()
    return manifests


def write_dataset(dataset, dataset_root, output_dir, manifests, seed):
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, items in manifests.items():
        (output_dir / filename).write_bytes(manifest_bytes(items))
    hashes = {filename: sha256(output_dir / filename) for filename in MANIFEST_NAMES}
    info = {
        "dataset": dataset,
        "seed": seed,
        "generation_time": datetime.now(timezone.utc).isoformat(),
        "source_root": str(dataset_root.resolve()),
        "manifest_format": "filename_only",
        "sampling_method": "sort filenames, shuffle once with independent random.Random({}), select prefixes".format(seed),
        "rounding_method": "floor(n * ratio + 0.5)",
        "train_count": len(manifests["train_all.txt"]),
        "val_count": len(manifests["val.txt"]),
        "test_count": len(manifests["test.txt"]),
        "labeled_10_count": len(manifests["labeled_10.txt"]),
        "unlabeled_10_count": len(manifests["unlabeled_10.txt"]),
        "labeled_20_count": len(manifests["labeled_20.txt"]),
        "unlabeled_20_count": len(manifests["unlabeled_20.txt"]),
        "labeled_10_is_subset_of_labeled_20": True,
        "validation_passed": True,
        "manifest_sha256": hashes,
    }
    (output_dir / "split_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def parse_args():
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=project_root / "数据集" / "当前")
    parser.add_argument("--output-root", type=Path, default=project_root / "semi_supervised_splits")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--verify-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    # Preflight all sources before writing anything.
    sources = {}
    for dataset in EXPECTED:
        sources[dataset] = validate_source(dataset, args.input_root / dataset)

    for dataset in EXPECTED:
        dataset_root = args.input_root / dataset
        output_dir = args.output_root / dataset / "seed{}".format(args.seed)
        if args.verify_only:
            manifests = load_manifests(output_dir)
        else:
            manifests = build_manifests(dataset, sources[dataset], args.seed)
        validate_manifests(dataset, dataset_root, manifests)
        if not args.verify_only:
            write_dataset(dataset, dataset_root, output_dir, manifests, args.seed)
        expected = EXPECTED[dataset]
        print(
            "{}: PASS train={} val={} test={} labeled10={} unlabeled10={} labeled20={} unlabeled20={}".format(
                dataset,
                expected["train"], expected["val"], expected["test"],
                len(manifests["labeled_10.txt"]), len(manifests["unlabeled_10.txt"]),
                len(manifests["labeled_20.txt"]), len(manifests["unlabeled_20.txt"]),
            )
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        sys.exit(1)
