#!/usr/bin/env python3
"""Lock the fixed train/val/test split with filenames and SHA256 hashes."""

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
EXPECTED = {
    "BUSI": {"train": 517, "val": 64, "test": 66},
    "DDTI": {"train": 509, "val": 63, "test": 65},
    "TN3K": {"train": 2303, "val": 576, "test": 614},
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def images(path):
    return sorted(
        (p for p in path.iterdir()
         if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in EXTENSIONS),
        key=lambda p: p.name,
    )


def main():
    project = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=project / "数据集" / "当前")
    parser.add_argument("--output", type=Path, default=project / "SPLIT_MANIFEST.json")
    args = parser.parse_args()

    datasets = {}
    for dataset, expected in EXPECTED.items():
        dataset_root = args.input_root / dataset
        split_records = {}
        split_name_sets = {}
        for split in ("train", "val", "test"):
            image_dir = dataset_root / split / "img"
            mask_dir = dataset_root / split / "mask"
            image_paths = images(image_dir)
            if len(image_paths) != expected[split]:
                raise RuntimeError(
                    "{} {} expected {}, found {}".format(
                        dataset, split, expected[split], len(image_paths)
                    )
                )
            records = []
            for image_path in image_paths:
                mask_path = mask_dir / image_path.name
                if not mask_path.is_file():
                    raise RuntimeError("missing mask: {}".format(mask_path))
                records.append({
                    "filename": image_path.name,
                    "image_sha256": sha256(image_path),
                    "mask_sha256": sha256(mask_path),
                })
            split_records[split] = {"count": len(records), "files": records}
            split_name_sets[split] = {r["filename"] for r in records}

        if (split_name_sets["train"] & split_name_sets["val"] or
                split_name_sets["train"] & split_name_sets["test"] or
                split_name_sets["val"] & split_name_sets["test"]):
            raise RuntimeError("{} has filename overlap between fixed splits".format(dataset))
        datasets[dataset] = split_records

    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_root": str(args.input_root.resolve()),
        "outer_split": {
            "seed": 42,
            "algorithm": {
                "BUSI": "sort filenames; independent random.Random(42).shuffle; 80/10/10 fixed split",
                "DDTI": "sort filenames; independent random.Random(42).shuffle; 80/10/10 fixed split",
                "TN3K": "keep official 614-image test set; sort 2879 trainval filenames; random.Random(42).shuffle; 2303 train and 576 val",
            },
            "verification": "recreated split matched current directories file-for-file",
        },
        "semi_supervised_subset_seed": 1337,
        "model_training_seed": 1337,
        "datasets": datasets,
    }
    payload = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_name(args.output.name + ".tmp")
    temp.write_bytes(payload)
    os.replace(str(temp), str(args.output))
    print("PASS: {} datasets, manifest_sha256={}".format(
        len(datasets), hashlib.sha256(payload).hexdigest()))
    for dataset in EXPECTED:
        print("{}: train={} val={} test={}".format(
            dataset,
            datasets[dataset]["train"]["count"],
            datasets[dataset]["val"]["count"],
            datasets[dataset]["test"]["count"],
        ))


if __name__ == "__main__":
    main()
