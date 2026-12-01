#!/usr/bin/env python3
"""Append BUSI-WHU outer-split records into SPLIT_MANIFEST.json.

BUSI-WHU outer split is the EMGANet official predefined split (not project
seed 42). Image/mask filenames differ and are resolved via metadata.csv.
Only appends; does not touch the existing BUSI/DDTI/TN3K entries.
"""

import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_split(dataset_root, split_name):
    split_dir = dataset_root / split_name
    meta_path = split_dir / "metadata.csv"
    image_dir = split_dir / "images"
    mask_dir = split_dir / "masks"
    records = []
    with meta_path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            img_name = Path(row["image_file_name"]).name
            mask_name = Path(row["mask_file_name"]).name
            records.append({
                "filename": img_name,
                "image_sha256": sha256(image_dir / img_name),
                "mask_sha256": sha256(mask_dir / mask_name),
            })
    # Keep metadata order (deterministic, matches the official split).
    records.sort(key=lambda r: r["filename"])
    return records


def main():
    project = Path(__file__).resolve().parent.parent
    manifest_path = project / "SPLIT_MANIFEST.json"
    dataset_root = project / "数据集" / "当前" / "BUSI-WHU"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "BUSI-WHU" in manifest["datasets"]:
        print("BUSI-WHU already present in SPLIT_MANIFEST.json; aborting to avoid overwrite.")
        return 1

    datasets = {}
    for split, subdir in (("train", "train"), ("val", "validation"), ("test", "test")):
        files = load_split(dataset_root, subdir)
        datasets[split] = {"count": len(files), "files": files}
        print(f"BUSI-WHU {split}: {len(files)} files")

    manifest["datasets"]["BUSI-WHU"] = datasets
    manifest["outer_split"]["algorithm"]["BUSI-WHU"] = (
        "EMGANet official predefined 70/15/15 split (benign/malignant balanced); no project random seed"
    )
    manifest["generated_at"] = datetime.now(timezone.utc).isoformat()

    payload = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    tmp = manifest_path.with_name(manifest_path.name + ".tmp")
    tmp.write_bytes(payload)
    os.replace(str(tmp), str(manifest_path))
    print(f"PASS: updated SPLIT_MANIFEST.json, manifest_sha256={hashlib.sha256(payload).hexdigest()}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
