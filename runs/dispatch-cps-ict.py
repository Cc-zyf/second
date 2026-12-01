#!/usr/bin/env python3
"""Strictly sequential CPS/ICT queue. Does not run unless invoked."""

import argparse
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
PYTHON = "/home/zyf/anaconda3/envs/mamba/bin/python"
RUNNERS = {"CPS": ROOT / "runs" / "cps" / "run.py",
           "ICT": ROOT / "runs" / "ict" / "run.py"}
PACKAGES = {"CPS": "CPS_TorchSemiSeg", "ICT": "ICT"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=list(RUNNERS), default=["CPS", "ICT"])
    parser.add_argument("--datasets", nargs="+", choices=["BUSI", "DDTI", "TN3K"],
                        default=["BUSI", "DDTI", "TN3K"])
    parser.add_argument("--ratios", nargs="+", choices=["10", "20"], default=["10", "20"])
    parser.add_argument("--tag", default="seedfix-r1")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    jobs = [(method, dataset, ratio) for method in args.methods
            for dataset in args.datasets for ratio in args.ratios]
    print(f"queue: {len(jobs)} jobs, strictly sequential", flush=True)
    for method, dataset, ratio in jobs:
        out = ROOT / "对比" / PACKAGES[method] / "result" / dataset / f"{ratio}pct" / "seed1337" / args.tag
        if (out / ".done").exists():
            print(f"skip done {method} {dataset} {ratio}%", flush=True)
            continue
        command = [PYTHON, str(RUNNERS[method]), "--dataset", dataset,
                   "--ratio", ratio, "--tag", args.tag]
        print("RUN " + " ".join(command), flush=True)
        if args.dry_run:
            continue
        out.mkdir(parents=True, exist_ok=True)
        with (out / "nohup.out").open("a", encoding="utf-8") as log:
            return_code = subprocess.run(command, cwd=ROOT, stdout=log,
                                         stderr=subprocess.STDOUT).returncode
        print(f"END {method} {dataset} {ratio}% rc={return_code}", flush=True)
        if return_code:
            raise SystemExit(f"failed: {method} {dataset} {ratio}% rc={return_code}")
        if not (out / "test_metrics.json").is_file() or not (out / "best.pth").is_file():
            raise SystemExit(f"incomplete outputs: {out}")
        (out / ".done").write_text("ok\n", encoding="utf-8")
    print("all jobs finished", flush=True)


if __name__ == "__main__":
    main()
