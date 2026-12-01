#!/usr/bin/env python3
"""ICT continuation queue: wait for the in-flight BUSI/10pct run, then run the
remaining ICT jobs (BUSI 20pct, DDTI 10/20, TN3K 10/20) strictly sequentially.

The BUSI/10pct run was launched manually (not via dispatch-cps-ict.py), so it
does not emit a `.done` marker on its own. This script waits for that process
(or its test_metrics.json), writes the `.done` marker, then drives the rest.
"""

import argparse
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
PYTHON = "/home/zyf/anaconda3/envs/mamba/bin/python"
RUNNER = ROOT / "runs" / "ict" / "run.py"
PACKAGE = "ICT"
WAIT_PID = 600649  # manual ICT BUSI/10pct process
WAIT_TAG = "seedfix-r1"
WAIT_OUT = ROOT / "对比" / PACKAGE / "result" / "BUSI" / "10pct" / "seed1337" / WAIT_TAG


def process_alive(pid):
    try:
        import os
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=["BUSI", "DDTI", "TN3K"],
                        default=["BUSI", "DDTI", "TN3K"])
    parser.add_argument("--ratios", nargs="+", choices=["10", "20"], default=["10", "20"])
    parser.add_argument("--tag", default="seedfix-r1")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-wait", action="store_true",
                        help="skip waiting for the in-flight BUSI/10pct run")
    args = parser.parse_args()

    # 1. Wait for the manual BUSI/10pct run to finish.
    if not args.skip_wait:
        print(f"waiting for manual ICT BUSI/10pct (pid {WAIT_PID}) ...", flush=True)
        while process_alive(WAIT_PID):
            time.sleep(30)
        # Give the filesystem a moment to flush the final outputs.
        time.sleep(5)
        if (WAIT_OUT / "test_metrics.json").is_file() and (WAIT_OUT / "best.pth").is_file():
            (WAIT_OUT / ".done").write_text("ok\n", encoding="utf-8")
            print(f"BUSI/10pct done -> wrote .done marker", flush=True)
        else:
            print(f"WARNING: BUSI/10pct outputs incomplete after process exit; "
                  f"check {WAIT_OUT}", flush=True)

    # 2. Run the remaining jobs sequentially (skipping any already done).
    jobs = [(dataset, ratio) for dataset in args.datasets for ratio in args.ratios]
    jobs = [j for j in jobs if not (j[0] == "BUSI" and j[1] == "10")]
    print(f"queue: {len(jobs)} remaining ICT jobs, strictly sequential", flush=True)
    for dataset, ratio in jobs:
        out = ROOT / "对比" / PACKAGE / "result" / dataset / f"{ratio}pct" / "seed1337" / args.tag
        if (out / ".done").exists():
            print(f"skip done ICT {dataset} {ratio}%", flush=True)
            continue
        command = [PYTHON, str(RUNNER), "--dataset", dataset,
                   "--ratio", ratio, "--tag", args.tag]
        print("RUN " + " ".join(command), flush=True)
        if args.dry_run:
            continue
        out.mkdir(parents=True, exist_ok=True)
        with (out / "nohup.out").open("a", encoding="utf-8") as log:
            return_code = subprocess.run(command, cwd=ROOT, stdout=log,
                                         stderr=subprocess.STDOUT).returncode
        print(f"END ICT {dataset} {ratio}% rc={return_code}", flush=True)
        if return_code:
            raise SystemExit(f"failed: ICT {dataset} {ratio}% rc={return_code}")
        if not (out / "test_metrics.json").is_file() or not (out / "best.pth").is_file():
            raise SystemExit(f"incomplete outputs: {out}")
        (out / ".done").write_text("ok\n", encoding="utf-8")
    print("all ICT jobs finished", flush=True)


if __name__ == "__main__":
    main()
