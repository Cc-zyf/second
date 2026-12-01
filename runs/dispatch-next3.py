#!/usr/bin/env python3
"""Sequential queue for URPC, MC-Net+, and DCDT. Does not run unless invoked."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
PY="/home/zyf/anaconda3/envs/mamba/bin/python"
METHODS={"URPC":ROOT/"runs/urpc/run.py","MCNET":ROOT/"runs/mcnet/run.py","DCDT":ROOT/"runs/dcdt/run.py"}
PKG={"URPC":"SSL4MIS","MCNET":"MC-Net","DCDT":"DCDT"}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--methods",nargs="+",choices=list(METHODS),default=list(METHODS))
    ap.add_argument("--datasets",nargs="+",choices=["BUSI","DDTI","TN3K","BUSI-WHU"],default=["BUSI","DDTI","TN3K"])
    ap.add_argument("--ratios",nargs="+",choices=["10","20"],default=["10","20"])
    ap.add_argument("--tag",default="seedfix-r1")
    ap.add_argument("--dry-run",action="store_true")
    args=ap.parse_args()
    jobs=[(m,d,r) for m in args.methods for d in args.datasets for r in args.ratios]
    print(f"queue: {len(jobs)} jobs, strictly sequential",flush=True)
    for method,dataset,ratio in jobs:
        out=ROOT/"对比"/PKG[method]/"result"/dataset/f"{ratio}pct"/"seed1337"/args.tag
        if (out/".done").exists():
            print(f"skip done {method} {dataset} {ratio}%",flush=True); continue
        cmd=[PY,str(METHODS[method]),"--dataset",dataset,"--ratio",ratio,"--tag",args.tag]
        print("RUN "+" ".join(cmd),flush=True)
        if args.dry_run: continue
        out.mkdir(parents=True,exist_ok=True)
        with (out/"nohup.out").open("a") as log:
            rc=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
        print(f"END {method} {dataset} {ratio}% rc={rc}",flush=True)
        if rc:
            raise SystemExit(f"failed: {method} {dataset} {ratio}% rc={rc}")
        if not (out/"test_metrics.json").is_file() or not (out/"best.pth").is_file():
            raise SystemExit(f"incomplete outputs: {out}")
        (out/".done").write_text("ok\n",encoding="utf-8")
    print("all jobs finished",flush=True)

if __name__=="__main__":main()
