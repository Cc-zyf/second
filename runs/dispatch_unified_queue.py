#!/usr/bin/env python3
"""Unified 3-stage queue dispatcher with strict <= 20 GB GPU budget.

Stages (strict stage barrier between stages):
  Stage 1 (8 jobs): UA-MT on BUSI, DDTI, TN3K, BUSI-WHU x 10/20%
  Stage 2 (5 jobs): CPS missing runs (DDTI 20%, TN3K 10/20%, BUSI-WHU 10/20%)
  Stage 3 (12 jobs): MeanTeacher, MC-Net+, URPC, BCP, ICT, ABD on BUSI-WHU x 10/20%

Usage:
  python runs/dispatch_unified_queue.py --dry-run
  nohup /home/zyf/anaconda3/envs/mamba/bin/python -u runs/dispatch_unified_queue.py \
      > runs/dispatch_unified_queue.log 2>&1 < /dev/null &
"""

import argparse
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = "/home/zyf/anaconda3/envs/mamba/bin/python"
STATUS_PATH = ROOT / "runs" / "unified_queue_status.json"

BUDGET_MB = 20000
STARTUP_COOLDOWN_SEC = 60
POLL_SEC = 15

PKG = {
    "UA-MT": "UA-MT-master",
    "CPS": "CPS_TorchSemiSeg",
    "MeanTeacher": "MeanTeacher_SSL4MIS",
    "MC-Net+": "MC-Net",
    "URPC": "SSL4MIS",
    "BCP": "BCP",
    "ICT": "ICT",
    "ABD": "ABD",
    "UNet-Sup": "UNet_SupOnly",
}

EST_MB = {
    "UA-MT": 5500,
    "CPS": 12500,
    "MeanTeacher": 5000,
    "ICT": 5500,
    "URPC": 5500,
    "MC-Net+": 6000,
    "BCP": 7500,
    "ABD": 11500,
    "UNet-Sup": 4500,
}


def build_stages():
    stage1 = [
        ("UA-MT", ds, r)
        for ds in ("BUSI", "DDTI", "TN3K", "BUSI-WHU")
        for r in ("10", "20")
    ]
    stage2 = [
        ("CPS", "DDTI", "20"),
        ("CPS", "TN3K", "10"),
        ("CPS", "TN3K", "20"),
        ("CPS", "BUSI-WHU", "10"),
        ("CPS", "BUSI-WHU", "20"),
    ]
    stage3 = [
        (m, "BUSI-WHU", r)
        for m in ("MeanTeacher", "MC-Net+", "URPC", "BCP", "ICT", "ABD")
        for r in ("10", "20")
    ]
    stage4 = [
        ("UNet-Sup", ds, r)
        for ds in ("BUSI", "DDTI", "TN3K", "BUSI-WHU")
        for r in ("10", "20", "100")
    ]
    return {1: stage1, 2: stage2, 3: stage3, 4: stage4}


def build_command(method, dataset, ratio, tag):
    if method == "UA-MT":
        return [
            PY, str(ROOT / "runs" / "uamt" / "run.py"),
            "--dataset", dataset, "--ratio", ratio,
            "--iters", "30000", "--batch", "24", "--labeled_bs", "12", "--tag", tag,
        ]
    if method == "CPS":
        return [
            PY, str(ROOT / "runs" / "cps" / "run.py"),
            "--dataset", dataset, "--ratio", ratio, "--tag", tag,
        ]
    if method == "MeanTeacher":
        return [
            PY, str(ROOT / "runs" / "mt" / "run.py"),
            "--dataset", dataset, "--ratio", ratio,
            "--iters", "30000", "--batch", "24", "--labeled_bs", "12", "--tag", tag,
        ]
    if method == "MC-Net+":
        return [
            PY, str(ROOT / "runs" / "mcnet" / "run.py"),
            "--dataset", dataset, "--ratio", ratio, "--tag", tag,
        ]
    if method == "URPC":
        return [
            PY, str(ROOT / "runs" / "urpc" / "run.py"),
            "--dataset", dataset, "--ratio", ratio, "--tag", tag,
        ]
    if method == "BCP":
        return [
            PY, str(ROOT / "runs" / "dual" / "run.py"),
            "--method", "BCP", "--dataset", dataset, "--ratio", ratio,
            "--iters", "30000", "--batch", "24", "--labeled_bs", "12", "--tag", tag,
        ]
    if method == "ICT":
        return [
            PY, str(ROOT / "runs" / "ict" / "run.py"),
            "--dataset", dataset, "--ratio", ratio, "--tag", tag,
        ]
    if method == "ABD":
        return [
            PY, str(ROOT / "runs" / "dual" / "run.py"),
            "--method", "ABD", "--dataset", dataset, "--ratio", ratio,
            "--iters", "30000", "--batch", "24", "--labeled_bs", "12", "--tag", tag,
        ]
    if method == "UNet-Sup":
        return [
            PY, str(ROOT / "runs" / "sup" / "run.py"),
            "--dataset", dataset, "--ratio", ratio,
            "--iters", "30000", "--batch", "24", "--tag", tag,
        ]
    raise ValueError(f"Unknown method: {method}")


def result_dir(method, dataset, ratio, tag):
    return ROOT / "对比" / PKG[method] / "result" / dataset / f"{ratio}pct" / "seed1337" / tag


def is_done(out_dir):
    return (
        (out_dir / ".done").is_file()
        and (out_dir / "test_metrics.json").is_file()
        and (out_dir / "run_summary.json").is_file()
    )


def clean_partial_dir(out_dir):
    if not out_dir.exists():
        return
    stale_files = [
        "metrics.jsonl", "train.log", "nohup.out", "config.json",
        "test_metrics.json", "training_curve.csv", "training_curve.png",
        "run_summary.json",
    ]
    for fn in stale_files:
        p = out_dir / fn
        if p.is_file():
            p.unlink()
    for p in out_dir.glob("*.pth"):
        if p.is_file():
            p.unlink()
    for sub in ("pre_train", "self_train", "log"):
        sp = out_dir / sub
        if sp.is_dir():
            shutil.rmtree(sp)


def gpu_used_mb():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return max(int(line.strip()) for line in out.strip().splitlines() if line.strip())


def pid_tree_vram_mb(root_pid):
    pids = {root_pid}
    try:
        children = subprocess.check_output(
            ["ps", "-eo", "pid,ppid"], text=True
        ).splitlines()[1:]
        parent_map = {}
        for row in children:
            parts = row.split()
            if len(parts) == 2:
                c, p = int(parts[0]), int(parts[1])
                parent_map.setdefault(p, []).append(c)
        stack = [root_pid]
        while stack:
            cur = stack.pop()
            for ch in parent_map.get(cur, []):
                if ch not in pids:
                    pids.add(ch)
                    stack.append(ch)
    except Exception:
        pass

    total = 0.0
    try:
        apps = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
        )
        for line in apps.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit():
                if int(parts[0]) in pids:
                    try:
                        total += float(parts[1])
                    except ValueError:
                        pass
    except Exception:
        pass
    return total


def write_status(state):
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    STATUS_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stages", nargs="+", type=int, choices=[1, 2, 3, 4], default=[1, 2, 3, 4])
    ap.add_argument("--tag", default="seedfix-r1")
    ap.add_argument("--budget", type=int, default=BUDGET_MB)
    args = ap.parse_args()

    stages = build_stages()
    all_jobs = []
    for st in args.stages:
        for m, ds, r in stages[st]:
            all_jobs.append((st, m, ds, r))

    print(f"Unified queue: {len(all_jobs)} jobs across stages {args.stages}, budget={args.budget} MB, tag={args.tag}", flush=True)

    if args.dry_run:
        for idx, (st, m, ds, r) in enumerate(all_jobs, 1):
            out = result_dir(m, ds, r, args.tag)
            done = is_done(out)
            cmd = " ".join(build_command(m, ds, r, args.tag))
            print(f"  [{idx:02d}/S{st}] {'SKIP(done)' if done else 'RUN ':9s} est={EST_MB[m]:5d}MB | {m:12s} {ds:8s} {r}% | {cmd}")
        return

    status = {
        "budget_mb": args.budget,
        "stages": args.stages,
        "tag": args.tag,
        "total_jobs": len(all_jobs),
        "completed": [],
        "skipped": [],
        "failed": [],
        "running": [],
        "pending_count": len(all_jobs),
    }
    write_status(status)

    last_launch_ts = 0.0

    for st in args.stages:
        pending = list(stages[st])
        active = {}  # job_key -> dict
        print(f"\n=== Entering Stage {st} ({len(pending)} jobs) ===", flush=True)

        while pending or active:
            # 1. Sample active processes & handle completions
            for key in list(active.keys()):
                info = active[key]
                proc = info["proc"]
                vram_now = pid_tree_vram_mb(proc.pid)
                if vram_now > info["peak_vram_mb"]:
                    info["peak_vram_mb"] = vram_now

                rc = proc.poll()
                if rc is None:
                    continue

                info["log_fh"].close()
                elapsed = time.time() - info["start_ts"]
                m, ds, r = info["method"], info["dataset"], info["ratio"]
                out = info["out_dir"]
                print(f"[S{st}] EXIT {m} {ds} {r}% rc={rc} elapsed={elapsed/3600:.2f}h peak_vram={info['peak_vram_mb']:.0f}MB", flush=True)

                if rc == 0:
                    post_cmd = [
                        PY, str(ROOT / "tools" / "postprocess_run.py"),
                        "--method", m, "--dataset", ds, "--ratio", r, "--tag", args.tag,
                        "--elapsed-sec", f"{elapsed:.2f}",
                        "--peak-vram-mb", f"{info['peak_vram_mb']:.1f}",
                    ]
                    post_res = subprocess.run(post_cmd, cwd=ROOT, capture_output=True, text=True)
                    print(post_res.stdout.strip(), flush=True)
                    if post_res.stderr.strip():
                        print("[postprocess stderr]", post_res.stderr.strip(), flush=True)
                    if post_res.returncode == 0 and (out / "test_metrics.json").is_file() and (out / "run_summary.json").is_file():
                        (out / ".done").write_text("ok\n", encoding="utf-8")
                        status["completed"].append({
                            "stage": st, "method": m, "dataset": ds, "ratio": r,
                            "elapsed_sec": round(elapsed, 1),
                            "peak_vram_mb": round(info["peak_vram_mb"], 1),
                        })
                        print(f"[S{st}] DONE {m} {ds} {r}%", flush=True)
                    else:
                        status["failed"].append({
                            "stage": st, "method": m, "dataset": ds, "ratio": r,
                            "reason": f"postprocess failed rc={post_res.returncode}",
                        })
                        print(f"[S{st}] POSTPROCESS FAILED {m} {ds} {r}%", flush=True)
                else:
                    status["failed"].append({
                        "stage": st, "method": m, "dataset": ds, "ratio": r,
                        "reason": f"train rc={rc}",
                    })
                    print(f"[S{st}] TRAIN FAILED {m} {ds} {r}% rc={rc}", flush=True)

                del active[key]

            # 2. Skip already completed jobs at front of pending
            while pending:
                m, ds, r = pending[0]
                out = result_dir(m, ds, r, args.tag)
                if is_done(out):
                    print(f"[S{st}] SKIP DONE {m} {ds} {r}%", flush=True)
                    status["skipped"].append({"stage": st, "method": m, "dataset": ds, "ratio": r})
                    pending.pop(0)
                    continue
                break

            # 3. Try launching next job in current stage within 20 GB cap
            if pending:
                m, ds, r = pending[0]
                est = EST_MB[m]
                reserved = sum(v["est_mb"] for v in active.values())
                real_used = gpu_used_mb()
                cooldown_ok = (not active) or ((time.time() - last_launch_ts) >= STARTUP_COOLDOWN_SEC)
                if cooldown_ok and (reserved + est <= args.budget) and (real_used + est <= args.budget):
                    pending.pop(0)
                    out = result_dir(m, ds, r, args.tag)
                    clean_partial_dir(out)
                    out.mkdir(parents=True, exist_ok=True)
                    cmd = build_command(m, ds, r, args.tag)
                    log_fh = (out / "nohup.out").open("w", encoding="utf-8")
                    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log_fh, stderr=subprocess.STDOUT)
                    last_launch_ts = time.time()
                    key = f"{m}:{ds}:{r}"
                    active[key] = {
                        "stage": st, "method": m, "dataset": ds, "ratio": r,
                        "est_mb": est, "proc": proc, "log_fh": log_fh,
                        "out_dir": out, "start_ts": last_launch_ts,
                        "peak_vram_mb": 0.0,
                    }
                    print(f"[S{st}] LAUNCH pid={proc.pid} {m} {ds} {r}% | est={est}MB, reserved_now={reserved+est}MB, gpu_used_before={real_used}MB", flush=True)

            # 4. Update status JSON
            status["running"] = [
                {
                    "stage": v["stage"], "method": v["method"], "dataset": v["dataset"],
                    "ratio": v["ratio"], "pid": v["proc"].pid, "est_mb": v["est_mb"],
                    "peak_vram_mb": round(v["peak_vram_mb"], 1),
                    "elapsed_min": round((time.time() - v["start_ts"]) / 60.0, 1),
                }
                for v in active.values()
            ]
            remaining_in_later_stages = sum(len(stages[s]) for s in args.stages if s > st)
            status["pending_count"] = len(pending) + remaining_in_later_stages
            write_status(status)

            if pending or active:
                time.sleep(POLL_SEC)

        print(f"=== Stage {st} finished ===", flush=True)

    print("\n=== ALL STAGES FINISHED ===", flush=True)
    print(f"completed={len(status['completed'])}, skipped={len(status['skipped'])}, failed={len(status['failed'])}", flush=True)


if __name__ == "__main__":
    main()