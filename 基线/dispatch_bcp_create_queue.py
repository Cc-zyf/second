#!/usr/bin/env python3
"""Three-channel parallel queue dispatcher for BCP innovation sandboxes (24 jobs).

Channels (each runs strictly 1 active job at a time, up to 3 channels concurrently
under strict <= 20 GB total GPU VRAM budget):
  Channel 1 (8 jobs): only_MLSD x [BUSI, DDTI, TN3K, BUSI-WHU] x [10%, 20%]
  Channel 2 (8 jobs): only_CFAF x [BUSI, DDTI, TN3K, BUSI-WHU] x [10%, 20%]
  Channel 3 (8 jobs): only_FSPC x [BUSI, DDTI, TN3K, BUSI-WHU] x [10%, 20%]

Usage:
  python 基线/dispatch_bcp_create_queue.py --dry-run
  setsid nohup /home/zyf/anaconda3/envs/mamba/bin/python -u 基线/dispatch_bcp_create_queue.py \
      >> 基线/dispatch_bcp_create_queue.log 2>&1 < /dev/null &
"""

import argparse
import json
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
PY = "/home/zyf/anaconda3/envs/mamba/bin/python"
STATUS_PATH = BASE_DIR / "bcp_create_queue_status.json"

BUDGET_MB = 20000
STARTUP_COOLDOWN_SEC = 35
POLL_SEC = 15

DATASETS = ("BUSI", "DDTI", "TN3K", "BUSI-WHU")
RATIOS = ("10", "20")

CHANNELS = {
    1: "only_MLSD",
    2: "only_CFAF",
    3: "only_FSPC",
}

EST_MB = {
    "only_MLSD": 4500,
    "only_CFAF": 3800,
    "only_FSPC": 3800,
}


def build_channel_queues(selected_channels):
    queues = {}
    for ch in selected_channels:
        m = CHANNELS[ch]
        queues[ch] = [(m, ds, r) for ds in DATASETS for r in RATIOS]
    return queues


def result_dir(method, dataset, ratio, tag):
    return BASE_DIR / method / "result" / dataset / f"{ratio}pct" / "seed1337" / tag


def is_done(out_dir):
    return (
        (out_dir / ".done").is_file()
        and (out_dir / "test_metrics.json").is_file()
        and (out_dir / "run_summary.json").is_file()
    )


def clean_partial_dir(out_dir):
    if not out_dir.exists():
        return
    for fn in (
        "train.log", "nohup.out", "config.json", "test_metrics.json",
        "training_curve.csv", "training_curve.png", "run_summary.json", ".done", ".fail",
    ):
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


def build_command(method, dataset, ratio, tag):
    return [
        PY, str(BASE_DIR / method / "run.py"),
        "--dataset", dataset,
        "--ratio", ratio,
        "--pre_iters", "10000",
        "--iters", "30000",
        "--batch", "24",
        "--labeled_bs", "12",
        "--lr", "0.01",
        "--seed", "1337",
        "--tag", tag,
    ]


def gpu_used_mb():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return max(int(line.strip()) for line in out.strip().splitlines() if line.strip())


def pid_tree_vram_mb(root_pid):
    pids = {root_pid}
    try:
        children = subprocess.check_output(["ps", "-eo", "pid,ppid"], text=True).splitlines()[1:]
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
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in pids:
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
    ap.add_argument("--channels", nargs="+", type=int, choices=[1, 2, 3], default=[1, 2, 3])
    ap.add_argument("--tag", default="seedfix-r1")
    ap.add_argument("--budget", type=int, default=BUDGET_MB)
    args = ap.parse_args()

    queues = build_channel_queues(args.channels)
    total_jobs = sum(len(q) for q in queues.values())
    print(f"BCP-create 3-channel queue: {total_jobs} jobs across channels {args.channels}, budget={args.budget} MB, tag={args.tag}", flush=True)

    if args.dry_run:
        idx = 0
        for ch in args.channels:
            for m, ds, r in queues[ch]:
                idx += 1
                out = result_dir(m, ds, r, args.tag)
                done = is_done(out)
                cmd = " ".join(build_command(m, ds, r, args.tag))
                print(f"  [{idx:02d}/CH{ch}] {'SKIP(done)' if done else 'RUN ':9s} est={EST_MB[m]:4d}MB | {m:10s} {ds:8s} {r}% | {cmd}")
        return

    status = {
        "budget_mb": args.budget,
        "channels": args.channels,
        "tag": args.tag,
        "total_jobs": total_jobs,
        "completed": [],
        "skipped": [],
        "failed": [],
        "running": [],
        "pending_count": total_jobs,
    }
    write_status(status)

    active = {}  # ch -> info dict
    last_launch_ts = 0.0

    while any(queues.values()) or active:
        # 1. Poll active channels
        finished_chs = []
        for ch, info in list(active.items()):
            vram = pid_tree_vram_mb(info["proc"].pid)
            if vram > info["peak_vram_mb"]:
                info["peak_vram_mb"] = vram
            rc = info["proc"].poll()
            if rc is not None:
                finished_chs.append((ch, rc))

        for ch, rc in finished_chs:
            info = active.pop(ch)
            info["log_fh"].close()
            elapsed = time.time() - info["start_ts"]
            m, ds, r, out = info["method"], info["dataset"], info["ratio"], info["out_dir"]
            print(f"[CH{ch}] FINISHED {m} {ds} {r}% rc={rc} elapsed={elapsed/3600:.2f}h peak_vram={info['peak_vram_mb']:.0f}MB", flush=True)
            if rc == 0 and is_done(out):
                status["completed"].append({
                    "channel": ch, "method": m, "dataset": ds, "ratio": r,
                    "elapsed_sec": round(elapsed, 1),
                    "peak_vram_mb": round(info["peak_vram_mb"], 1),
                })
                print(f"[CH{ch}] DONE {m} {ds} {r}%", flush=True)
            else:
                reason = f"rc={rc}" if rc != 0 else "missing outputs (.done/test_metrics/run_summary)"
                (out / ".fail").write_text(reason + "\n", encoding="utf-8")
                status["failed"].append({
                    "channel": ch, "method": m, "dataset": ds, "ratio": r,
                    "reason": reason,
                })
                print(f"[CH{ch}] FAILED {m} {ds} {r}% ({reason})", flush=True)

        # 2. Advance each idle channel past already-done jobs & try launching 1 job per idle channel
        for ch in args.channels:
            if ch in active:
                continue
            q = queues[ch]
            while q:
                m, ds, r = q[0]
                out = result_dir(m, ds, r, args.tag)
                if is_done(out):
                    print(f"[CH{ch}] SKIP DONE {m} {ds} {r}%", flush=True)
                    status["skipped"].append({"channel": ch, "method": m, "dataset": ds, "ratio": r})
                    q.pop(0)
                    continue
                break

            if not q:
                continue

            m, ds, r = q[0]
            est = EST_MB[m]
            reserved = sum(v["est_mb"] for v in active.values())
            real_used = gpu_used_mb()
            cooldown_ok = (not active) or ((time.time() - last_launch_ts) >= STARTUP_COOLDOWN_SEC)
            if cooldown_ok and (reserved + est <= args.budget) and (real_used + est <= args.budget):
                q.pop(0)
                out = result_dir(m, ds, r, args.tag)
                clean_partial_dir(out)
                out.mkdir(parents=True, exist_ok=True)
                cmd = build_command(m, ds, r, args.tag)
                log_fh = (out / "nohup.out").open("w", encoding="utf-8")
                proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log_fh, stderr=subprocess.STDOUT)
                last_launch_ts = time.time()
                active[ch] = {
                    "channel": ch, "method": m, "dataset": ds, "ratio": r,
                    "est_mb": est, "proc": proc, "log_fh": log_fh,
                    "out_dir": out, "start_ts": last_launch_ts,
                    "peak_vram_mb": 0.0,
                }
                print(
                    f"[CH{ch}] LAUNCH pid={proc.pid} {m} {ds} {r}% | est={est}MB, "
                    f"reserved_now={reserved + est}MB, gpu_used_before={real_used}MB",
                    flush=True,
                )

        # 3. Persist status JSON
        status["running"] = [
            {
                "channel": v["channel"],
                "method": v["method"],
                "dataset": v["dataset"],
                "ratio": v["ratio"],
                "pid": v["proc"].pid,
                "est_mb": v["est_mb"],
                "peak_vram_mb": round(v["peak_vram_mb"], 1),
                "elapsed_min": round((time.time() - v["start_ts"]) / 60.0, 1),
            }
            for _, v in sorted(active.items())
        ]
        status["pending_count"] = sum(len(q) for q in queues.values())
        write_status(status)

        if any(queues.values()) or active:
            time.sleep(POLL_SEC)

    print("\n=== ALL 3 CHANNELS FINISHED ===", flush=True)
    print(f"completed={len(status['completed'])}, skipped={len(status['skipped'])}, failed={len(status['failed'])}", flush=True)


if __name__ == "__main__":
    main()
