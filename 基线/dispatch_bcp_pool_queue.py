#!/usr/bin/env python3
"""Five-channel dynamic candidate-pool queue dispatcher with Validation-Dice dataset-aware Circuit-Breaker (BUSI/DDTI -1.50%, TN3K/BUSI-WHU -1.00%).

Key guarantees:
  1. NO TEST-SET LEAKAGE: early elimination uses strictly same-protocol Validation Dice
     (`val_dice` vs `/home/zyf/Desktop/第二方向/基线/bcp_val_baseline.json`), NEVER `test_dice`.
  2. SINGLETON & ARTIFACT SAFETY: acquires exclusive `fcntl.flock` lock; refuses to clean/relaunch
     any cell whose process is already active or whose `train.log`/`nohup.out` was modified within 300s.
  3. FAIL-CLOSED GPU TELEMETRY: if `nvidia-smi` fails or times out, returns `None` and waits
     rather than launching blindly.
  4. STRICT PASSING CRITERION: a method enters `passed_methods` ONLY when all 8/8 cells are done,
     0 cells failed, 0 cells need review, and no cell dropped > drop_threshold below BCP val Dice.
"""

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
PY = "/home/zyf/anaconda3/envs/mamba/bin/python"
STATUS_PATH = BASE_DIR / "bcp_pool_queue_status.json"
LOCK_PATH = BASE_DIR / "dispatch_bcp_pool_queue.lock"
VAL_BASE_PATH = BASE_DIR / "bcp_val_baseline.json"

BUDGET_MB = 20000
STARTUP_COOLDOWN_SEC = 35
POLL_SEC = 15
ACTIVE_LOG_GUARD_SEC = 300

DATASETS = ("BUSI", "DDTI", "TN3K", "BUSI-WHU")
RATIOS = ("10", "20")
DEFAULT_DATASET_DROP_THRESHOLDS = {"BUSI": 1.50, "DDTI": 1.50, "TN3K": 1.00, "BUSI-WHU": 1.00}


def drop_threshold_for(dataset: str, threshold_map: dict) -> float:
    return float(threshold_map.get(dataset, 1.00))

# Ordered candidate pool: CH1=#1 ConfMixSup, CH2=SpatialStrong Control, CH3=#4 WSP_Dual, next=#2 HIP_BCP...
DEFAULT_POOL = [
    "only_ConfMixSup",
    "ctrl_SpatialStrong",
    "only_WSP_Dual",
    "only_HIP_BCP",
    "only_UMS_BCP",
    "only_DACR_Head",
    "only_FeatDrop",
    "only_WFD_Skip",
    "only_DualStrong",
    "only_DC_UNet",
]

EST_MB = {
    "only_ConfMixSup": 3000,
    "ctrl_SpatialStrong": 3000,
    "only_WSP_Dual": 3100,
    "only_HIP_BCP": 3000,
    "only_UMS_BCP": 3000,
    "only_DACR_Head": 3400,
    "only_FeatDrop": 3500,
    "only_WFD_Skip": 3400,
    "only_DualStrong": 4200,
    "only_DC_UNet": 4200,
}


def _fmt_delta(v):
    if isinstance(v, (int, float)):
        return f"{v:+.2f}%"
    return "N/A"


def result_dir(method: str, dataset: str, ratio: str, tag: str) -> Path:
    return BASE_DIR / method / "result" / dataset / f"{ratio}pct" / "seed1337" / tag


def is_done(out_dir: Path) -> bool:
    return (
        (out_dir / ".done").is_file()
        and (out_dir / "test_metrics.json").is_file()
        and (out_dir / "run_summary.json").is_file()
    )


def load_bcp_val_dice_pct(dataset: str, ratio: str):
    try:
        tbl = json.loads(VAL_BASE_PATH.read_text(encoding="utf-8"))
        v = tbl.get(dataset, {}).get(str(ratio), {}).get("val_dice_pct")
        return round(float(v), 2) if v is not None else None
    except Exception:
        return None


def load_method_val_dice_pct(out_dir: Path):
    for fn in ("run_summary.json", "test_metrics.json"):
        p = out_dir / fn
        if not p.is_file():
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            v = d.get("val_dice")
            if v is not None:
                vf = float(v)
                return round(vf * 100.0 if vf <= 1.0 else vf, 2)
        except Exception:
            pass
    return None


def evaluate_val_circuit_breaker(method: str, tag: str, threshold_map: dict):
    """Validation-only circuit breaker (zero test-set leakage!)."""
    deltas = []
    missing = []
    worst = None
    for ds in DATASETS:
        thr = drop_threshold_for(ds, threshold_map)
        for r in RATIOS:
            od = result_dir(method, ds, r, tag)
            if not is_done(od):
                continue
            mv = load_method_val_dice_pct(od)
            bv = load_bcp_val_dice_pct(ds, r)
            if mv is None or bv is None:
                missing.append({"dataset": ds, "ratio": r, "method_val": mv, "bcp_val": bv})
                continue
            delta = round(mv - bv, 2)
            drop = round(bv - mv, 2)
            rec = {
                "dataset": ds,
                "ratio": r,
                "method_val_dice": mv,
                "bcp_val_dice": bv,
                "delta_val_vs_bcp": delta,
                "drop_val_vs_bcp": drop,
                "threshold_pct": thr,
            }
            deltas.append(rec)
            if worst is None or delta < worst["delta_val_vs_bcp"]:
                worst = rec
            if drop > thr + 1e-9:
                return {
                    "eliminated": True,
                    "completed_cells": len(deltas),
                    "missing_cells": missing,
                    "trigger": rec,
                    "reason": (
                        f"[Val熔断] {ds} {r}%: val={mv:.2f}% vs BCP val={bv:.2f}% "
                        f"(Δval={delta:+.2f}%, 低于基线 {drop:.2f}% > {thr:.2f}%)"
                    ),
                }

    mean_delta = round(sum(x["delta_val_vs_bcp"] for x in deltas) / len(deltas), 2) if deltas else None
    return {
        "eliminated": False,
        "completed_cells": len(deltas),
        "missing_cells": missing,
        "worst": worst,
        "mean_delta_val": mean_delta,
        "reason": None,
    }


def find_external_cell(method: str, dataset: str, ratio: str, out_dir: Path):
    """Detect an actively running external process or fresh log for (method, dataset, ratio)."""
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,cmd"], text=True, timeout=10)
        key_run = f"基线/{method}/run.py"
        ds_pat = re.compile(rf"--dataset\s+{re.escape(dataset)}(?:\s|$)")
        r_pat = re.compile(rf"--ratio\s+{re.escape(ratio)}(?:\s|$)")
        for line in out.splitlines()[1:]:
            s = line.strip()
            if not s:
                continue
            parts = s.split(None, 1)
            if len(parts) < 2:
                continue
            pid_s, cmd = parts
            if key_run in cmd and ds_pat.search(cmd) and r_pat.search(cmd):
                return int(pid_s), True
    except Exception:
        pass
    for fn in ("train.log", "nohup.out"):
        p = out_dir / fn
        if p.is_file() and (time.time() - p.stat().st_mtime) < ACTIVE_LOG_GUARD_SEC:
            return None, True
    return None, False


def is_cell_running_externally(method: str, dataset: str, ratio: str, out_dir: Path) -> bool:
    return find_external_cell(method, dataset, ratio, out_dir)[1]


def clean_partial_dir(out_dir: Path):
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


def build_command(method: str, dataset: str, ratio: str, tag: str):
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
    """Fail-closed GPU memory query: returns None on any nvidia-smi failure so dispatcher waits."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=15,
        )
        vals = [int(line.strip()) for line in out.strip().splitlines() if line.strip()]
        return max(vals) if vals else None
    except Exception as e:
        print(f"[WARN] nvidia-smi query failed ({e}); holding new launches until telemetry recovers.", flush=True)
        return None


def pid_tree_vram_mb(root_pid: int) -> float:
    pids = {root_pid}
    try:
        children = subprocess.check_output(["ps", "-eo", "pid,ppid"], text=True, timeout=10).splitlines()[1:]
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
            timeout=15,
        )
        for line in apps.strip().splitlines():
            if not line.strip():
                continue
            p_s, m_s = [x.strip() for x in line.split(",")[:2]]
            if int(p_s) in pids:
                total += float(m_s)
    except Exception:
        pass
    return total


def acquire_singleton_lock():
    f = open(LOCK_PATH, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        f.write(f"{os.getpid()}\n")
        f.flush()
        return f
    except OSError:
        print(f"[ERROR] Another dispatch_bcp_pool_queue.py instance holds {LOCK_PATH}; exiting.", file=sys.stderr)
        sys.exit(1)


def write_status(status: dict):
    status["updated_at"] = datetime.now(timezone.utc).isoformat()
    tmp = STATUS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(STATUS_PATH)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=DEFAULT_POOL, help="Ordered candidate innovation sandboxes")
    ap.add_argument("--num_channels", type=int, default=5)
    ap.add_argument("--budget", type=int, default=BUDGET_MB)
    ap.add_argument("--small_val_threshold", type=float, default=1.50, help="Eliminate small-val datasets (BUSI/DDTI) if drop > threshold")
    ap.add_argument("--large_val_threshold", type=float, default=1.00, help="Eliminate large-val datasets (TN3K/BUSI-WHU) if drop > threshold")
    ap.add_argument("--drop_threshold", type=float, default=None, help="Optional uniform override for all datasets")
    ap.add_argument("--tag", default="seedfix-r1")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not VAL_BASE_PATH.is_file():
        print(f"[ERROR] Missing BCP validation baseline file: {VAL_BASE_PATH}", file=sys.stderr)
        sys.exit(1)

    threshold_map = {
        ds: (float(args.drop_threshold) if args.drop_threshold is not None else (
            float(args.small_val_threshold) if ds in ("BUSI", "DDTI") else float(args.large_val_threshold)
        ))
        for ds in DATASETS
    }

    method_queues = {m: [(ds, r) for ds in DATASETS for r in RATIOS] for m in args.methods}

    if args.dry_run:
        print(f"=== DRY-RUN (Val-Dice Circuit-Breaker): {len(args.methods)} sandboxes x 8 cells = {len(args.methods)*8} max jobs ===")
        print(
            f"Channels={args.num_channels}, Budget={args.budget}MB, "
            f"ValDropThreshold: BUSI/DDTI=-{threshold_map['BUSI']:.2f}% | TN3K/BUSI-WHU=-{threshold_map['TN3K']:.2f}% vs BCP val"
        )
        for idx, m in enumerate(args.methods, 1):
            cb = evaluate_val_circuit_breaker(m, args.tag, threshold_map)
            done_n = sum(1 for ds, r in method_queues[m] if is_done(result_dir(m, ds, r, args.tag)))
            print(f"  [{idx:2d}] {m:20s} | est={EST_MB.get(m, 4000)}MB | done={done_n}/8 | eliminated={cb['eliminated']} ({cb['reason'] or 'active'})")
        return

    _lock = acquire_singleton_lock()

    status = {
        "mode": "pool_val_circuit_breaker",
        "gate_metric": "val_dice_only_no_test_leakage",
        "budget_mb": args.budget,
        "drop_threshold_pct": threshold_map["TN3K"],
        "drop_thresholds_pct": threshold_map,
        "drop_threshold_rule": f"BUSI/DDTI > {threshold_map['BUSI']:.2f}% | TN3K/BUSI-WHU > {threshold_map['TN3K']:.2f}%",
        "channels": list(range(1, args.num_channels + 1)),
        "tag": args.tag,
        "candidate_pool": list(args.methods),
        "total_jobs": len(args.methods) * 8,
        "completed": [],
        "skipped": [],
        "failed": [],
        "needs_review": [],
        "cancelled_by_threshold": [],
        "eliminated_methods": {},
        "passed_methods": {},
        "incomplete_methods": {},
        "running": [],
        "pending_count": 0,
    }

    unassigned_pool = list(args.methods)
    channel_method = {ch: None for ch in range(1, args.num_channels + 1)}
    failed_by_method = {m: 0 for m in args.methods}
    active = {}
    external_active = {}
    last_launch_ts = 0.0

    def cancel_remaining_for_method(m: str, cb_info: dict, ch_tag: str = "POOL"):
        status["eliminated_methods"][m] = cb_info
        rem = method_queues.get(m, [])
        while rem:
            ds, r = rem.pop(0)
            od = result_dir(m, ds, r, args.tag)
            if is_done(od):
                status["skipped"].append({"method": m, "dataset": ds, "ratio": r})
            else:
                status["cancelled_by_threshold"].append({
                    "method": m,
                    "dataset": ds,
                    "ratio": r,
                    "trigger": cb_info["reason"],
                })
        print(f"[{ch_tag}] CIRCUIT-BREAKER ELIMINATED {m}: {cb_info['reason']} | cancelled remaining cells.", flush=True)

    # Pre-scan existing results
    for m in list(unassigned_pool):
        cb = evaluate_val_circuit_breaker(m, args.tag, threshold_map)
        if cb["eliminated"]:
            cancel_remaining_for_method(m, cb, "INIT")
            unassigned_pool.remove(m)

    while True:
        # 1. Poll active jobs
        for ch, info in list(active.items()):
            proc = info["proc"]
            vram = pid_tree_vram_mb(proc.pid)
            if vram > info["peak_vram_mb"]:
                info["peak_vram_mb"] = vram
            ret = proc.poll()
            if ret is None:
                continue

            info["log_fh"].close()
            elapsed = round(time.time() - info["start_ts"], 1)
            m, ds, r, out = info["method"], info["dataset"], info["ratio"], info["out_dir"]
            del active[ch]

            if ret == 0 and is_done(out):
                mv = load_method_val_dice_pct(out)
                bv = load_bcp_val_dice_pct(ds, r)
                delta = round(mv - bv, 2) if (mv is not None and bv is not None) else None
                rec = {
                    "channel": ch, "method": m, "dataset": ds, "ratio": r,
                    "elapsed_sec": elapsed, "peak_vram_mb": round(info["peak_vram_mb"], 1),
                    "val_dice": mv, "bcp_val_dice": bv, "delta_val_vs_bcp": delta,
                }
                status["completed"].append(rec)
                if delta is None:
                    status["needs_review"].append({**rec, "reason": "missing val_dice or bcp_val_dice"})
                print(
                    f"[CH{ch}] DONE {m} {ds} {r}% in {elapsed/60:.1f}m | "
                    f"val={mv}% vs BCP val={bv}% (Δval={_fmt_delta(delta)})",
                    flush=True,
                )
                cb = evaluate_val_circuit_breaker(m, args.tag, threshold_map)
                if cb["eliminated"]:
                    cancel_remaining_for_method(m, cb, f"CH{ch}")
                    channel_method[ch] = None
            else:
                failed_by_method[m] = failed_by_method.get(m, 0) + 1
                (out / ".fail").write_text(f"exit_code={ret}\n", encoding="utf-8")
                status["failed"].append({
                    "channel": ch, "method": m, "dataset": ds, "ratio": r,
                    "exit_code": ret, "elapsed_sec": elapsed,
                })
                print(f"[CH{ch}] FAIL {m} {ds} {r}% (exit={ret})", flush=True)

        # 1b. Poll adopted external jobs
        for ch, info in list(external_active.items()):
            m, ds, r, out = info["method"], info["dataset"], info["ratio"], info["out_dir"]
            if info["pid"] is not None:
                vram = pid_tree_vram_mb(info["pid"])
                if vram > info["peak_vram_mb"]:
                    info["peak_vram_mb"] = vram
            if is_done(out):
                elapsed = round(time.time() - info["start_ts"], 1)
                del external_active[ch]
                mv = load_method_val_dice_pct(out)
                bv = load_bcp_val_dice_pct(ds, r)
                delta = round(mv - bv, 2) if (mv is not None and bv is not None) else None
                rec = {
                    "channel": ch, "method": m, "dataset": ds, "ratio": r,
                    "elapsed_sec": elapsed, "peak_vram_mb": round(info["peak_vram_mb"], 1),
                    "val_dice": mv, "bcp_val_dice": bv, "delta_val_vs_bcp": delta,
                    "attached": True,
                }
                status["completed"].append(rec)
                if delta is None:
                    status["needs_review"].append({**rec, "reason": "missing val_dice or bcp_val_dice"})
                print(
                    f"[CH{ch}] DONE (attached) {m} {ds} {r}% | "
                    f"val={mv}% vs BCP val={bv}% (Δval={_fmt_delta(delta)})",
                    flush=True,
                )
                cb = evaluate_val_circuit_breaker(m, args.tag, threshold_map)
                if cb["eliminated"]:
                    cancel_remaining_for_method(m, cb, f"CH{ch}")
                    channel_method[ch] = None
            else:
                new_pid, still_running = find_external_cell(m, ds, r, out)
                if not still_running:
                    elapsed = round(time.time() - info["start_ts"], 1)
                    del external_active[ch]
                    failed_by_method[m] = failed_by_method.get(m, 0) + 1
                    if not (out / ".fail").is_file():
                        (out / ".fail").write_text("attached_external_exited_without_done\n", encoding="utf-8")
                    status["failed"].append({
                        "channel": ch, "method": m, "dataset": ds, "ratio": r,
                        "exit_code": None, "elapsed_sec": elapsed,
                        "reason": "attached_external_exited_without_done",
                    })
                    print(f"[CH{ch}] FAIL (attached) {m} {ds} {r}%", flush=True)
                elif info["pid"] is None and new_pid is not None:
                    info["pid"] = new_pid

        # 2. Assign free channels & launch next jobs
        for ch in range(1, args.num_channels + 1):
            if ch in active or ch in external_active:
                continue

            while True:
                cur_m = channel_method[ch]
                if cur_m is None:
                    if not unassigned_pool:
                        break
                    cur_m = unassigned_pool.pop(0)
                    channel_method[ch] = cur_m
                    print(f"[CH{ch}] ASSIGNED candidate: {cur_m}", flush=True)

                q = method_queues[cur_m]
                while q and is_done(result_dir(cur_m, q[0][0], q[0][1], args.tag)):
                    ds0, r0 = q.pop(0)
                    status["skipped"].append({"channel": ch, "method": cur_m, "dataset": ds0, "ratio": r0})

                cb = evaluate_val_circuit_breaker(cur_m, args.tag, threshold_map)
                if cb["eliminated"]:
                    cancel_remaining_for_method(cur_m, cb, f"CH{ch}")
                    channel_method[ch] = None
                    continue

                if not q:
                    all_done = all(is_done(result_dir(cur_m, d2, r2, args.tag)) for d2 in DATASETS for r2 in RATIOS)
                    if all_done and failed_by_method.get(cur_m, 0) == 0 and not cb["missing_cells"]:
                        status["passed_methods"][cur_m] = {
                            "mean_delta_val": cb["mean_delta_val"],
                            "worst": cb["worst"],
                        }
                        print(f"[CH{ch}] PASSED ALL 8/8 CELLS {cur_m} (mean Δval={_fmt_delta(cb['mean_delta_val'])})", flush=True)
                    else:
                        status["incomplete_methods"][cur_m] = {
                            "failed_count": failed_by_method.get(cur_m, 0),
                            "missing_cells": cb["missing_cells"],
                            "completed_cells": cb["completed_cells"],
                        }
                        print(f"[CH{ch}] INCOMPLETE {cur_m} (done={cb['completed_cells']}/8, failed={failed_by_method.get(cur_m, 0)})", flush=True)
                    channel_method[ch] = None
                    continue
                break

            cur_m = channel_method[ch]
            if cur_m is None or not method_queues[cur_m]:
                continue

            ds, r = method_queues[cur_m][0]
            out = result_dir(cur_m, ds, r, args.tag)
            ext_pid, ext_running = find_external_cell(cur_m, ds, r, out)
            if ext_running:
                method_queues[cur_m].pop(0)
                est = EST_MB.get(cur_m, 4000)
                start_ts = time.time()
                for fn in ("config.json", "nohup.out", "train.log"):
                    fp = out / fn
                    if fp.is_file():
                        start_ts = min(start_ts, fp.stat().st_mtime)
                vram_now = pid_tree_vram_mb(ext_pid) if ext_pid is not None else 0.0
                external_active[ch] = {
                    "channel": ch, "method": cur_m, "dataset": ds, "ratio": r,
                    "est_mb": est, "pid": ext_pid, "out_dir": out,
                    "start_ts": start_ts, "peak_vram_mb": vram_now,
                }
                print(f"[CH{ch}] ATTACHED external pid={ext_pid} {cur_m} {ds} {r}% | est={est}MB", flush=True)
                continue

            est = EST_MB.get(cur_m, 4000)
            reserved = sum(v["est_mb"] for v in active.values()) + sum(v["est_mb"] for v in external_active.values())
            real_used = gpu_used_mb()
            if real_used is None:
                continue

            cooldown_ok = (not active and not external_active) or ((time.time() - last_launch_ts) >= STARTUP_COOLDOWN_SEC)
            if cooldown_ok and (reserved + est <= args.budget) and (real_used + est <= args.budget):
                method_queues[cur_m].pop(0)
                clean_partial_dir(out)
                out.mkdir(parents=True, exist_ok=True)
                cmd = build_command(cur_m, ds, r, args.tag)
                log_fh = (out / "nohup.out").open("w", encoding="utf-8")
                proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log_fh, stderr=subprocess.STDOUT)
                last_launch_ts = time.time()
                active[ch] = {
                    "channel": ch, "method": cur_m, "dataset": ds, "ratio": r,
                    "est_mb": est, "proc": proc, "log_fh": log_fh,
                    "out_dir": out, "start_ts": last_launch_ts,
                    "peak_vram_mb": 0.0,
                }
                print(
                    f"[CH{ch}] LAUNCH pid={proc.pid} {cur_m} {ds} {r}% | est={est}MB, "
                    f"reserved_now={reserved + est}MB, gpu_used_before={real_used}MB",
                    flush=True,
                )

        # 3. Persist status JSON
        merged_running = []
        for ch_k, v in sorted({**active, **external_active}.items()):
            merged_running.append({
                "channel": v["channel"],
                "method": v["method"],
                "dataset": v["dataset"],
                "ratio": v["ratio"],
                "pid": v["proc"].pid if "proc" in v else v.get("pid"),
                "est_mb": v["est_mb"],
                "peak_vram_mb": round(v["peak_vram_mb"], 1),
                "elapsed_min": round((time.time() - v["start_ts"]) / 60.0, 1),
                "attached": ("proc" not in v),
            })
        status["running"] = merged_running
        pending_active = sum(len(method_queues[m]) for m in channel_method.values() if m is not None)
        pending_pool = sum(len(method_queues[m]) for m in unassigned_pool)
        status["pending_count"] = pending_active + pending_pool
        write_status(status)

        if active or external_active or any(channel_method.values()) or unassigned_pool:
            time.sleep(POLL_SEC)
        else:
            break

    print("\n=== CANDIDATE POOL QUEUE FINISHED ===", flush=True)
    print(
        f"completed={len(status['completed'])}, skipped={len(status['skipped'])}, "
        f"cancelled_by_threshold={len(status['cancelled_by_threshold'])}, failed={len(status['failed'])}, "
        f"needs_review={len(status['needs_review'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
