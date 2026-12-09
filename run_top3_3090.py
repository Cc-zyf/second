#!/usr/bin/env python3
"""RTX 3090 4-channel resume-safe 24-cell queue for 3rd-innovation finalists with Validation-Dice Circuit-Breaker.

Strict zero test-set leakage:
  - Circuit-breaker inspects ONLY `val_dice` of completed `.done` cells against `combo_val_baseline.json`
    (`combo_DualStrong_DACR` same-protocol 8-cell Validation Dice).
  - Dataset-aware anti-false-prune drop thresholds:
      BUSI / DDTI (small val 63-64 imgs): drop > 1.50% -> prune method
      TN3K / BUSI-WHU (large val 139-576 imgs): drop > 1.00% -> prune method
  - When a method is pruned:
      1. All remaining queued cells of that method are skipped ([PRUNE-SKIP]).
      2. Any currently running sibling cells of that method are gracefully terminated ([PRUNE-STOP]) to free GPU immediately.
"""

import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
TAG = "seedfix-r1"
EST_MB = 4600
MAX_CONC = 4
BUDGET_MB = 21500
STAGGER_SEC = 25
FALLBACK_PY = "/home/zyf/anaconda3/envs/ssl_legacy_20261126/bin/python"
LOCK_PATH = BASE / "run_top3_3090.lock"
STATUS_PATH = BASE / "run_top3_3090_status.json"
BASELINE_PATH = BASE / "combo_val_baseline.json"

DROP_THRESHOLDS = {
    "BUSI": 1.50,
    "DDTI": 1.50,
    "TN3K": 1.00,
    "BUSI-WHU": 1.00,
}

CANDIDATES = ["combo_SDM_Rect", "combo_StripCtx_Bot", "combo_FreqAmp_Mix"]
TZ = timezone(timedelta(hours=8))


def now_str() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %z")


def pick_python() -> str:
    try:
        import torch  # noqa: F401
        return sys.executable
    except Exception:
        return FALLBACK_PY


def acquire_lock():
    f = open(LOCK_PATH, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        f.write(f"{os.getpid()}\n")
        f.flush()
        return f
    except OSError:
        print("Another run_top3_3090.py instance is already running; exiting.", file=sys.stderr, flush=True)
        sys.exit(1)


def gpu_used_mb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
        vals = [int(x.strip()) for x in out.strip().splitlines() if x.strip()]
        return max(vals) if vals else None
    except Exception:
        return None


def gpu_compute_proc_count(active_fallback: int) -> int:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if res.returncode == 0:
            pids = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
            return len(pids)
    except Exception:
        pass
    return active_fallback


def out_dir(m: str, ds: str, r: str) -> Path:
    return BASE / m / "result" / ds / f"{r}pct" / "seed1337" / TAG


def is_done(p: Path) -> bool:
    return (p / ".done").is_file() and (p / "test_metrics.json").is_file() and (p / "run_summary.json").is_file()


def evaluate_val_circuit_breaker(method: str, val_baseline: dict):
    """Validation-only circuit-breaker (NEVER reads test_dice!). Returns (pruned: bool, reason: str, details: list)."""
    details = []
    for ds in ("BUSI", "DDTI", "TN3K", "BUSI-WHU"):
        for r in ("10", "20"):
            od = out_dir(method, ds, r)
            if not is_done(od):
                continue
            try:
                tm = json.loads((od / "test_metrics.json").read_text(encoding="utf-8"))
                vd = tm.get("val_dice")
                if vd is None:
                    continue
                v_pct = float(vd) * 100.0 if float(vd) <= 1.0 else float(vd)
            except Exception:
                continue
            b_pct = float(val_baseline[ds][r])
            drop = b_pct - v_pct
            thr = float(DROP_THRESHOLDS[ds])
            details.append({"dataset": ds, "ratio": r, "val_pct": round(v_pct, 2), "base_val_pct": round(b_pct, 2), "delta": round(v_pct - b_pct, 2)})
            if drop > thr:
                reason = f"{ds} {r}%: val={v_pct:.2f}% vs combo_DualStrong_DACR={b_pct:.2f}% (drop {drop:.2f}% > {thr:.2f}%)"
                return True, reason, details
    return False, "", details


def write_status(active, pending, completed, failed, pruned_methods, val_baseline):
    per_method = {}
    for m in CANDIDATES:
        p_flag, p_reason, dets = evaluate_val_circuit_breaker(m, val_baseline)
        per_method[m] = {
            "completed_cells": len(dets),
            "pruned": m in pruned_methods or p_flag,
            "prune_reason": pruned_methods.get(m, p_reason),
            "val_details": dets,
        }
    payload = {
        "updated_at": now_str(),
        "mode": "top3_24cell_val_circuit_breaker",
        "baseline": "combo_DualStrong_DACR",
        "drop_thresholds_pct": DROP_THRESHOLDS,
        "max_concurrent": MAX_CONC,
        "budget_mb": BUDGET_MB,
        "gpu_used_mb": gpu_used_mb(),
        "active": [
            {"method": a["m"], "dataset": a["ds"], "ratio": a["r"], "pid": a["proc"].pid, "elapsed_min": round((time.time() - a["t0"]) / 60.0, 1)}
            for a in active
        ],
        "pending_count": len(pending),
        "pending": [{"method": m, "dataset": ds, "ratio": r} for m, ds, r in pending],
        "completed_count": len(completed),
        "failed": failed,
        "pruned_methods": pruned_methods,
        "per_method": per_method,
    }
    tmp = STATUS_PATH.with_name(STATUS_PATH.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, STATUS_PATH)


def build_24_jobs():
    # First 4 = Colab-resumed checkpoints (10k-14k) so they finish earliest
    jobs = [
        ("combo_SDM_Rect",     "BUSI", "10"),
        ("combo_SDM_Rect",     "DDTI", "10"),
        ("combo_StripCtx_Bot", "BUSI", "10"),
        ("combo_FreqAmp_Mix",  "BUSI", "10"),
        ("combo_StripCtx_Bot", "DDTI", "10"),
        ("combo_FreqAmp_Mix",  "DDTI", "10"),
    ]
    for ds, r in (("BUSI", "20"), ("DDTI", "20"), ("TN3K", "10"), ("TN3K", "20"), ("BUSI-WHU", "10"), ("BUSI-WHU", "20")):
        for m in CANDIDATES:
            jobs.append((m, ds, r))
    assert len(jobs) == 24
    return jobs


def main():
    _lock = acquire_lock()
    val_baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    py_bin = pick_python()

    all_jobs = build_24_jobs()
    pruned_methods = {}
    completed = []
    failed = []

    # Check initial circuit-breaker state for any already-completed cells
    for m in CANDIDATES:
        pruned, reason, _ = evaluate_val_circuit_breaker(m, val_baseline)
        if pruned:
            pruned_methods[m] = reason
            print(f"[PRUNE-INIT] {m} already tripped Val circuit-breaker: {reason}", flush=True)

    pending = []
    for m, ds, r in all_jobs:
        od = out_dir(m, ds, r)
        if is_done(od):
            completed.append((m, ds, r))
            print(f"[SKIP] already done: {m} {ds} {r}%", flush=True)
        elif m in pruned_methods:
            print(f"[PRUNE-SKIP] {m} {ds} {r}% ({pruned_methods[m]})", flush=True)
        else:
            pending.append((m, ds, r))

    print(
        f"=== TOP-3 24-CELL VAL-CIRCUIT-BREAKER QUEUE ({py_bin}): {len(pending)} pending, {len(completed)} done, "
        f"max_concurrent={MAX_CONC}, budget={BUDGET_MB}MB, thresholds={DROP_THRESHOLDS} ===",
        flush=True,
    )

    active = []
    last_launch = 0.0
    write_status(active, pending, completed, failed, pruned_methods, val_baseline)

    def apply_prune(method: str, reason: str):
        nonlocal pending, active
        if method not in pruned_methods:
            pruned_methods[method] = reason
            print(f"[CIRCUIT-BREAKER PRUNE] {method} eliminated -> {reason}", flush=True)
        # 1. Remove remaining pending jobs for pruned method
        kept_pending = []
        for pm, pds, pr in pending:
            if pm == method:
                print(f"[PRUNE-SKIP] canceled queued job: {pm} {pds} {pr}%", flush=True)
            else:
                kept_pending.append((pm, pds, pr))
        pending = kept_pending
        # 2. Gracefully stop any active sibling jobs of pruned method
        kept_active = []
        for item in active:
            if item["m"] == method:
                print(f"[PRUNE-STOP] terminating sibling pid={item['proc'].pid} {item['m']} {item['ds']} {item['r']}%", flush=True)
                try:
                    item["proc"].terminate()
                    item["proc"].wait(timeout=5)
                except Exception:
                    try:
                        item["proc"].kill()
                    except Exception:
                        pass
                try:
                    item["fh"].close()
                except Exception:
                    pass
            else:
                kept_active.append(item)
        active = kept_active

    while pending or active:
        still = []
        finished_methods = set()
        for item in active:
            ret = item["proc"].poll()
            if ret is None:
                still.append(item)
            else:
                item["fh"].close()
                mins = (time.time() - item["t0"]) / 60.0
                ok = (ret == 0 and is_done(item["out"]))
                print(f"[{'DONE' if ok else 'FAIL'}] {item['m']} {item['ds']} {item['r']}% rc={ret} in {mins:.1f}m", flush=True)
                if ok:
                    completed.append((item["m"], item["ds"], item["r"]))
                    finished_methods.add(item["m"])
                else:
                    failed.append({"method": item["m"], "dataset": item["ds"], "ratio": item["r"], "rc": ret})
        active = still

        for m in finished_methods:
            pruned, reason, _ = evaluate_val_circuit_breaker(m, val_baseline)
            if pruned:
                apply_prune(m, reason)

        if pending and len(active) < MAX_CONC and (not active or time.time() - last_launch >= STAGGER_SEC):
            used = gpu_used_mb()
            tot_procs = gpu_compute_proc_count(len(active))
            if used is not None and tot_procs < MAX_CONC and (used + EST_MB <= BUDGET_MB):
                m, ds, r = pending.pop(0)
                if m in pruned_methods:
                    print(f"[PRUNE-SKIP] {m} {ds} {r}%", flush=True)
                else:
                    od = out_dir(m, ds, r)
                    od.mkdir(parents=True, exist_ok=True)
                    cmd = [
                        py_bin, str(BASE / m / "run.py"),
                        "--dataset", ds, "--ratio", r,
                        "--pre_iters", "10000", "--iters", "30000",
                        "--batch", "24", "--labeled_bs", "12",
                        "--lr", "0.01", "--seed", "1337", "--tag", TAG,
                    ]
                    fh = (od / "nohup.out").open("a", encoding="utf-8")
                    fh.write(f"\n=== [LAUNCH/RESUME {time.strftime('%Y-%m-%d %H:%M:%S')}] ===\n")
                    fh.flush()
                    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
                    last_launch = time.time()
                    active.append({"m": m, "ds": ds, "r": r, "out": od, "proc": proc, "fh": fh, "t0": last_launch})
                    print(f"[LAUNCH] pid={proc.pid} {m} {ds} {r}% | running={len(active)}/{MAX_CONC}, left={len(pending)}, gpu_used={used}MB", flush=True)

        write_status(active, pending, completed, failed, pruned_methods, val_baseline)
        time.sleep(15)

    write_status(active, pending, completed, failed, pruned_methods, val_baseline)
    print(f"=== ALL TOP-3 24-CELL QUEUE FINISHED (completed={len(completed)}, pruned={list(pruned_methods.keys())}, failed={len(failed)}) ===", flush=True)


if __name__ == "__main__":
    main()
