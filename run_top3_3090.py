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
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
TAG = "seedfix-r1"
EST_MB = 4600
EST_MB_MAP = {
    "combo_SDM_Rect": 6100,
    "combo_SDM_NormalSample": 6600,
    "only_SDM_NormalSample": 4500,
    "combo_DualStrong_SDM_NormalSample": 6200,
    "combo_DACR_SDM_NormalSample": 5000,
    "combo_StripCtx_Bot": 4100,
    "combo_FreqAmp_Mix": 4100,
    "combo_FPBG_Proto": 5200,
    "combo_SDM_SemGate": 6800,
}
MAX_CONC = 4
PER_METHOD_MAX_CONC = {
    "combo_SDM_Rect": 2,
    "combo_SDM_NormalSample": 3,
    "only_SDM_NormalSample": 4,
    "combo_DualStrong_SDM_NormalSample": 3,
    "combo_DACR_SDM_NormalSample": 4,
    "combo_FPBG_Proto": 3,
    "combo_SDM_SemGate": 2,
}
BUDGET_MB = 22500
STAGGER_SEC = 25
CHILD_THREAD_ENV = {
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "2",
    "NUMEXPR_NUM_THREADS": "2",
    "VECLIB_MAXIMUM_THREADS": "2",
    "OMP_WAIT_POLICY": "PASSIVE",
}
FALLBACK_PY = "/home/zyf/anaconda3/envs/ssl_legacy_20261126/bin/python"
LOCK_PATH = BASE / "run_top3_3090.lock"
PAUSE_LAUNCH_PATH = BASE / "PAUSE_NEW_LAUNCH.flag"
STATUS_PATH = BASE / "run_top3_3090_status.json"
BASELINE_PATH = BASE / "combo_val_baseline.json"

DROP_THRESHOLDS = {
    "BUSI": 1.50,
    "DDTI": 1.50,
    "TN3K": 1.00,
    "BUSI-WHU": 1.00,
}
METHOD_DROP_THRESHOLDS = {
    "combo_SDM_NormalSample": {"BUSI": 1.00, "DDTI": 1.00, "TN3K": 1.00, "BUSI-WHU": 1.00},
}

BASE_TOP3_CANDIDATES = ("combo_SDM_Rect", "combo_StripCtx_Bot", "combo_FreqAmp_Mix")
CANDIDATES = [
    "combo_SDM_Rect",
    "combo_StripCtx_Bot",
    "combo_FreqAmp_Mix",
    "combo_SDM_NormalSample",
    "only_SDM_NormalSample",
    "combo_DualStrong_SDM_NormalSample",
    "combo_DACR_SDM_NormalSample",
    "combo_FPBG_Proto",
    "combo_SDM_SemGate",
]
NO_PRUNE_METHODS = {
    "only_SDM_NormalSample",
    "combo_DualStrong_SDM_NormalSample",
    "combo_DACR_SDM_NormalSample",
}
MANUAL_PRUNED = {
    "combo_FreqAmp_Mix": (
        "Manual stop (Plan A, 2026-12-09): DDTI 10% Test Dice 68.65% (-1.86% vs combo_DualStrong_DACR); "
        "reallocating RTX 3090 to SDM_Rect & StripCtx_Bot"
    ),
    "combo_FPBG_Proto": (
        "Manual stop (2026-12-15): BUSI-WHU 10% Test Dice 83.98% (-1.51% vs combo_DualStrong_DACR, HD95 +1.36px); "
        "reallocating RTX 3090 exclusively to combo_SDM_SemGate"
    ),
    "combo_SDM_SemGate": (
        "Manual stop (2026-12-15): 6-cell avg Dice 75.43% / HD95 74.21px trails combo_SDM_NormalSample (75.64% / 68.69px) with BUSI 10% -1.97%; "
        "locking combo_SDM_NormalSample as final v3 and freeing RTX 3090"
    ),
}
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


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False


def adopt_running_jobs(pruned_methods: dict):
    adopted = []
    adopted_keys = set()
    try:
        res = subprocess.run(
            ["ps", "-eo", "pid,etimes,args"],
            capture_output=True, text=True, timeout=10,
        )
        if res.returncode != 0:
            return adopted, adopted_keys
        for line in (res.stdout or "").splitlines()[1:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 2)
            if len(parts) < 3:
                continue
            try:
                pid = int(parts[0])
                etimes = float(parts[1])
            except ValueError:
                continue
            args = parts[2]
            m_match = re.search(r"/((?:combo|only|ctrl)_[A-Za-z0-9_]+)/run\.py\b", args)
            ds_match = re.search(r"--dataset\s+(\S+)", args)
            r_match = re.search(r"--ratio\s+(\S+)", args)
            if not (m_match and ds_match and r_match):
                continue
            m, ds, r = m_match.group(1), ds_match.group(1), r_match.group(1)
            if m in pruned_methods:
                continue
            key = (m, ds, r)
            if key in adopted_keys:
                continue
            adopted_keys.add(key)
            adopted.append({
                "m": m,
                "ds": ds,
                "r": r,
                "out": out_dir(m, ds, r),
                "pid": pid,
                "proc": None,
                "fh": None,
                "t0": time.time() - etimes,
            })
            print(f"[ADOPT] pid={pid} {m} {ds} {r}% (elapsed={etimes/60.0:.1f}m)", flush=True)
    except Exception as exc:
        print(f"[WARN] adopt_running_jobs error: {exc}", flush=True)
    return adopted, adopted_keys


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
            thr_map = METHOD_DROP_THRESHOLDS.get(method, DROP_THRESHOLDS)
            thr = float(thr_map[ds])
            details.append({"dataset": ds, "ratio": r, "val_pct": round(v_pct, 2), "base_val_pct": round(b_pct, 2), "delta": round(v_pct - b_pct, 2)})
            breached = False if (method in NO_PRUNE_METHODS) else ((drop >= thr) if (method in METHOD_DROP_THRESHOLDS) else (drop > thr))
            if breached:
                op = ">=" if (method in METHOD_DROP_THRESHOLDS) else ">"
                reason = f"{ds} {r}%: val={v_pct:.2f}% vs combo_DualStrong_DACR={b_pct:.2f}% (drop {drop:.2f}% {op} {thr:.2f}%)"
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
        "method_drop_thresholds_pct": METHOD_DROP_THRESHOLDS,
        "max_concurrent": MAX_CONC,
        "per_method_max_conc": PER_METHOD_MAX_CONC,
        "budget_mb": BUDGET_MB,
        "gpu_used_mb": gpu_used_mb(),
        "active": [
            {"method": a["m"], "dataset": a["ds"], "ratio": a["r"], "pid": a["pid"], "elapsed_min": round((time.time() - a["t0"]) / 60.0, 1)}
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
        for m in BASE_TOP3_CANDIDATES:
            jobs.append((m, ds, r))
    # Append SDM v2 (NormalSample) 8 cells after existing top-3 finish
    for ds in ("BUSI", "DDTI", "TN3K", "BUSI-WHU"):
        for r in ("10", "20"):
            jobs.append(("combo_SDM_NormalSample", ds, r))
    # Append Innovation #3 single-module ablation (vanilla BCP + SDNS) after 3-in-1 finishes
    for ds in ("BUSI", "DDTI", "TN3K", "BUSI-WHU"):
        for r in ("10", "20"):
            jobs.append(("only_SDM_NormalSample", ds, r))
    # Append Pairwise Ablation (v1+v3: DualStrong + SDNS, NO DACR_Head)
    for ds in ("BUSI", "DDTI", "TN3K", "BUSI-WHU"):
        for r in ("10", "20"):
            jobs.append(("combo_DualStrong_SDM_NormalSample", ds, r))
    # Append Pairwise Ablation (v2+v3: DACR_Head + SDNS, NO DualStrong)
    for ds in ("BUSI", "DDTI", "TN3K", "BUSI-WHU"):
        for r in ("10", "20"):
            jobs.append(("combo_DACR_SDM_NormalSample", ds, r))
    # Append New 3rd-Innovation Candidates (FPBG Prototype Guidance & SDM Semantic Gate):
    # Wave 1: 4 litmus cells first (interleaved)
    for ds, r in (("BUSI", "20"), ("DDTI", "20"), ("TN3K", "10"), ("BUSI-WHU", "10")):
        jobs.append(("combo_FPBG_Proto", ds, r))
        jobs.append(("combo_SDM_SemGate", ds, r))
    # Wave 2: remaining 4 cells (interleaved)
    for ds, r in (("BUSI", "10"), ("DDTI", "10"), ("TN3K", "20"), ("BUSI-WHU", "20")):
        jobs.append(("combo_FPBG_Proto", ds, r))
        jobs.append(("combo_SDM_SemGate", ds, r))
    assert len(jobs) == 72
    return jobs


def main():
    _lock = acquire_lock()
    val_baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    py_bin = pick_python()

    all_jobs = build_24_jobs()
    pruned_methods = dict(MANUAL_PRUNED)
    completed = []
    failed = []

    for m, reason in MANUAL_PRUNED.items():
        print(f"[MANUAL-PRUNE] {m} -> {reason}", flush=True)

    # Check initial circuit-breaker state for any already-completed cells
    for m in CANDIDATES:
        if m in pruned_methods:
            continue
        pruned, reason, _ = evaluate_val_circuit_breaker(m, val_baseline)
        if pruned:
            pruned_methods[m] = reason
            print(f"[PRUNE-INIT] {m} already tripped Val circuit-breaker: {reason}", flush=True)

    active, adopted_keys = adopt_running_jobs(pruned_methods)

    pending = []
    for m, ds, r in all_jobs:
        od = out_dir(m, ds, r)
        if is_done(od):
            completed.append((m, ds, r))
            print(f"[SKIP] already done: {m} {ds} {r}%", flush=True)
        elif (m, ds, r) in adopted_keys:
            print(f"[SKIP-ADOPTED] already running: {m} {ds} {r}%", flush=True)
        elif m in pruned_methods:
            print(f"[PRUNE-SKIP] {m} {ds} {r}% ({pruned_methods[m]})", flush=True)
        else:
            pending.append((m, ds, r))

    print(
        f"=== TOP-3 24-CELL VAL-CIRCUIT-BREAKER QUEUE ({py_bin}): {len(pending)} pending, {len(active)} adopted, {len(completed)} done, "
        f"max_concurrent={MAX_CONC}, per_method_max_conc={PER_METHOD_MAX_CONC}, budget={BUDGET_MB}MB, thresholds={DROP_THRESHOLDS} ===",
        flush=True,
    )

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
                print(f"[PRUNE-STOP] terminating sibling pid={item['pid']} {item['m']} {item['ds']} {item['r']}%", flush=True)
                if item["proc"] is not None:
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
                    try:
                        os.kill(item["pid"], signal.SIGTERM)
                        for _ in range(10):
                            if not pid_alive(item["pid"]):
                                break
                            time.sleep(0.5)
                        if pid_alive(item["pid"]):
                            os.kill(item["pid"], signal.SIGKILL)
                    except Exception:
                        pass
            else:
                kept_active.append(item)
        active = kept_active

    while pending or active:
        still = []
        finished_methods = set()
        for item in active:
            if item["proc"] is not None:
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
            else:
                if pid_alive(item["pid"]):
                    still.append(item)
                else:
                    mins = (time.time() - item["t0"]) / 60.0
                    ok = is_done(item["out"])
                    rc_val = 0 if ok else -1
                    print(f"[{'DONE' if ok else 'FAIL'}] {item['m']} {item['ds']} {item['r']}% (adopted pid={item['pid']}) rc={rc_val} in {mins:.1f}m", flush=True)
                    if ok:
                        completed.append((item["m"], item["ds"], item["r"]))
                        finished_methods.add(item["m"])
                    else:
                        failed.append({"method": item["m"], "dataset": item["ds"], "ratio": item["r"], "rc": rc_val})
        active = still

        for m in finished_methods:
            pruned, reason, _ = evaluate_val_circuit_breaker(m, val_baseline)
            if pruned:
                apply_prune(m, reason)

        if (not PAUSE_LAUNCH_PATH.is_file()) and pending and len(active) < MAX_CONC and (not active or time.time() - last_launch >= STAGGER_SEC):
            used = gpu_used_mb()
            tot_procs = gpu_compute_proc_count(len(active))
            if used is not None and tot_procs < MAX_CONC:
                projected_mb = 600 + sum(EST_MB_MAP.get(a["m"], EST_MB) for a in active)
                chosen_idx = None
                for idx, (cand_m, cand_ds, cand_r) in enumerate(pending):
                    if cand_m in pruned_methods:
                        continue
                    active_m = sum(1 for a in active if a["m"] == cand_m)
                    if active_m >= PER_METHOD_MAX_CONC.get(cand_m, MAX_CONC):
                        continue
                    est = EST_MB_MAP.get(cand_m, EST_MB)
                    if used + est <= BUDGET_MB and projected_mb + est <= BUDGET_MB:
                        chosen_idx = idx
                        break
                if chosen_idx is not None:
                    m, ds, r = pending.pop(chosen_idx)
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
                    child_env = {**os.environ, **CHILD_THREAD_ENV}
                    proc = subprocess.Popen(cmd, cwd=ROOT, env=child_env, stdout=fh, stderr=subprocess.STDOUT)
                    last_launch = time.time()
                    active.append({"m": m, "ds": ds, "r": r, "out": od, "pid": proc.pid, "proc": proc, "fh": fh, "t0": last_launch})
                    print(f"[LAUNCH] pid={proc.pid} {m} {ds} {r}% | running={len(active)}/{MAX_CONC}, left={len(pending)}, gpu_used={used}MB", flush=True)

        if PAUSE_LAUNCH_PATH.is_file() and not active:
            write_status(active, pending, completed, failed, pruned_methods, val_baseline)
            print(f"=== [PAUSED-DRAINED] {now_str()} all active jobs finished; holding {len(pending)} pending job(s) because {PAUSE_LAUNCH_PATH.name} is set ===", flush=True)
            return

        write_status(active, pending, completed, failed, pruned_methods, val_baseline)
        time.sleep(15)

    write_status(active, pending, completed, failed, pruned_methods, val_baseline)
    print(f"=== ALL TOP-3 24-CELL QUEUE FINISHED (completed={len(completed)}, pruned={list(pruned_methods.keys())}, failed={len(failed)}) ===", flush=True)


if __name__ == "__main__":
    main()
