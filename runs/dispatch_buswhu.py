#!/usr/bin/env python3
"""BUSI-WHU 三方法（UA-MT / AD-MT / beta-FFT）显存感知训练队列。

显存预算 20000MB，最多 2 路并行：
  beta-FFT(14044) + UA-MT(4543) = 18587MB  → 先并行
  AD-MT(5811) 等 UA-MT 结束后启动

断点续跑：跳过已存在 .done 的任务；失败写 .fail，重启调度器自动重试。

用法：
    nohup python runs/dispatch_buswhu.py > runs/dispatch_buswhu.log 2>&1 &
    python runs/dispatch_buswhu.py --ratios 20 --dry-run
"""

import argparse
import subprocess
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
PY = "/home/zyf/anaconda3/envs/mamba/bin/python"

DATASET = "BUSI-WHU"
METHODS = {
    "beta": {"script": "runs/beta_fft/run.py", "pkg": "beta-FFT-main",
             "mem": 14044, "lbs_flag": "--labeled-bs"},
    "admt": {"script": "runs/admt/run.py", "pkg": "AD-MT-main",
             "mem": 5811, "lbs_flag": "--labeled-bs"},
    "uamt": {"script": "runs/uamt/run.py", "pkg": "UA-MT-master",
             "mem": 4543, "lbs_flag": "--labeled_bs"},
}

BUDGET_MB = 20000
FREE_MARGIN_MB = 400
MAX_JOBS = 2
TAG = "seedfix-r1"
SEED = 1337


def gpu_free_mb():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout.strip().splitlines()
    return min(int(x) for x in out)


def job_dir(method, ratio, tag=TAG):
    pkg = METHODS[method]["pkg"]
    return PROJECT / "对比" / pkg / "result" / DATASET / f"{ratio}pct" / f"seed{SEED}" / tag


def build_cmd(method, ratio, tag=TAG):
    m = METHODS[method]
    common = ["--dataset", DATASET, "--ratio", ratio, "--tag", tag, "--seed", str(SEED)]
    if method == "beta":
        return [PY, m["script"], *common, "--pre-iters", "10000", "--iters", "30000",
                "--batch", "24", m["lbs_flag"], "12"]
    return [PY, m["script"], *common, "--iters", "30000",
            "--batch", "24", m["lbs_flag"], "12"]


def launch(method, ratio, tag=TAG, dry=False):
    d = job_dir(method, ratio, tag)
    d.mkdir(parents=True, exist_ok=True)
    cmd = build_cmd(method, ratio, tag)
    if dry:
        print("  " + " ".join(cmd))
        return None
    # 重试前清除上一次失败留下的标记，避免状态页误报
    try:
        (d / ".fail").unlink()
    except FileNotFoundError:
        pass
    log = open(d / "nohup.out", "a")
    p = subprocess.Popen(cmd, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
    print(f"[{time.strftime('%H:%M:%S')}] 启动 {method} {DATASET} {ratio}% pid={p.pid} "
          f"(预算 {METHODS[method]['mem']}MB)", flush=True)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--budget", type=int, default=BUDGET_MB)
    ap.add_argument("--ratios", nargs="+", choices=["10", "20"], default=["10"])
    ap.add_argument("--methods", nargs="+", choices=list(METHODS), default=["beta", "uamt", "admt"])
    ap.add_argument("--tag", default=TAG)
    args = ap.parse_args()

    # 顺序：先大显存的 beta-FFT，再 uamt，最后 admt（等显存空出）
    order = [m for m in ["beta", "uamt", "admt"] if m in args.methods]
    jobs = [(m, r, args.tag) for r in args.ratios for m in order]
    pending = list(jobs)
    running = {}
    state = {"last_log": 0.0}

    if args.dry_run:
        print(f"共 {len(pending)} 个任务, 并行度 {MAX_JOBS}, 预算 {args.budget}MB")
        for j in pending:
            launch(*j, dry=True)
        return

    print(f"队列启动: {len(pending)} 个任务, 并行度 {MAX_JOBS}, 预算 {args.budget}MB", flush=True)
    while pending or running:
        for pid, (job, proc) in list(running.items()):
            if proc.poll() is not None:
                method, ratio, tag = job
                print(f"[{time.strftime('%H:%M:%S')}] 结束 {method} {DATASET} {ratio}% "
                      f"rc={proc.returncode}", flush=True)
                if proc.returncode == 0:
                    (job_dir(method, ratio, tag) / ".done").write_text("ok")
                else:
                    (job_dir(method, ratio, tag) / ".fail").write_text(f"rc={proc.returncode}")
                del running[pid]

        if len(running) < MAX_JOBS:
            used = sum(METHODS[j[0]]["mem"] for j, _ in running.values())
            free = gpu_free_mb()
            idx = 0
            while idx < len(pending):
                job = pending[idx]
                need = METHODS[job[0]]["mem"]
                if (job_dir(job[0], job[1], job[2]) / ".done").exists():
                    print(f"跳过已完成 {job}", flush=True)
                    pending.pop(idx)
                    continue
                if used + need > args.budget or free < need + FREE_MARGIN_MB:
                    idx += 1
                    continue
                pending.pop(idx)
                proc = launch(*job)
                running[proc.pid] = (job, proc)
                used += need
                free -= need
                if len(running) >= MAX_JOBS:
                    break

        if pending and time.time() - state["last_log"] > 300:
            used = sum(METHODS[j[0]]["mem"] for j, _ in running.values())
            print(f"[{time.strftime('%H:%M:%S')}] 运行中 {len(running)}, 待排 {len(pending)}, "
                  f"已占 {used}MB / 预算 {args.budget}MB, GPU free={gpu_free_mb()}MB", flush=True)
            state["last_log"] = time.time()

        time.sleep(20)

    print("全部任务结束", flush=True)


if __name__ == "__main__":
    main()
