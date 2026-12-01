#!/usr/bin/env python3
"""AD-MT / UA-MT / beta-FFT 三个半监督方法的显存感知训练队列。

任务矩阵：3 方法 x 3 数据集 x 2 比例 = 18 个任务
  - 方法：beta-FFT(14044MB) / AD-MT(5811MB) / UA-MT(4543MB)
  - 数据集：BUSI / DDTI / TN3K
  - 比例：10% / 20%
  - 种子：seed1337，标签：seedfix-r1

调度：单卡并行最多 2 路，总显存预算 20000MB。
断点续跑：跳过已存在 .done 标记的任务；失败任务写 .fail 记录，
          本次运行继续其它任务，重启调度器后会自动重试失败任务。

用法：
    nohup python runs/dispatch_admt_uamt_beta.py > runs/dispatch_admt_uamt_beta.log 2>&1 &
    python runs/dispatch_admt_uamt_beta.py --dry-run
"""

import argparse
import subprocess
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
PY = "/home/zyf/anaconda3/envs/mamba/bin/python"

DATASETS = ["BUSI", "DDTI", "TN3K"]
RATIOS = ["10", "20"]

# 方法 -> (脚本路径, 包目录, 峰值显存MB, labeled-bs 参数名)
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


def job_dir(method, dataset, ratio, tag=TAG):
    pkg = METHODS[method]["pkg"]
    return PROJECT / "对比" / pkg / "result" / dataset / f"{ratio}pct" / f"seed{SEED}" / tag


def build_cmd(method, dataset, ratio, tag=TAG):
    m = METHODS[method]
    common = ["--dataset", dataset, "--ratio", ratio, "--tag", tag, "--seed", str(SEED)]
    if method == "beta":
        return [PY, m["script"], *common, "--pre-iters", "10000", "--iters", "30000",
                "--batch", "24", m["lbs_flag"], "12"]
    return [PY, m["script"], *common, "--iters", "30000",
            "--batch", "24", m["lbs_flag"], "12"]


def launch(method, dataset, ratio, tag=TAG, dry=False):
    d = job_dir(method, dataset, ratio, tag)
    d.mkdir(parents=True, exist_ok=True)
    cmd = build_cmd(method, dataset, ratio, tag)
    if dry:
        print("  " + " ".join(cmd))
        return None
    log = open(d / "nohup.out", "a")
    p = subprocess.Popen(cmd, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
    print(f"[{time.strftime('%H:%M:%S')}] 启动 {method} {dataset} {ratio}% pid={p.pid} "
          f"(预算 {METHODS[method]['mem']}MB)", flush=True)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--budget", type=int, default=BUDGET_MB)
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    ap.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    ap.add_argument("--ratios", nargs="+", choices=RATIOS, default=RATIOS)
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--fail-fast", action="store_true", default=False)
    args = ap.parse_args()

    jobs = [(m, d, r, args.tag) for d in args.datasets for m in args.methods for r in args.ratios]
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
        # 回收已结束任务
        for pid, (job, proc) in list(running.items()):
            if proc.poll() is not None:
                method, dataset, ratio, tag = job
                print(f"[{time.strftime('%H:%M:%S')}] 结束 {method} {dataset} {ratio}% "
                      f"rc={proc.returncode}", flush=True)
                if proc.returncode == 0:
                    (job_dir(method, dataset, ratio, tag) / ".done").write_text("ok")
                    subprocess.run([PY, "tools/prune_ckpts.py"], cwd=PROJECT,
                                   capture_output=True, text=True)
                else:
                    (job_dir(method, dataset, ratio, tag) / ".fail").write_text(
                        f"rc={proc.returncode}")
                    if args.fail_fast:
                        raise SystemExit(f"任务失败，停止队列: {job} rc={proc.returncode}")
                del running[pid]

        # 扫描 pending，启动能放下的任务
        if len(running) < MAX_JOBS:
            used = sum(METHODS[j[0]]["mem"] for j, _ in running.values())
            free = gpu_free_mb()
            idx = 0
            while idx < len(pending):
                job = pending[idx]
                need = METHODS[job[0]]["mem"]
                if (job_dir(*job) / ".done").exists():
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

        # 周期性状态日志
        if pending and time.time() - state["last_log"] > 300:
            used = sum(METHODS[j[0]]["mem"] for j, _ in running.values())
            print(f"[{time.strftime('%H:%M:%S')}] 运行中 {len(running)}, 待排 {len(pending)}, "
                  f"已占 {used}MB / 预算 {args.budget}MB, GPU free={gpu_free_mb()}MB", flush=True)
            state["last_log"] = time.time()

        time.sleep(20)

    print("全部任务结束", flush=True)


if __name__ == "__main__":
    main()
