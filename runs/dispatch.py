#!/usr/bin/env python3
"""显存感知的训练队列（默认 20GB 预算，最多 2 个并行；CSC/RA 单任务即 ~19GB）。

用法:
    nohup python runs/dispatch.py > runs/dispatch.log 2>&1 &
    python runs/dispatch.py --dry-run

任务矩阵（五个方法 × 三数据集 × 两比例，共 30 个）:
    for 数据集 in BUSI / DDTI / TN3K:
        for 方法 in MeanTeacher / BCP / ABD / CSC-PA / RA-BUSSeg:
            for 比例 in 10% / 20%
按“数据集优先”排序，跑完一个数据集即可整理出完整表格。

配置口径：
- MT/BCP/ABD：30k 自训练迭代、batch 24（有标注 12 + 无标注 12）、256×256；
  BCP/ABD 额外按论文做 10k 有标注预训练。
- CSC-PA：输入 513、batch 2（单卡放不下论文 batch8 多卡设定）、lr 0.003、200 epochs（TN3K 60）。
- RA-BUSSeg：输入 512、batch 2、lr 0.003、200 epochs（TN3K 60）。
- 数据划分统一用 semi_supervised_splits seed1337，评测口径统一 semi/common.dice_iou_hd95。
"""

import argparse
import subprocess
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
PY = "/home/zyf/anaconda3/envs/mamba/bin/python"

DATASETS = ["BUSI", "DDTI", "TN3K"]
METHODS = ["MT", "BCP", "ABD", "CSC", "RA"]
RATIOS = ["10", "20"]

PKG = {"MT": "MeanTeacher_SSL4MIS", "BCP": "BCP", "ABD": "ABD",
       "CSC": "CSC-PA", "RA": "RA-BUSSeg"}
NEED_MB = {"MT": 4200, "BCP": 6800, "ABD": 10500,     # 实测（ABD 每步 4 次前向，显存翻倍）
           "CSC": 18500, "RA": 18500}                 # 513/512 输入 ResNet50，实测 peak 17.8GB
FREE_MARGIN_MB = 400
MAX_JOBS = 2


def gpu_free_mb():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout.strip().splitlines()
    return min(int(x) for x in out)


def job_dir(method, dataset, ratio, tag="r1"):
    return PROJECT / "对比" / PKG[method] / "result" / dataset / f"{ratio}pct" / "seed1337" / tag


def build_cmd(method, dataset, ratio, tag="r1"):
    common = ["--dataset", dataset, "--ratio", ratio, "--tag", tag]
    if method == "MT":
        return [PY, "runs/mt/run.py", *common, "--iters", "30000",
                "--batch", "24", "--labeled_bs", "12"]
    if method == "CSC":
        return [PY, "runs/cscpa/run.py", *common,
                "--batch", "2", "--patch", "513"]
    if method == "RA":
        return [PY, "runs/rabusseg/run.py", *common,
                "--batch", "2", "--patch", "512"]
    return [PY, "runs/dual/run.py", "--method", method, *common,
            "--pre_iters", "10000", "--iters", "30000",
            "--batch", "24", "--labeled_bs", "12"]


def launch(method, dataset, ratio, tag="r1", dry=False):
    d = job_dir(method, dataset, ratio, tag)
    d.mkdir(parents=True, exist_ok=True)
    cmd = build_cmd(method, dataset, ratio, tag)
    if dry:
        print("  " + " ".join(cmd))
        return None
    log = open(d / "nohup.out", "a")
    p = subprocess.Popen(cmd, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
    print(f"[{time.strftime('%H:%M:%S')}] 启动 {method} {dataset} {ratio}% pid={p.pid} "
          f"(预算 {NEED_MB[method]}MB)", flush=True)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--budget", type=int, default=20000, help="本队列可用显存预算 MB")
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--ratios", nargs="+", choices=RATIOS, default=RATIOS)
    ap.add_argument("--tag", default="seedfix-r1")
    ap.add_argument("--fail-fast", action="store_true", default=True)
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
        for pid, (job, proc) in list(running.items()):
            if proc.poll() is not None:
                print(f"[{time.strftime('%H:%M:%S')}] 结束 {job[0]} {job[1]} {job[2]}% rc={proc.returncode}",
                      flush=True)
                if proc.returncode == 0:
                    (job_dir(*job) / ".done").write_text("ok")
                    subprocess.run([PY, "tools/prune_ckpts.py"], cwd=PROJECT,
                                   capture_output=True, text=True)
                elif args.fail_fast:
                    raise SystemExit("任务失败，停止队列: {} rc={}".format(job, proc.returncode))
                del running[pid]

        while pending and len(running) < MAX_JOBS:
            my_used = sum(NEED_MB[j[0]] for j, _ in running.values())
            need = NEED_MB[pending[0][0]]
            free = gpu_free_mb()
            over_budget = my_used + need > args.budget
            # 允许“单任务就超预算”的情况照常启动（否则 ABD 会永远排不进去）
            if (over_budget and running) or free < need + FREE_MARGIN_MB:
                if time.time() - state["last_log"] > 300:
                    print(f"[{time.strftime('%H:%M:%S')}] 等待: 队列已占 {my_used}MB(+{need}MB) / "
                          f"预算 {args.budget}MB, GPU free={free}MB", flush=True)
                    state["last_log"] = time.time()
                break
            job = pending.pop(0)
            d = job_dir(*job)
            if (d / ".done").exists():
                print(f"跳过已完成 {job}", flush=True)
                continue
            proc = launch(*job)
            running[proc.pid] = (job, proc)

        time.sleep(20)

    print("全部任务结束", flush=True)


if __name__ == "__main__":
    main()
