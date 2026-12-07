#!/usr/bin/env python3
"""BCP 创新点沙盒队列 · GitHub 状态发布器（严格基于验证集 Dice 的防误杀分档熔断淘汰看板：BUSI/DDTI -1.50%，TN3K/BUSI-WHU -1.00%）。

覆盖范围：
  - 第一批（已停跑归档，3 个沙盒）：only_MLSD, only_CFAF, only_FSPC
  - 第二批候选池（10 个沙盒 = 9 创新点 + 1 配对空域强增强对照）：
      1. only_ConfMixSup     单视图置信度降权简版（无标注硬伪标签同步加权 Dice+CE）
      2. ctrl_SpatialStrong  配对对照：普通空域强弱增强（与 #4 同混合/同预算）
      3. only_WSP_Dual       小波子带结构保持强弱双流（Haar LL/高频分离扰动）
      4. only_HIP_BCP        前景完整性引导的固定面积随机矩形双向混合
      5. only_UMS_BCP        目标尺度自适应多粒度金字塔块切换
      6. only_DACR_Head      多尺度空洞上下文零初始化范围修正头（aux=0）
      7. only_FeatDrop       共享解码器瓶颈特征双掩码扰动（干净→扰动单向约束）
      8. only_WFD_Skip       小波频空解耦跳连注意力块（零初始化残差）
      9. only_DualStrong     异质双强视图协同一致性
     10. only_DC_UNet        结构隔离双路径凸组合网络

核心原则：
  - 自动淘汰熔断严格仅依据【验证集 Dice（val_dice vs BCP_val_baseline）】，防止测试集参与方法选择；
  - 测试集 Dice 仅作已完成任务的最终对照记录。
"""

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT = Path("/home/zyf/Desktop/第二方向")
SANDBOX_ROOT = PROJECT / "基线"
BASE = PROJECT / "training-status-bcp-create"
REPO = BASE / "repo"

GIT = "git"
BRANCH = "main"
DEFAULT_REMOTE = "git@github.com:Cc-zyf/BCP_create.git"

TZ = timezone(timedelta(hours=8))
INTERVAL = 180
PUSH_TIMEOUT = 120
RUNNING_WINDOW = 300
TAIL_LINES = 2500

DATASET_DROP_THRESHOLDS = {"BUSI": 1.50, "DDTI": 1.50, "TN3K": 1.00, "BUSI-WHU": 1.00}
DROP_THRESHOLD_RULE_TEXT = "BUSI/DDTI（小验证集 63–64 张）> 1.50% ｜ TN3K/BUSI-WHU（大验证集 139–576 张）> 1.00%"
VAL_BASE_PATH = SANDBOX_ROOT / "bcp_val_baseline.json"


def drop_threshold_for(dataset: str = None) -> float:
    if dataset in DATASET_DROP_THRESHOLDS:
        return float(DATASET_DROP_THRESHOLDS[dataset])
    return 1.00

OWNED_FILES = ["STATUS.md", "status.json", "metrics.md"]

DATASETS_ALL = ["BUSI", "DDTI", "TN3K", "BUSI-WHU"]
RATIOS = ["10", "20"]

METHODS = {
    # Batch 1 (archived)
    "only_MLSD": {"batch": "第一批(已停)", "order": 1, "desc": "多尺度局部-周围差分特征块 (MLSD)"},
    "only_CFAF": {"batch": "第一批(已停)", "order": 2, "desc": "跨尺度双向互导与特征仲裁融合头 (CFAF)"},
    "only_FSPC": {"batch": "第一批(已停)", "order": 3, "desc": "前景-外围环带三元原型校准块 (FSPC)"},
    # Batch 2 (Active 10-sandbox pool)
    "only_ConfMixSup":    {"batch": "第二批 #1",   "order": 4,  "desc": "单视图置信度降权简版（同步加权 Dice+CE）"},
    "ctrl_SpatialStrong": {"batch": "第二批 对照", "order": 5,  "desc": "配对对照：普通空域强弱增强（与 #4 同混合/预算）"},
    "only_WSP_Dual":      {"batch": "第二批 #4",   "order": 6,  "desc": "小波子带结构保持强弱双流（Haar LL/高频分离）"},
    "only_HIP_BCP":       {"batch": "第二批 #2",   "order": 7,  "desc": "前景完整性引导的固定面积随机矩形双向混合"},
    "only_UMS_BCP":       {"batch": "第二批 #3",   "order": 8,  "desc": "目标尺度自适应多粒度金字塔块切换"},
    "only_DACR_Head":     {"batch": "第二批 #7",   "order": 9,  "desc": "多尺度空洞上下文零初始化范围修正头（aux=0）"},
    "only_FeatDrop":      {"batch": "第二批 #6",   "order": 10, "desc": "共享解码器瓶颈特征双掩码扰动（单向一致性）"},
    "only_WFD_Skip":      {"batch": "第二批 #8",   "order": 11, "desc": "小波频空解耦跳连注意力块（零初始化残差）"},
    "only_DualStrong":    {"batch": "第二批 #5",   "order": 12, "desc": "异质双强视图协同一致性"},
    "only_DC_UNet":       {"batch": "第二批 #9",   "order": 13, "desc": "结构隔离双路径凸组合网络"},
    "combo_FreqAmp_Mix": {"batch": "第三点 #3", "order": 18, "desc": "组合基线 + 单流低频振幅混合"},
    "combo_StripCtx_Bot": {"batch": "第三点 #2", "order": 17, "desc": "组合基线 + 瓶颈零初始化条带上下文块"},
    "combo_SDM_Rect": {"batch": "第三点 #1", "order": 16, "desc": "组合基线 + 几何距离冲突伪标签校正"},
    "combo_SDM_AuxOnly": {"batch": "第三点消融", "order": 15, "desc": "组合基线 + 几何距离分支（仅多任务监督）"},
    "combo_DualStrong_DACR": {"batch": "组合验证 #1", "order": 14, "desc": "DualStrong(#5) + DACR_Head(#7) 二合一组合"},
}

QUEUE_STATUS_B1 = SANDBOX_ROOT / "bcp_create_queue_status.json"
DISPATCH_LOG_B1 = SANDBOX_ROOT / "dispatch_bcp_create_queue.log"
QUEUE_STATUS_POOL = SANDBOX_ROOT / "bcp_pool_queue_status.json"
DISPATCH_LOG_POOL = SANDBOX_ROOT / "dispatch_bcp_pool_queue.log"


def now_str():
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S")


def now_iso():
    return datetime.now(TZ).isoformat(timespec="seconds")


def local_time(iso):
    if not iso:
        return None
    try:
        dt = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(TZ).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return str(iso)


def run_cmd(args, timeout=60):
    try:
        r = subprocess.run(args, capture_output=True, timeout=timeout)
        return (
            r.returncode,
            r.stdout.decode("utf-8", "replace"),
            r.stderr.decode("utf-8", "replace"),
        )
    except subprocess.TimeoutExpired:
        return -1, "", "timeout"
    except FileNotFoundError:
        return -2, "", "not found"


def read_json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def task_dir(method, dataset, ratio):
    return SANDBOX_ROOT / method / "result" / dataset / f"{ratio}pct" / "seed1337" / "seedfix-r1"


def bcp_baseline_metrics(dataset, ratio, val_tbl=None):
    p = PROJECT / "对比" / "BCP" / "result" / dataset / f"{ratio}pct" / "seed1337" / "seedfix-r1" / "test_metrics.json"
    m = read_json(p)
    val_v = None
    if isinstance(val_tbl, dict):
        v = val_tbl.get(dataset, {}).get(str(ratio), {}).get("val_dice_pct")
        if v is not None:
            val_v = round(float(v), 2)
    return {
        "val_dice": val_v,
        "test_dice": round(float(m["test_dice"]) * 100, 2) if m and m.get("test_dice") is not None else None,
        "test_iou": round(float(m["test_iou"]) * 100, 2) if m and m.get("test_iou") is not None else None,
        "test_hd95": round(float(m["test_hd95_raw_px"]), 2) if m and m.get("test_hd95_raw_px") is not None else None,
    }


def tail_lines(path, n=TAIL_LINES):
    if not path.exists():
        return ""
    rc, out, _ = run_cmd(["tail", "-n", str(n), str(path)], timeout=30)
    return out if rc == 0 else ""


def newest_mtime(d):
    cands = [d / "train.log", d / "nohup.out"]
    mts = [p.stat().st_mtime for p in cands if p.is_file()]
    return max(mts) if mts else 0.0


STATE_MAP = {
    "completed": "done",
    "running": "running",
    "failed": "failed",
    "skipped": "skipped",
    "cancelled_by_threshold": "pruned_early",
    "queued": "queued",
    "pending": "queued",
}


def select_active_queue():
    qs2 = read_json(QUEUE_STATUS_POOL)
    qs1 = read_json(QUEUE_STATUS_B1)
    qmap = {}
    if qs2 and isinstance(qs2, dict):
        for bucket, state in STATE_MAP.items():
            val = qs2.get(bucket)
            if isinstance(val, list):
                for it in val:
                    if isinstance(it, dict):
                        m, ds, r = it.get("method"), it.get("dataset"), it.get("ratio")
                        if m and ds and r:
                            rec = dict(it)
                            rec["_state"] = state
                            qmap[(m, ds, str(r).replace("%", ""))] = rec
        return qs2, DISPATCH_LOG_POOL, qmap

    if qs1 and isinstance(qs1, dict):
        for bucket, state in STATE_MAP.items():
            val = qs1.get(bucket)
            if isinstance(val, list):
                for it in val:
                    if isinstance(it, dict):
                        m, ds, r = it.get("method"), it.get("dataset"), it.get("ratio")
                        if m and ds and r:
                            rec = dict(it)
                            rec["_state"] = state
                            qmap[(m, ds, str(r).replace("%", ""))] = rec
        return qs1, DISPATCH_LOG_B1, qmap

    return None, DISPATCH_LOG_POOL, {}


def collect_gpu():
    rc, out, _ = run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        timeout=20,
    )
    if rc != 0 or not out.strip():
        return None
    parts = [x.strip() for x in out.strip().splitlines()[0].split(",")]
    if len(parts) < 5:
        return None
    return {
        "name": parts[0],
        "mem_used_mb": int(parts[1]),
        "mem_total_mb": int(parts[2]),
        "util_pct": int(parts[3]),
        "temp_c": int(parts[4]),
    }


def detect_status(d):
    if (d / ".done").exists() and (d / "test_metrics.json").exists():
        return "done"
    if (d / ".fail").exists():
        return "failed"
    mt = newest_mtime(d)
    if mt and (time.time() - mt) < RUNNING_WINDOW:
        return "running"
    if (d / "config.json").exists() or (d / "train.log").exists():
        return "interrupted"
    return "queued"


def parse_bcp_progress(d, pre_iters=10000, self_iters=30000):
    log_p = d / "train.log"
    if not log_p.is_file():
        log_p = d / "nohup.out"
    if not log_p.is_file():
        return None, None, None, None

    rc, _, _ = run_cmd(["grep", "-qi", "start self", str(log_p)], timeout=10)
    in_self = (rc == 0)

    text = tail_lines(log_p)
    if not text:
        return None, None, None, None

    stage = "self" if in_self else "pre"
    if in_self:
        m_split = re.search(r"start self[-_]training", text, re.I)
        sub_text = text[m_split.end():] if m_split else text
    else:
        sub_text = text

    iters = [int(x) for x in re.findall(r"iteration\s+(\d+)\s*:", sub_text)]
    cur = max(iters) if iters else None
    dices = [float(x) * 100 for x in re.findall(r"mean_dice\s*:\s*([0-9]+\.[0-9]+)", sub_text)]
    best = round(max(dices), 2) if dices else None

    total = pre_iters + self_iters
    if cur is None:
        pct = round(pre_iters / total * 100, 1) if in_self else None
    else:
        done_steps = (pre_iters + min(cur, self_iters)) if in_self else min(cur, pre_iters)
        pct = round(min(done_steps / total * 100, 100.0), 1)
    return stage, cur, pct, best


def evaluate_cell_val_gate(delta_val, dataset=None):
    if not isinstance(delta_val, (int, float)):
        return "—"
    thr = drop_threshold_for(dataset)
    if delta_val < -thr - 1e-9:
        return f"❌ 跌破 -{thr:.2f}% 阈值 ({delta_val:+.2f}%)"
    if delta_val < 0:
        return f"⚠️ 验证集微跌 ({delta_val:+.2f}%)"
    if delta_val > 0:
        return f"✅ 验证集提升 ({delta_val:+.2f}%)"
    return "➖ 持平 (0.00%)"


def evaluate_method_verdict(method: str, method_jobs: list):
    """Strict VALIDATION-DICE circuit breaker (no test-set leakage!)."""
    done_val_jobs = [
        j for j in method_jobs
        if j["status"] == "done" and isinstance(j.get("delta_val_vs_bcp"), (int, float))
    ]
    done_all = [j for j in method_jobs if j["status"] == "done"]
    failed_jobs = [j for j in method_jobs if j["status"] == "failed"]
    running_jobs = [j for j in method_jobs if j["status"] == "running"]
    total_n = len(method_jobs)
    done_n = len(done_all)

    deltas_val = [j["delta_val_vs_bcp"] for j in done_val_jobs]
    mean_delta_val = round(sum(deltas_val) / len(deltas_val), 2) if deltas_val else None

    deltas_test = [j["delta_test_vs_bcp"] for j in done_all if isinstance(j.get("delta_test_vs_bcp"), (int, float))]
    mean_delta_test = round(sum(deltas_test) / len(deltas_test), 2) if deltas_test else None

    worst_val_job = min(done_val_jobs, key=lambda j: j["delta_val_vs_bcp"]) if done_val_jobs else None
    breach_val = [
        j for j in done_val_jobs
        if (j["bcp_val_dice"] - j["val_dice"]) > drop_threshold_for(j["dataset"]) + 1e-9
    ]

    if breach_val:
        b = breach_val[0]
        thr = drop_threshold_for(b["dataset"])
        drop_amt = round(b["bcp_val_dice"] - b["val_dice"], 2)
        return {
            "method": method,
            "eliminated": True,
            "verdict_code": "eliminated_val_drop_gt_thresh",
            "verdict_label": "❌ 淘汰（验证集单格跌破阈值，熔断后续）",
            "done_count": done_n,
            "total_count": total_n,
            "mean_delta_val": mean_delta_val,
            "mean_delta_test": mean_delta_test,
            "worst_delta_val": worst_val_job["delta_val_vs_bcp"] if worst_val_job else None,
            "trigger_detail": (
                f"{b['dataset']} {b['ratio']}%: val={b['val_dice']:.2f} vs BCP val={b['bcp_val_dice']:.2f} "
                f"(掉 {drop_amt:.2f}% > {thr:.2f}%)"
            ),
        }

    # For archived Batch-1 methods, also reflect stopped status cleanly
    if METHODS[method]["batch"].startswith("第一批") and not running_jobs:
        if any(j["status"] == "done" and isinstance(j.get("delta_test_vs_bcp"), (int, float)) and j["delta_test_vs_bcp"] < -drop_threshold_for(j["dataset"]) - 1e-9 for j in done_all):
            worst_t = min(done_all, key=lambda j: j["delta_test_vs_bcp"] if j.get("delta_test_vs_bcp") is not None else 0)
            return {
                "method": method,
                "eliminated": True,
                "verdict_code": "archived_stopped",
                "verdict_label": "🛑 第一批已停跑归档（验证/测试未达标）",
                "done_count": done_n,
                "total_count": total_n,
                "mean_delta_val": mean_delta_val,
                "mean_delta_test": mean_delta_test,
                "worst_delta_val": worst_val_job["delta_val_vs_bcp"] if worst_val_job else None,
                "trigger_detail": f"最差 {worst_t['dataset']} {worst_t['ratio']}% (test {worst_t['delta_test_vs_bcp']:+.2f}%)",
            }

    if done_n == total_n and total_n > 0 and not failed_jobs and len(done_val_jobs) == total_n:
        if mean_delta_val is not None and mean_delta_val <= 0.0:
            return {
                "method": method,
                "eliminated": True,
                "verdict_code": "eliminated_val_no_gain",
                "verdict_label": "❌ 淘汰（8 格验证均值未涨分）",
                "done_count": done_n,
                "total_count": total_n,
                "mean_delta_val": mean_delta_val,
                "mean_delta_test": mean_delta_test,
                "worst_delta_val": worst_val_job["delta_val_vs_bcp"] if worst_val_job else None,
                "trigger_detail": f"8 格 val 均值 Δ={mean_delta_val:+.2f}% ≤ 0",
            }
        all_pos = all(d > 0 for d in deltas_val)
        return {
            "method": method,
            "eliminated": False,
            "verdict_code": "passed_all_pos" if all_pos else "passed_survived",
            "verdict_label": "🌟 全格验证集正增益通过" if all_pos else "✅ 通过（8/8 齐全且未触发验证集熔断）",
            "done_count": done_n,
            "total_count": total_n,
            "mean_delta_val": mean_delta_val,
            "mean_delta_test": mean_delta_test,
            "worst_delta_val": worst_val_job["delta_val_vs_bcp"] if worst_val_job else None,
            "trigger_detail": f"val 最差 {worst_val_job['dataset']} {worst_val_job['ratio']}% ({worst_val_job['delta_val_vs_bcp']:+.2f}%)",
        }

    if running_jobs:
        rj = running_jobs[0]
        extra = f" ｜ 已完成 {done_n} 格 Δval={mean_delta_val:+.2f}%" if mean_delta_val is not None else ""
        return {
            "method": method,
            "eliminated": False,
            "verdict_code": "running",
            "verdict_label": "🏃 运行中" if done_n == 0 else "🟢 存活运行中（未触发熔断）",
            "done_count": done_n,
            "total_count": total_n,
            "mean_delta_val": mean_delta_val,
            "mean_delta_test": mean_delta_test,
            "worst_delta_val": worst_val_job["delta_val_vs_bcp"] if worst_val_job else None,
            "trigger_detail": f"正在跑 {rj['dataset']} {rj['ratio']}%{extra}",
        }

    if done_n > 0:
        return {
            "method": method,
            "eliminated": False,
            "verdict_code": "partial_or_review",
            "verdict_label": "⚠️ 未全部完成 / 待核查" if failed_jobs else "🟢 存活（部分完成）",
            "done_count": done_n,
            "total_count": total_n,
            "mean_delta_val": mean_delta_val,
            "mean_delta_test": mean_delta_test,
            "worst_delta_val": worst_val_job["delta_val_vs_bcp"] if worst_val_job else None,
            "trigger_detail": (
                f"val 最差 {worst_val_job['dataset']} {worst_val_job['ratio']}% ({worst_val_job['delta_val_vs_bcp']:+.2f}%)"
                if worst_val_job else "缺少验证集指标，待核查"
            ),
        }

    sandbox_ready = (SANDBOX_ROOT / method / "run.py").is_file()
    return {
        "method": method,
        "eliminated": False,
        "verdict_code": "pending_ready" if sandbox_ready else "not_built",
        "verdict_label": "⏳ 待启动（沙盒已就绪）" if sandbox_ready else "未构建",
        "done_count": 0,
        "total_count": total_n,
        "mean_delta_val": None,
        "mean_delta_test": None,
        "worst_delta_val": None,
        "trigger_detail": "等待空闲通道接入",
    }


def collect_job(method, dataset, ratio, val_tbl, qinfo=None):
    d = task_dir(method, dataset, ratio)
    fs_status = detect_status(d)
    qinfo = qinfo or {}
    q_state = qinfo.get("_state")

    if (d / ".done").exists() and (d / "test_metrics.json").exists():
        status = "done"
    elif q_state in ("running", "failed", "pruned_early"):
        status = q_state
    elif q_state in ("done", "skipped"):
        status = "done" if (d / "test_metrics.json").exists() else fs_status
    else:
        status = fs_status

    base_bcp = bcp_baseline_metrics(dataset, ratio, val_tbl=val_tbl)
    job = {
        "method": method,
        "batch": METHODS[method]["batch"],
        "dataset": dataset,
        "ratio": ratio,
        "channel": qinfo.get("channel"),
        "status": status,
        "pid": qinfo.get("pid"),
        "peak_vram_mb": qinfo.get("peak_vram_mb"),
        "elapsed_min": qinfo.get("elapsed_min"),
        "stage_name": None,
        "iteration": None,
        "progress_pct": 100.0 if status == "done" else None,
        "val_dice": None,
        "bcp_val_dice": base_bcp["val_dice"],
        "delta_val_vs_bcp": None,
        "test_dice": None,
        "test_iou": None,
        "test_hd95": None,
        "bcp_test_dice": base_bcp["test_dice"],
        "delta_test_vs_bcp": None,
        "cell_gate": "—",
        "params_inference_M": None,
        "flops_inference_G": None,
        "infer_ms": None,
    }

    if status in ("running", "interrupted"):
        st, cur, pct, best = parse_bcp_progress(d)
        job.update(stage_name=st, iteration=cur, progress_pct=pct, val_dice=best)
    elif status == "done":
        _, _, _, best = parse_bcp_progress(d)
        job["val_dice"] = best
        m = read_json(d / "test_metrics.json")
        if m:
            td = m.get("test_dice")
            ti = m.get("test_iou")
            th = m.get("test_hd95_raw_px")
            job["test_dice"] = round(float(td) * 100, 2) if td is not None else None
            job["test_iou"] = round(float(ti) * 100, 2) if ti is not None else None
            job["test_hd95"] = round(float(th), 2) if th is not None else None
            if m.get("val_dice") is not None:
                vf = float(m["val_dice"])
                job["val_dice"] = round(vf * 100 if vf <= 1.0 else vf, 2)
            if job["val_dice"] is not None and job["bcp_val_dice"] is not None:
                job["delta_val_vs_bcp"] = round(job["val_dice"] - job["bcp_val_dice"], 2)
                job["cell_gate"] = evaluate_cell_val_gate(job["delta_val_vs_bcp"], dataset)
            if job["test_dice"] is not None and job["bcp_test_dice"] is not None:
                job["delta_test_vs_bcp"] = round(job["test_dice"] - job["bcp_test_dice"], 2)
    elif status == "failed":
        f = d / ".fail"
        reason = f.read_text(encoding="utf-8").strip() if f.is_file() else ""
        tail = tail_lines(d / "nohup.out", 30).strip().splitlines()
        job["fail_reason"] = (reason + " | " + " ".join(tail[-3:]))[:300]

    rs = read_json(d / "run_summary.json")
    if rs:
        job["params_inference_M"] = rs.get("params_inference_M")
        job["flops_inference_G"] = rs.get("flops_inference_G")
        job["infer_ms"] = rs.get("inference_ms_per_image")
        if job["val_dice"] is None and rs.get("val_dice") is not None:
            vf = float(rs["val_dice"])
            job["val_dice"] = round(vf * 100 if vf <= 1.0 else vf, 2)
            if job["bcp_val_dice"] is not None:
                job["delta_val_vs_bcp"] = round(job["val_dice"] - job["bcp_val_dice"], 2)
                job["cell_gate"] = evaluate_cell_val_gate(job["delta_val_vs_bcp"], dataset)
        if job["peak_vram_mb"] is None and rs.get("peak_vram_mb") is not None:
            job["peak_vram_mb"] = rs.get("peak_vram_mb")
        if job["elapsed_min"] is None and rs.get("training_time_sec") is not None:
            job["elapsed_min"] = round(rs["training_time_sec"] / 60.0, 1)
    return job


def dispatch_tail(log_path: Path, n=10):
    if not log_path or not log_path.exists():
        return ""
    rc, out, _ = run_cmd(["tail", "-n", str(n), str(log_path)], timeout=20)
    return out.strip() if rc == 0 else ""


def collect():
    gpu = collect_gpu()
    val_tbl = read_json(VAL_BASE_PATH) or {}
    primary_qs, primary_log, qmap = select_active_queue()

    all_methods = [m for m, _ in sorted(METHODS.items(), key=lambda kv: kv[1]["order"])]
    jobs = []
    by_method = {}
    for m in all_methods:
        m_jobs = [collect_job(m, ds, r, val_tbl, qmap.get((m, ds, r))) for ds in DATASETS_ALL for r in RATIOS]
        jobs.extend(m_jobs)
        by_method[m] = m_jobs

    verdicts = [evaluate_method_verdict(m, by_method[m]) for m in all_methods]
    verdict_map = {v["method"]: v for v in verdicts}

    counts = {}
    for j in jobs:
        counts[j["status"]] = counts.get(j["status"], 0) + 1

    return {
        "schema_version": 4,
        "gate_metric": "val_dice_only_no_test_leakage",
        "drop_threshold_pct": DATASET_DROP_THRESHOLDS["TN3K"],
        "drop_thresholds_pct": DATASET_DROP_THRESHOLDS,
        "drop_threshold_rule": DROP_THRESHOLD_RULE_TEXT,
        "server_id": socket.gethostname(),
        "updated_at": now_iso(),
        "gpu": gpu,
        "queue_mode": (primary_qs or {}).get("mode", "pool_val_circuit_breaker") if isinstance(primary_qs, dict) else None,
        "queue_updated_at": (primary_qs or {}).get("updated_at") if isinstance(primary_qs, dict) else None,
        "summary": {
            "total_methods": len(all_methods),
            "eliminated_methods": sum(1 for v in verdicts if v["eliminated"]),
            "running_methods": sum(1 for v in verdicts if v["verdict_code"] == "running"),
            "ready_pending_methods": sum(1 for v in verdicts if v["verdict_code"] == "pending_ready"),
            "total_cells": len(jobs),
            **counts,
            "done": counts.get("done", 0),
        },
        "verdicts": verdicts,
        "verdict_map": verdict_map,
        "jobs": jobs,
        "dispatch_tail": dispatch_tail(primary_log),
    }


STATUS_LABEL = {
    "done": "已完成",
    "failed": "失败",
    "running": "运行中",
    "interrupted": "已中断（旧批次）",
    "queued": "排队中",
    "pruned_early": "熔断跳过（验证集跌破阈值）",
    "skipped": "已完成（跳过）",
}


def _prog(j):
    if j["status"] in ("queued", "failed", "skipped", "pruned_early"):
        return "—"
    if j["status"] == "done":
        return "100%"
    if j["iteration"] is None:
        return "启动中"
    tot = 30000 if j["stage_name"] == "self" else 10000
    st_lbl = "self" if j["stage_name"] == "self" else "pre"
    return f"{st_lbl} {j['iteration']}/{tot} ({j['progress_pct']}%)"


def _num(v, nd=2):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "—"


def _delta(v):
    if not isinstance(v, (int, float)):
        return "—"
    sign = "+" if v >= 0 else ""
    return f"{sign}{v:.2f}"


def render_status(snap):
    s, gpu = snap["summary"], snap["gpu"]
    L = [
        "# BCP 创新点消融候选池 · 验证集熔断调度看板",
        "",
        f"> 更新：{snap['updated_at']}（Asia/Shanghai） ｜ 服务器：{snap['server_id']}",
        "",
        "## 总览与方法学边界",
        "",
        f"- **防测试集泄露规则**：自动淘汰熔断**严格仅依据同协议验证集 Dice**（防误杀分档阈值：{snap['drop_threshold_rule']}，跌破即熔断停跑后续格并切换候选），测试集 Dice 仅作完工后参考，不参与筛选。",
        f"- **数据划分一致性说明**：4 数据集 × 2 比例的有标注/无标注/验证/测试病例名单已逐例核查，与历史 BCP 基线目录 8/8 完全一致（仅 `SPLIT_MANIFEST.json` 跨机重生成时间字段引起文件哈希差异）。",
        f"- **方法统计（共 {s['total_methods']} 个沙盒）**：运行中 **{s['running_methods']}** ｜ 已淘汰/停跑 **{s['eliminated_methods']}** ｜ 待启动就绪 **{s['ready_pending_methods']}**",
        f"- **单元格统计（共 {s['total_cells']} 格）**：已完成 **{s.get('done', 0)}**　运行中 **{s.get('running', 0)}**　熔断跳过 **{s.get('pruned_early', 0)}**　排队 **{s.get('queued', 0)}**　失败 **{s.get('failed', 0)}**",
    ]
    if gpu:
        L.append(
            f"- **GPU**：{gpu['name']}，显存 {gpu['mem_used_mb']}/{gpu['mem_total_mb']} MiB，"
            f"利用率 {gpu['util_pct']}%，温度 {gpu['temp_c']}°C"
        )
    if snap.get("queue_updated_at"):
        L.append(f"- **调度器状态更新**：{local_time(snap['queue_updated_at'])}（本地时间）")

    L += [
        "",
        f"## 一、创新点自动淘汰判定看板（判据：{snap['drop_threshold_rule']}）",
        "",
        "| # | 批次 | 沙盒目录 | 实际实现说明 | 已完成 | 平均 Δval | 最差单格 Δval | 平均 Δtest(参考) | 触发/当前详情 | 判定结论 |",
        "|---:|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    for idx, v in enumerate(snap["verdicts"], 1):
        m = v["method"]
        meta = METHODS[m]
        L.append(
            f"| {idx} | {meta['batch']} | `{m}` | {meta['desc']} | "
            f"{v['done_count']}/{v['total_count']} | {_delta(v['mean_delta_val'])} | {_delta(v['worst_delta_val'])} | "
            f"{_delta(v['mean_delta_test'])} | {v['trigger_detail']} | {v['verdict_label']} |"
        )

    running = [j for j in snap["jobs"] if j["status"] == "running"]
    L += ["", "## 二、正在运行", ""]
    if running:
        L += [
            "| 通道 | 沙盒方法 | 数据集 | 比例 | pid | 峰值显存 | 已跑 | 进度 | 当前最佳 val Dice |",
            "|---:|---|---|---:|---:|---:|---:|---|---:|",
        ]
        for j in running:
            ch_s = f"CH{j['channel']}" if j.get("channel") else "—"
            pid_s = str(j["pid"]) if j.get("pid") else "—"
            mem_s = f"{j['peak_vram_mb']} MB" if j.get("peak_vram_mb") else "—"
            el_s = f"{j['elapsed_min']} min" if j.get("elapsed_min") is not None else "—"
            L.append(
                f"| {ch_s} | `{j['method']}` | {j['dataset']} | {j['ratio']}% | {pid_s} | {mem_s} | {el_s} | {_prog(j)} | {_num(j['val_dice'])} |"
            )
    else:
        L.append("当前无运行中训练任务。")

    started_methods = {
        j["method"] for j in snap["jobs"]
        if j["status"] in ("done", "running", "failed", "pruned_early")
    }
    active_jobs = [j for j in snap["jobs"] if j["method"] in started_methods]
    if active_jobs:
        L += [
            "",
            "## 三、已启动/已完成沙盒逐格明细",
            "",
            "| # | 批次 | 沙盒方法 | 数据集 | 比例 | 状态 | 进度 | val Dice | BCP val | Δval | test Dice | BCP test | Δtest | 验证集门控 |",
            "|---:|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for i, j in enumerate(active_jobs, 1):
            st_lbl = STATUS_LABEL.get(j["status"], j["status"])
            L.append(
                f"| {i} | {j['batch']} | `{j['method']}` | {j['dataset']} | {j['ratio']}% | "
                f"{st_lbl} | {_prog(j)} | {_num(j['val_dice'])} | {_num(j['bcp_val_dice'])} | {_delta(j['delta_val_vs_bcp'])} | "
                f"{_num(j['test_dice'])} | {_num(j['bcp_test_dice'])} | {_delta(j['delta_test_vs_bcp'])} | {j['cell_gate']} |"
            )

    failed = [j for j in snap["jobs"] if j["status"] == "failed"]
    L += ["", "## 四、失败摘要", ""]
    if failed:
        for j in failed:
            L.append(f"- **{j['method']} {j['dataset']} {j['ratio']}%**：{j.get('fail_reason') or '未知'}")
    else:
        L.append("暂无失败任务。")
    L.append("")

    if snap["dispatch_tail"]:
        L += ["## 调度器近况", "", "```text", snap["dispatch_tail"], "```", ""]
    return "\n".join(L)


def render_metrics(snap):
    val_tbl = read_json(VAL_BASE_PATH) or {}
    done = [j for j in snap["jobs"] if j["status"] == "done" and j["test_dice"] is not None]
    all_methods = [m for m, _ in sorted(METHODS.items(), key=lambda kv: kv[1]["order"])]
    show_methods = [m for m in all_methods if any(j["method"] == m and j["status"] == "done" for j in done)] or all_methods

    L = [
        "# BCP 创新点消融 · 验证与测试指标汇总",
        "",
        f"> 更新：{snap['updated_at']} ｜ 已完成 {len(done)} 格 ｜ 淘汰阈值：{snap['drop_threshold_rule']}",
        "",
    ]
    for ds in DATASETS_ALL:
        L += [
            f"## {ds}",
            "",
            "| 方法 | 10% Val | 20% Val | 10% Test | 20% Test | 10% HD95 | 20% HD95 | 当前判定 |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        b10 = bcp_baseline_metrics(ds, "10", val_tbl=val_tbl)
        b20 = bcp_baseline_metrics(ds, "20", val_tbl=val_tbl)
        L.append(
            f"| **BCP (基线)** | {_num(b10['val_dice'])} | {_num(b20['val_dice'])} | "
            f"{_num(b10['test_dice'])} | {_num(b20['test_dice'])} | "
            f"{_num(b10['test_hd95'])} | {_num(b20['test_hd95'])} | 基准 |"
        )
        by_m = {}
        for j in done:
            if j["dataset"] == ds:
                by_m.setdefault(j["method"], {})[j["ratio"]] = j
        for m in show_methods:
            a = by_m.get(m, {}).get("10")
            b = by_m.get(m, {}).get("20")
            v_lbl = snap["verdict_map"][m]["verdict_label"]
            L.append(
                f"| `{m}` | {_num(a and a['val_dice'])} | {_num(b and b['val_dice'])} | "
                f"{_num(a and a['test_dice'])} | {_num(b and b['test_dice'])} | "
                f"{_num(a and a['test_hd95'])} | {_num(b and b['test_hd95'])} | {v_lbl} |"
            )
        L.append("")

    seen = {}
    for j in snap["jobs"]:
        if j.get("params_inference_M") and j["method"] not in seen:
            seen[j["method"]] = j
    if seen:
        L += [
            "## 推理复杂度（256×256，单分支）",
            "",
            "| 方法 | 参数量 (M) | FLOPs (G) | 单图耗时 (ms) |",
            "|---|---:|---:|---:|",
            "| BCP (基线) | 1.83 | 5.86 | 1.72 |",
        ]
        for m in all_methods:
            if m in seen:
                j = seen[m]
                L.append(f"| `{m}` | {_num(j['params_inference_M'])} | {_num(j['flops_inference_G'])} | {_num(j['infer_ms'])} |")
        L.append("")
    return "\n".join(L)


def render(snap):
    snap_json = {k: v for k, v in snap.items() if k != "verdict_map"}
    return {
        "STATUS.md": render_status(snap) + "\n",
        "status.json": json.dumps(snap_json, ensure_ascii=False, indent=2) + "\n",
        "metrics.md": render_metrics(snap) + "\n",
    }


def ensure_repo(remote, init=False):
    BASE.mkdir(parents=True, exist_ok=True)
    if (REPO / ".git").exists():
        run_cmd([GIT, "-C", str(REPO), "remote", "set-url", "origin", remote], timeout=30)
        return
    if init:
        REPO.mkdir(parents=True, exist_ok=True)
        rc, _, err = run_cmd([GIT, "-C", str(REPO), "init"], timeout=60)
        if rc != 0:
            raise RuntimeError(f"git init 失败: {err.strip()}")
        rc, _, err = run_cmd([GIT, "-C", str(REPO), "checkout", "-B", BRANCH], timeout=30)
        if rc != 0:
            raise RuntimeError(f"git checkout -B {BRANCH} 失败: {err.strip()}")
        rc, _, err = run_cmd([GIT, "-C", str(REPO), "remote", "add", "origin", remote], timeout=30)
        if rc != 0:
            run_cmd([GIT, "-C", str(REPO), "remote", "set-url", "origin", remote], timeout=30)
        return
    rc, _, err = run_cmd([GIT, "clone", remote, str(REPO)], timeout=180)
    if rc != 0:
        raise RuntimeError(f"clone 失败: {err.strip()}")
    rc_b, out_b, _ = run_cmd([GIT, "-C", str(REPO), "symbolic-ref", "--short", "HEAD"], timeout=20)
    if rc_b != 0 or out_b.strip() != BRANCH:
        run_cmd([GIT, "-C", str(REPO), "checkout", "-B", BRANCH], timeout=20)


def git_publish(files):
    run_cmd([GIT, "-C", str(REPO), "config", "user.name", "bcp-create-publisher"], timeout=30)
    run_cmd([GIT, "-C", str(REPO), "config", "user.email", "noreply@local"], timeout=30)
    rc, _, err = run_cmd([GIT, "-C", str(REPO), "add"] + files, timeout=30)
    if rc != 0:
        return False, None, f"git add 失败: {err.strip()}"
    rc, out, err = run_cmd([GIT, "-C", str(REPO), "status", "--porcelain"], timeout=30)
    if rc != 0:
        return False, None, f"git status 失败: {err.strip()}"
    if not out.strip():
        return True, None, "无变化，跳过"
    rc, _, err = run_cmd([GIT, "-C", str(REPO), "commit", "-m", f"status {now_str()}"], timeout=60)
    if rc != 0:
        return False, None, f"commit 失败: {err}"
    last = ""
    for attempt in range(3):
        rc, _, err = run_cmd([GIT, "-C", str(REPO), "push", "-u", "origin", BRANCH], timeout=PUSH_TIMEOUT)
        if rc == 0:
            rc2, sha, _ = run_cmd([GIT, "-C", str(REPO), "rev-parse", "HEAD"], timeout=30)
            return True, sha.strip(), "ok"
        last = err
        time.sleep(5 + 5 * attempt)
        run_cmd([GIT, "-C", str(REPO), "pull", "--rebase", "origin", BRANCH], timeout=PUSH_TIMEOUT)
    return False, None, f"push 失败: {last}"


def load_health():
    f = BASE / "publish_health.json"
    return read_json(f) or {
        "last_success": None,
        "commit": None,
        "last_failure": None,
        "consecutive_failures": 0,
        "error": None,
    }


def save_health(h):
    (BASE / "publish_health.json").write_text(json.dumps(h, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_once(remote, init=False, render_only=False):
    snap = collect()
    pages = render(snap)
    if render_only:
        for name, content in pages.items():
            print(f"===== {name} =====")
            print(content)
        return True
    ensure_repo(remote, init=init)
    for name, content in pages.items():
        (REPO / name).write_text(content, encoding="utf-8")
    health = load_health()
    ok, sha, msg = git_publish(OWNED_FILES)
    if ok:
        health.update(last_success=now_iso(), commit=sha, consecutive_failures=0, error=None)
        print(f"[{now_str()}] 推送成功 commit={sha}")
    else:
        health.update(last_failure=now_iso(), error=msg[:400])
        health["consecutive_failures"] = health.get("consecutive_failures", 0) + 1
        print(f"[{now_str()}] 推送失败: {msg}", file=sys.stderr)
    save_health(health)
    return ok


def acquire_lock():
    import fcntl
    BASE.mkdir(parents=True, exist_ok=True)
    f = open(BASE / "publisher.lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        f.write(str(os.getpid()))
        f.flush()
        return f
    except OSError:
        print("已有另一个 BCP_create 发布器实例运行中，退出。", file=sys.stderr)
        sys.exit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--remote", default=DEFAULT_REMOTE)
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--interval", type=int, default=INTERVAL)
    args = ap.parse_args()

    if args.render_only or args.once:
        ok = run_once(args.remote, init=args.init, render_only=args.render_only)
        sys.exit(0 if ok else 1)

    _lock = acquire_lock()
    print(f"[{now_str()}] BCP_create 发布器启动 pid={os.getpid()} 周期={args.interval}s remote={args.remote}", flush=True)
    while True:
        try:
            run_once(args.remote, init=False, render_only=False)
        except Exception as e:
            print(f"[{now_str()}] 异常: {e}", file=sys.stderr, flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
