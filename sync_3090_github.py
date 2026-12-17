#!/usr/bin/env python3
"""RTX 3090 Live GitHub Publisher & Metrics Mirror Daemon.

100% read-only on `/home/zyf/Desktop/第二方向/基线/创新点/`:
  1. Updates `Cc-zyf/BCP_create` (`STATUS.md`, `metrics.md`, `status.json`) every `--interval` sec,
     preserving ALL 18 historical + 3rd-innovation sandboxes (#1–#18) without overwriting Batch 1/2.
  2. Incrementally mirrors code + newly completed `.done` JSON metrics (NO *.pth / logs / images)
     plus master paper tables and updated `LIVE_STATUS.md` to `Cc-zyf/second` ONLY when content changes.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

INNOV_DIR = Path(__file__).resolve().parent
ROOT_DIR = INNOV_DIR.parents[1]
BCP_CREATE_REPO = ROOT_DIR / "training-status-bcp-create/repo"
SECOND_REPO = ROOT_DIR / "second-repo"
LOCK_PATH = INNOV_DIR / "sync_3090_github.lock"

BCP_CREATE_REMOTE = "git@github.com:Cc-zyf/BCP_create.git"
SECOND_REMOTE = "git@github.com:Cc-zyf/second.git"
BRANCH = "main"
TAG = "seedfix-r1"
TZ = timezone(timedelta(hours=8))

DATASETS = ("BUSI", "DDTI", "TN3K", "BUSI-WHU")
RATIOS = ("10", "20")
CELLS = [(ds, r) for ds in DATASETS for r in RATIOS]

# Complete ordered 18-method registry (#1-#18): original 13 Batch-1/2 + combo + 3rd-innovation sandboxes
ALL_METHODS = [
    ("only_MLSD",             "第一批(已停)", "多尺度局部-周围差分特征块 (MLSD)"),
    ("only_CFAF",             "第一批(已停)", "跨尺度双向互导与特征仲裁融合头 (CFAF)"),
    ("only_FSPC",             "第一批(已停)", "前景-外围环带三元原型校准块 (FSPC)"),
    ("only_ConfMixSup",       "第二批 #1",    "单视图置信度降权简版（同步加权 Dice+CE）"),
    ("ctrl_SpatialStrong",    "第二批 对照",  "配对对照：普通空域强弱增强（与 #4 同混合/预算）"),
    ("only_WSP_Dual",         "第二批 #4",    "小波子带结构保持强弱双流（Haar LL/高频分离）"),
    ("only_HIP_BCP",          "第二批 #2",    "前景完整性引导的固定面积随机矩形双向混合"),
    ("only_UMS_BCP",          "第二批 #3",    "目标尺度自适应多粒度金字塔块切换"),
    ("only_DACR_Head",        "第二批 #7",    "多尺度空洞上下文零初始化范围修正头（aux=0）"),
    ("only_FeatDrop",         "第二批 #6",    "共享解码器瓶颈特征双掩码扰动（单向一致性）"),
    ("only_WFD_Skip",         "第二批 #8",    "小波频空解耦跳连注意力块（零初始化残差）"),
    ("only_DualStrong",       "第二批 #5",    "异质双强视图协同一致性"),
    ("only_DC_UNet",          "第二批 #9",    "结构隔离双路径凸组合网络"),
    ("combo_DualStrong_DACR", "组合验证 #1",  "DualStrong(#5) + DACR_Head(#7) 二合一组合"),
    ("combo_SDM_AuxOnly",     "第三点消融",   "组合基线 + 几何距离分支（仅多任务监督）"),
    ("combo_SDM_Rect",        "第三点 #1",    "组合基线 + 几何距离冲突伪标签校正"),
    ("combo_StripCtx_Bot",    "第三点 #2",    "组合基线 + 瓶颈零初始化条带上下文块"),
    ("combo_FreqAmp_Mix",     "第三点 #3",    "组合基线 + 单流低频振幅混合"),
    ("combo_SDM_NormalSample","第三点 v2",    "组合基线 + 对称距离引导边界内外法向采样 (SDNS)"),
    ("only_SDM_NormalSample", "创新点 #3 (单模块)", "BCP 基线 + 对称距离引导边界内外法向采样 (SDNS)"),
    ("combo_DualStrong_SDM_NormalSample", "插拔消融 (v1+v3)", "DualStrong(#1) + 对称距离法向采样 SDNS(#3)，不含 DACR_Head"),
    ("combo_DACR_SDM_NormalSample",       "插拔消融 (v2+v3)", "DACR_Head(#2) + 对称距离法向采样 SDNS(#3)，不含 DualStrong"),
    ("combo_FPBG_Proto",                  "第三点 v3-A (FPBG)", "组合基线 + 前景与环带易混背景多原型引导 (FPBG, K=4)"),
    ("combo_SDM_SemGate",                 "第三点 v3-B (SemGate)", "组合基线 + 语义门控边界法向采样 (SDM-SemGate)"),
]

ACTIVE_INNOV_METHODS = {
    "combo_SDM_Rect",
    "combo_StripCtx_Bot",
    "combo_FreqAmp_Mix",
    "combo_SDM_AuxOnly",
    "combo_SDM_NormalSample",
    "only_SDM_NormalSample",
    "combo_DualStrong_SDM_NormalSample",
    "combo_DACR_SDM_NormalSample",
    "combo_FPBG_Proto",
    "combo_SDM_SemGate",
    "combo_DualStrong_DACR",
    "only_DualStrong",
    "only_DACR_Head",
    "ctrl_SpatialStrong",
}
THIRD_INNOV_METHODS = {"combo_SDM_Rect", "combo_StripCtx_Bot", "combo_FreqAmp_Mix", "combo_SDM_AuxOnly", "combo_SDM_NormalSample", "combo_FPBG_Proto", "combo_SDM_SemGate"}
ABLATION_NO_PRUNE_METHODS = {
    "only_SDM_NormalSample",
    "combo_DualStrong_SDM_NormalSample",
    "combo_DACR_SDM_NormalSample",
}
BATCH1_METHODS = {"only_MLSD", "only_CFAF", "only_FSPC"}

DROP_THRESHOLDS = {"BUSI": 1.50, "DDTI": 1.50, "TN3K": 1.00, "BUSI-WHU": 1.00}
ITER_RE = re.compile(r"iteration\s+(\d+)\s*:")


def now_str() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %z")


def run_git(repo: Path, args, check=True, timeout=120):
    res = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, timeout=timeout,
    )
    if check and res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {repo} (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")
    return res


def ensure_repo_synced(repo: Path, remote: str):
    if not (repo / ".git").is_dir():
        repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH, remote, str(repo)], check=True, timeout=180)
    run_git(repo, ["config", "user.name", "Cc-zyf"], check=False)
    run_git(repo, ["config", "user.email", "Cc-zyf@users.noreply.github.com"], check=False)
    run_git(repo, ["remote", "set-url", "origin", remote], check=False)
    run_git(repo, ["fetch", "origin", BRANCH], check=True)
    run_git(repo, ["checkout", "-B", BRANCH, f"origin/{BRANCH}"], check=True)


def get_gpu_summary() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit", "--format=csv,noheader"],
            text=True, timeout=10,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return f"{parts[0]}，显存 {parts[1]}/{parts[2]}，利用率 {parts[3]}，温度 {parts[4]}°C，功耗 {parts[5]}/{parts[6]}"
    except Exception:
        return "GPU telemetry unavailable"


def _pct(v):
    if v is None:
        return None
    fv = float(v)
    return fv * 100.0 if fv <= 1.0 else fv


def load_bcp_baselines():
    bcp_val, bcp_test, bcp_hd = {}, {}, {}
    bv_p = INNOV_DIR / "bcp_val_baseline.json"
    if bv_p.is_file():
        raw = json.loads(bv_p.read_text(encoding="utf-8"))
        for ds in DATASETS:
            for r in RATIOS:
                v = raw.get(ds, {}).get(r)
                if isinstance(v, dict):
                    v = v.get("val_dice", v.get("val_dice_pct", v.get("val")))
                if v is not None:
                    bcp_val[(ds, r)] = _pct(v)
    for ds, r in CELLS:
        p = ROOT_DIR / "对比/BCP/result" / ds / f"{r}pct/seed1337" / TAG / "test_metrics.json"
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            bcp_test[(ds, r)] = _pct(d.get("test_dice"))
            if d.get("test_hd95_raw_px") is not None:
                bcp_hd[(ds, r)] = float(d["test_hd95_raw_px"])
            if (ds, r) not in bcp_val and d.get("val_dice") is not None:
                bcp_val[(ds, r)] = _pct(d.get("val_dice"))
    return bcp_val, bcp_test, bcp_hd


def load_combo_baselines():
    c_val, c_test, c_hd = {}, {}, {}
    for ds, r in CELLS:
        p = INNOV_DIR / "combo_DualStrong_DACR/result" / ds / f"{r}pct/seed1337" / TAG / "test_metrics.json"
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            c_val[(ds, r)] = _pct(d.get("val_dice"))
            c_test[(ds, r)] = _pct(d.get("test_dice"))
            c_hd[(ds, r)] = float(d["test_hd95_raw_px"])
    return c_val, c_test, c_hd


def parse_live_cell_progress(cell_dir: Path):
    nohup = cell_dir / "nohup.out"
    if not nohup.is_file():
        return "启动中", None
    txt = nohup.read_text(encoding="utf-8", errors="ignore")
    phase = "self" if ("start self_training" in txt.lower() or "start self-training" in txt.lower()) else "pre"
    iters = ITER_RE.findall(txt)
    cur_it = int(iters[-1]) if iters else 0
    total_it = 30000 if phase == "self" else 10000
    pct = min(100.0, ((10000 + cur_it) if phase == "self" else cur_it) * 100.0 / 40000.0)
    bv = None
    bvf = cell_dir / "self_train/best_val.txt"
    if bvf.is_file():
        try:
            bv = _pct(float(bvf.read_text(encoding="utf-8").strip()))
        except Exception:
            pass
    return f"{phase} {cur_it}/{total_it} ({pct:.1f}%)", bv


def _parse_metrics_json(tm_p: Path):
    d = json.loads(tm_p.read_text(encoding="utf-8"))
    return {
        "val": _pct(d.get("val_dice")),
        "test": _pct(d.get("test_dice")),
        "iou": _pct(d.get("test_iou")) if d.get("test_iou") is not None else None,
        "hd95": float(d["test_hd95_raw_px"]),
    }


def load_method_cell_metrics(method: str, ds: str, r: str):
    """Read completed cell metrics from active INNOV_DIR first (.done required), then archived SECOND_REPO."""
    od = INNOV_DIR / method / "result" / ds / f"{r}pct/seed1337" / TAG
    tm_p = od / "test_metrics.json"
    if (od / ".done").is_file() and tm_p.is_file():
        return _parse_metrics_json(tm_p)
    sec_tm = SECOND_REPO / "基线" / method / "result" / ds / f"{r}pct/seed1337" / TAG / "test_metrics.json"
    if sec_tm.is_file():
        return _parse_metrics_json(sec_tm)
    return None


def _extract_complexity_from_summary(rs_p: Path):
    try:
        d = json.loads(rs_p.read_text(encoding="utf-8"))
        c = d.get("complexity", d)
        pm = c.get("params_inference_M", c.get("params_M"))
        fg = c.get("flops_inference_G", c.get("flops_G"))
        ms = c.get("inference_ms_per_image", c.get("ms_per_image"))
        if pm is not None or fg is not None or ms is not None:
            return pm, fg, ms
    except Exception:
        pass
    return None


def load_method_complexity(method: str):
    candidates = [INNOV_DIR / method / "result", SECOND_REPO / "基线" / method / "result"]
    if method == "BCP":
        candidates = [ROOT_DIR / "对比/BCP/result"]
    for root in candidates:
        if not root.is_dir():
            continue
        for rs_p in sorted(root.rglob("run_summary.json")):
            comp = _extract_complexity_from_summary(rs_p)
            if comp is not None:
                return comp
    return None


def compute_method_verdict(method: str, done_rows, bcp_val, active_map, pruned_map):
    n_done = len(done_rows)
    dvals = []
    worst_ds, worst_r, worst_dv = None, None, None
    first_breach = None
    for ds, r, dm in done_rows:
        v = dm.get("val")
        bv = bcp_val.get((ds, r))
        if v is None or bv is None:
            continue
        dv = v - bv
        dvals.append(dv)
        if worst_dv is None or dv < worst_dv:
            worst_ds, worst_r, worst_dv = ds, r, dv
        thr = DROP_THRESHOLDS.get(ds, 1.00)
        if (-dv) > thr and first_breach is None:
            first_breach = f"{ds} {r}%: val={v:.2f} vs BCP val={bv:.2f} (掉 {-dv:.2f}% > {thr:.2f}%)"

    mean_dv = (sum(dvals) / len(dvals)) if dvals else None

    if method in THIRD_INNOV_METHODS:
        if method in pruned_map:
            return f"❌ 熔断 ({pruned_map[method]})", f"{pruned_map[method]}"
        if any(am == method for am, _, _ in active_map):
            act_cells = [f"{ds} {r}%" for am, ds, r in active_map if am == method]
            return "🏃 运行中", f"正在跑 {', '.join(act_cells)}"
        if n_done == 8:
            if worst_dv is not None and worst_dv > 0:
                return "🌟 全格正增益完赛", f"val 最差 {worst_ds} {worst_r}% ({worst_dv:+.2f}%)"
            return "✅ 8/8 完赛", f"val 最差 {worst_ds} {worst_r}% ({worst_dv:+.2f}%)" if worst_dv is not None else "8/8 完赛"
        return "⏳ 待启动（沙盒已就绪）", "等待空闲通道接入"

    if method in ABLATION_NO_PRUNE_METHODS:
        if any(am == method for am, _, _ in active_map):
            act_cells = [f"{ds} {r}%" for am, ds, r in active_map if am == method]
            return "🏃 运行中", f"正在跑 {', '.join(act_cells)}（已完成 {n_done}/8）"
        if n_done == 8:
            if worst_dv is not None and worst_dv > 0:
                return "🌟 全格正增益完赛", f"val 最差 {worst_ds} {worst_r}% ({worst_dv:+.2f}%)"
            return "✅ 8/8 完赛（插拔消融）", f"val 最差 {worst_ds} {worst_r}% ({worst_dv:+.2f}%)" if worst_dv is not None else "8/8 完赛（插拔消融）"
        if n_done > 0:
            return "⏳ 排队中（插拔消融）", f"已完成 {n_done}/8，等待空闲通道"
        return "⏳ 排队中（插拔消融）", "沙盒已就绪，等待空闲通道接入"

    if method in BATCH1_METHODS:
        detail = f"已归档（含 {n_done} 格诊断结果）"
        if worst_dv is not None:
            detail = f"val 最差 {worst_ds} {worst_r}% ({worst_dv:+.2f}%)"
        return "📦 第一批归档（已停）", detail

    if method in pruned_map:
        return f"❌ 淘汰（{pruned_map[method]}）", pruned_map[method]

    if first_breach is not None:
        return "❌ 淘汰（验证集单格跌破阈值，熔断后续）", first_breach

    if n_done == 0:
        if any(am == method for am, _, _ in active_map):
            return "🏃 运行中", "正在训练"
        return "⏳ 待启动（沙盒已就绪）", "等待空闲通道接入"

    if n_done == 8:
        if mean_dv is not None and mean_dv <= 0:
            return "❌ 淘汰（8 格验证均值未涨分）", f"8 格 val 均值 Δ={mean_dv:+.2f}% ≤ 0"
        if worst_dv is not None and worst_dv > 0:
            return "🌟 全格验证集正增益通过", f"val 最差 {worst_ds} {worst_r}% ({worst_dv:+.2f}%)"
        return "✅ 通过（8/8 齐全且未触发验证集熔断）", f"val 最差 {worst_ds} {worst_r}% ({worst_dv:+.2f}%)"

    if any(am == method for am, _, _ in active_map):
        return "🏃 运行中", f"已完成 {n_done}/8"
    return "⏸️ 部分完成", f"已完成 {n_done}/8"




METHODS_50PCT = [
    ("Ours",         "Wave 1 (创新定稿)", "combo_SDM_NormalSample (DualStrong + DACR + SDNS)", ROOT_DIR / "基线/创新点/combo_SDM_NormalSample/result"),
    ("BCP",          "Wave 1 (基线对比)", "BCP (CVPR 2023)", ROOT_DIR / "对比/BCP/result"),
    ("ABD",          "Wave 2 (强 SOTA)",  "ABD (CVPR 2024)", ROOT_DIR / "对比/ABD/result"),
    ("AD-MT",        "Wave 2 (强 SOTA)",  "AD-MT (ECCV 2024)", ROOT_DIR / "对比/AD-MT-main/result"),
    ("beta-FFT",     "Wave 2 (强 SOTA)",  "beta-FFT (2025)", ROOT_DIR / "对比/beta-FFT-main/result"),
    ("UNet_SupOnly", "Wave 3 (有监督)",   "UNet-SupOnly (50% 标注下界)", ROOT_DIR / "对比/UNet_SupOnly/result"),
    ("MeanTeacher",  "Wave 3 (经典 SSL)", "MeanTeacher (NeurIPS 2017)", ROOT_DIR / "对比/MeanTeacher_SSL4MIS/result"),
    ("UA-MT",        "Wave 3 (经典 SSL)", "UA-MT (MICCAI 2019)", ROOT_DIR / "对比/UA-MT-master/result"),
    ("ICT",          "Wave 3 (经典 SSL)", "ICT (2022)", ROOT_DIR / "对比/ICT/result"),
    ("MC-Net+",      "Wave 3 (经典 SSL)", "MC-Net+ (MedIA 2022)", ROOT_DIR / "对比/MC-Net/result"),
    ("URPC",         "Wave 3 (经典 SSL)", "URPC (MedIA 2022)", ROOT_DIR / "对比/SSL4MIS/result"),
    ("CPS",          "Wave 3 (经典 SSL)", "CPS (CVPR 2021)", ROOT_DIR / "对比/CPS_TorchSemiSeg/result"),
]


def _read_50pct_cell(res_root: Path, ds: str):
    od = res_root / ds / "50pct/seed1337" / TAG
    tm_p = od / "test_metrics.json"
    if not ((od / ".done").is_file() and tm_p.is_file()):
        return None
    try:
        d = json.loads(tm_p.read_text(encoding="utf-8"))
    except Exception:
        return None
    vd = d.get("val_dice", d.get("best_val_dice"))
    td = d.get("test_dice")
    ti = d.get("test_iou")
    th = d.get("test_hd95_raw_px", d.get("test_hd95"))
    return {
        "val": _pct(vd) if vd is not None else None,
        "test": _pct(td) if td is not None else None,
        "iou": _pct(ti) if ti is not None else None,
        "hd95": float(th) if th is not None else None,
    }


def _read_50pct_progress(res_root: Path, ds: str) -> str:
    od = res_root / ds / "50pct/seed1337" / TAG
    has_two_stage = (od / "pre_train").is_dir() or (od / "pre_model").is_dir()
    in_self = (od / "pre_train/.pre_done").is_file() or bool(list((od / "self_train").glob("*.pth"))) if (od / "self_train").is_dir() else False
    for fn in ("train.log", "nohup.out"):
        lp = od / fn
        if lp.is_file():
            try:
                full_txt = lp.read_text(encoding="utf-8", errors="replace")
                if not in_self and re.search(r"Start self_training|start self-training|pre-training finished", full_txt, re.I):
                    in_self = True
                phase = "self" if in_self else ("pre" if has_two_stage else "train")
                for l in reversed(full_txt.splitlines()[-80:]):
                    m_it = re.search(r"iteration\s+(\d+)", l)
                    if m_it:
                        return f"{phase} iter {m_it.group(1)}"
            except Exception:
                pass
    return "运行中"


def build_50pct_report(ts: str):
    q_p = ROOT_DIR / "run_50pct_queue_status.json"
    q_st = json.loads(q_p.read_text(encoding="utf-8")) if q_p.is_file() else {}
    active_list = q_st.get("active", [])
    active_map = {(a["method"], a["dataset"]): a for a in active_list}
    pending_list = q_st.get("pending", [])
    failed_list = q_st.get("failed", [])
    res_map = {m: rr for m, _, _, rr in METHODS_50PCT}

    cell_metrics = {}
    total_done = 0
    for m, _, _, rr in METHODS_50PCT:
        cell_metrics[m] = {}
        for ds in DATASETS:
            rec = _read_50pct_cell(rr, ds)
            if rec is not None:
                cell_metrics[m][ds] = rec
                total_done += 1

    bcp_cells = cell_metrics.get("BCP", {})
    bcp_complete = len(bcp_cells) == len(DATASETS)
    bcp_mean = sum(bcp_cells[d]["test"] for d in bcp_cells if bcp_cells[d]["test"] is not None) / len(bcp_cells) if bcp_cells else None

    lines = [
        "# 第二方向 · 50% 标注全量对比实验实时看板 (`STATUS_50PCT.md`)",
        "",
        f"> **更新时间**：`{ts}` ｜ **主机**：`{socket.gethostname()}`",
        f"> **显卡状态**：{get_gpu_summary()}",
        f"> **队列总进度**：已完成 **{total_done} / 48** ｜ 运行中 **{len(active_list)}** ｜ 排队 **{len(pending_list)}** ｜ 失败 **{len(failed_list)}**",
        "> **划分协议**：四库严格嵌套 50% 划分（`BUSI 259`、`DDTI 255`、`TN3K 1152`、`BUSI-WHU 324` 良恶性分层），`seed=1337`，`tag=seedfix-r1`，`256×256`。",
        "",
        "---",
        "",
        "## 一、当前正在运行的 50% 训练任务",
        "",
    ]
    if active_list:
        lines.extend([
            "| 方法 | 数据集 | PID | 已运行 | 实时步数 |",
            "|---|---|---:|---:|---|",
        ])
        for a in active_list:
            m, ds = a["method"], a["dataset"]
            prog = _read_50pct_progress(res_map[m], ds) if m in res_map else "运行中"
            lines.append(f"| `{m}` | {ds} | `{a.get('pid')}` | {a.get('elapsed_min', 0):.1f}m | {prog} |")
    else:
        lines.append("> 当前无正在运行的 50% 任务。")

    lines.extend([
        "",
        "---",
        "",
        "## 二、12 方法 × 4 数据集 · 50% Test Dice (%) 汇总排行",
        "",
        "| 波次 | 方法 | 说明 | 进度 | BUSI 50% | DDTI 50% | TN3K 50% | B-WHU 50% | 均值 Dice | 均值 IoU | 均值 HD95 | Δ vs BCP |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m, wave, desc, _ in METHODS_50PCT:
        done_c = cell_metrics[m]
        n_d = len(done_c)
        ds_strs = []
        for ds in DATASETS:
            if ds in done_c and done_c[ds]["test"] is not None:
                ds_strs.append(f"{done_c[ds]['test']:.2f}")
            elif (m, ds) in active_map:
                ds_strs.append("🏃")
            else:
                ds_strs.append("⏳")
        if n_d > 0:
            md = sum(done_c[d]["test"] for d in done_c if done_c[d]["test"] is not None) / n_d
            ious = [done_c[d]["iou"] for d in done_c if done_c[d]["iou"] is not None]
            hds = [done_c[d]["hd95"] for d in done_c if done_c[d]["hd95"] is not None]
            mi_s = f"{sum(ious)/len(ious):.2f}" if ious else "—"
            mh_s = f"{sum(hds)/len(hds):.2f}" if hds else "—"
            md_s = f"{md:.2f}"
            common = [d for d in done_c if d in bcp_cells and done_c[d]["test"] is not None and bcp_cells[d]["test"] is not None]
            if m == "BCP":
                dv_s = "+0.00"
            elif common:
                dv = sum(done_c[d]["test"] - bcp_cells[d]["test"] for d in common) / len(common)
                dv_s = f"{dv:+.2f}%"
            else:
                dv_s = "—"
        else:
            md_s = mi_s = mh_s = dv_s = "—"
        m_disp = f"**`{m}`**" if m == "Ours" else f"`{m}`"
        lines.append(
            f"| {wave} | {m_disp} | {desc} | {n_d}/4 | {ds_strs[0]} | {ds_strs[1]} | {ds_strs[2]} | {ds_strs[3]} | {md_s} | {mi_s} | {mh_s} | {dv_s} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 三、全量 48 格逐格明细（Val / Test Dice / IoU / HD95）",
        "",
        "| 方法 | 数据集 | 状态 | Val Dice | Test Dice | Δ vs BCP | Test IoU | Test HD95 (px) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for m, _, _, rr in METHODS_50PCT:
        for ds in DATASETS:
            rec = cell_metrics[m].get(ds)
            if rec is not None:
                v_s = f"{rec['val']:.2f}" if rec["val"] is not None else "—"
                t_s = f"{rec['test']:.2f}" if rec["test"] is not None else "—"
                i_s = f"{rec['iou']:.2f}" if rec["iou"] is not None else "—"
                h_s = f"{rec['hd95']:.2f}" if rec["hd95"] is not None else "—"
                b_rec = bcp_cells.get(ds)
                if m == "BCP":
                    d_s = "+0.00"
                elif b_rec and b_rec["test"] is not None and rec["test"] is not None:
                    d_s = f"{rec['test'] - b_rec['test']:+.2f}%"
                else:
                    d_s = "—"
                st_s = "✅ 完赛"
            elif (m, ds) in active_map:
                v_s = t_s = i_s = h_s = d_s = "—"
                st_s = f"🏃 {_read_50pct_progress(rr, ds)}"
            else:
                v_s = t_s = i_s = h_s = d_s = "—"
                st_s = "⏳ 排队中"
            lines.append(f"| `{m}` | {ds} | {st_s} | {v_s} | {t_s} | {d_s} | {i_s} | {h_s} |")

    json_obj = {
        "updated_at": ts,
        "ratio": "50%",
        "total_cells": 48,
        "done_cells": total_done,
        "queue": q_st,
        "results": cell_metrics,
    }
    return "\n".join(lines) + "\n", json_obj


def publish_bcp_create_once():
    ensure_repo_synced(BCP_CREATE_REPO, BCP_CREATE_REMOTE)
    if not (SECOND_REPO / "基线").is_dir():
        ensure_repo_synced(SECOND_REPO, SECOND_REMOTE)
    bcp_val, bcp_test, bcp_hd = load_bcp_baselines()
    c_val, c_test, c_hd = load_combo_baselines()

    st_p = INNOV_DIR / "run_top3_3090_status.json"
    q_st = json.loads(st_p.read_text(encoding="utf-8")) if st_p.is_file() else {}
    active_map = {(a["method"], a["dataset"], str(a["ratio"])): a for a in q_st.get("active", [])}
    pruned_map = q_st.get("pruned_methods", {})
    gpu_str = get_gpu_summary()
    host = socket.gethostname()
    ts = now_str()

    # Collect metrics for all 18 methods
    all_records = []
    total_done_cells = 0
    for idx, (m, batch, desc) in enumerate(ALL_METHODS, start=1):
        done_rows = []
        cell_map = {}
        for ds, r in CELLS:
            dm = load_method_cell_metrics(m, ds, r)
            if dm is not None:
                done_rows.append((ds, r, dm))
                cell_map[(ds, r)] = dm
        total_done_cells += len(done_rows)
        verdict, trigger_detail = compute_method_verdict(m, done_rows, bcp_val, active_map, pruned_map)
        all_records.append({
            "idx": idx,
            "method": m,
            "batch": batch,
            "desc": desc,
            "done_rows": done_rows,
            "cell_map": cell_map,
            "verdict": verdict,
            "detail": trigger_detail,
        })

    # Build STATUS.md preserving all #1-#22 methods + live 3090 tasks + detailed tables
    lines = [
        "# BCP 创新点全量消融与 3090 实时调度看板 (`#1～#22` 完整保留 + 第三创新点与插拔消融实时更新)",
        "",
        f"> 更新：{ts} ｜ 服务器：`{host}`（RTX 3090）",
        f"> **GPU**：{gpu_str}",
        f"> **防测试集泄露熔断规则**：严格仅依据验证集 Dice 判定（v1: BUSI/DDTI > 1.50%, TN3K/BUSI-WHU > 1.00% ｜ v2 `SDNS`: 全库 ≥ 1.00% ｜ 插拔消融 `#20–#22` 豁免熔断）。",
        f"> **全量累计完赛**：22 个沙盒共 **{total_done_cells}** 个完成格 ｜ **3090 队列**：已完成 **{q_st.get('completed_count', 0)}** ｜ 运行中 **{len(active_map)}** ｜ 排队 **{q_st.get('pending_count', 0)}** ｜ 失败 **{len(q_st.get('failed', []))}** ｜ 熔断/停跑 **{len(pruned_map)}**",
        "",
        "## 一、全量创新点消融判定看板（#1～#22，原第一/二批完整保留 + 3090 第三创新点与插拔消融追加）",
        "",
        "| # | 批次 | 沙盒目录 | 实际实现说明 | 已完成 | 平均 Δval(vs BCP) | 最差单格 Δval | 平均 Δtest(vs BCP) | 触发/当前详情 | 判定结论 |",
        "|---:|---|---|---|---:|---:|---:|---:|---|---|",
    ]

    summary_json = {"updated_at": ts, "host": host, "gpu": gpu_str, "total_done_cells": total_done_cells, "queue": q_st, "methods": {}}

    for rec in all_records:
        m = rec["method"]
        done_rows = rec["done_rows"]
        n_done = len(done_rows)
        dv_list = [x[2]["val"] - bcp_val[(x[0], x[1])] for x in done_rows if x[2]["val"] is not None and (x[0], x[1]) in bcp_val]
        dt_list = [x[2]["test"] - bcp_test[(x[0], x[1])] for x in done_rows if x[2]["test"] is not None and (x[0], x[1]) in bcp_test]
        dv_s = f"{sum(dv_list)/len(dv_list):+.2f}%" if dv_list else "—"
        worst_s = f"{min(dv_list):+.2f}%" if dv_list else "—"
        dt_s = f"{sum(dt_list)/len(dt_list):+.2f}%" if dt_list else "—"
        lines.append(
            f"| {rec['idx']} | {rec['batch']} | `{m}` | {rec['desc']} | {n_done}/8 | {dv_s} | {worst_s} | {dt_s} | {rec['detail']} | {rec['verdict']} |"
        )
        summary_json["methods"][m] = {
            "order": rec["idx"],
            "batch": rec["batch"],
            "done": n_done,
            "status": rec["verdict"],
            "detail": rec["detail"],
            "cells": {f"{ds}_{r}pct": dm for ds, r, dm in done_rows},
        }

    lines.extend([
        "",
        "## 二、当前 RTX 3090 正在运行任务",
        "",
        "| 沙盒 | 数据集 | 比例 | PID | 运行时长 | 当前进度 | 当前最佳 Val (%) | 组合基线 Val (%) |",
        "|---|---|---:|---:|---:|---|---:|---:|",
    ])
    if active_map:
        for (m, ds, r), info in active_map.items():
            cdir = INNOV_DIR / m / "result" / ds / f"{r}pct/seed1337" / TAG
            prog, bv = parse_live_cell_progress(cdir)
            bv_s = f"{bv:.2f}" if bv is not None else "—"
            cv_s = f"{c_val.get((ds, r), 0.0):.2f}"
            lines.append(f"| `{m}` | {ds} | {r}% | `{info['pid']}` | {info.get('elapsed_min', 0):.1f}m | {prog} | {bv_s} | {cv_s} |")
    else:
        lines.append("| — | 当前无运行中任务 | — | — | — | — | — | — |")

    lines.extend([
        "",
        "## 三、第三创新点三强逐格明细（对比组合基线 `combo_DualStrong_DACR`）",
        "",
        "| 沙盒 | 数据集 | 比例 | 状态 | Val (%) | 组合基线 Val | Δval | Test (%) | 组合基线 Test | Δtest | IoU (%) | HD95 | ΔHD95 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m in ("combo_FPBG_Proto", "combo_SDM_SemGate", "combo_SDM_NormalSample", "combo_SDM_Rect", "combo_StripCtx_Bot", "combo_FreqAmp_Mix"):
        for ds, r in CELLS:
            dm = load_method_cell_metrics(m, ds, r)
            cv = c_val.get((ds, r), 0.0)
            ct = c_test.get((ds, r), 0.0)
            ch = c_hd.get((ds, r), 0.0)
            if dm is not None:
                v, t, i, h = dm["val"], dm["test"], dm["iou"], dm["hd95"]
                v_s = f"{v:.2f}" if v is not None else "—"
                dv_s = f"{v-cv:+.2f}%" if v is not None else "—"
                i_s = f"{i:.2f}" if i is not None else "—"
                lines.append(
                    f"| `{m}` | {ds} | {r}% | ✅ 完赛 | {v_s} | {cv:.2f} | {dv_s} | "
                    f"{t:.2f} | {ct:.2f} | {t-ct:+.2f}% | {i_s} | {h:.2f} | {h-ch:+.2f} |"
                )
            elif (m, ds, r) in active_map:
                cdir = INNOV_DIR / m / "result" / ds / f"{r}pct/seed1337" / TAG
                prog, bv = parse_live_cell_progress(cdir)
                bv_s = f"{bv:.2f}" if bv is not None else "—"
                dv_s = f"{bv-cv:+.2f}%" if bv is not None else "—"
                lines.append(f"| `{m}` | {ds} | {r}% | 🏃 {prog} | {bv_s} | {cv:.2f} | {dv_s} | — | {ct:.2f} | — | — | — | — |")
            elif m in pruned_map:
                lines.append(f"| `{m}` | {ds} | {r}% | ❌ 熔断跳过 | — | {cv:.2f} | — | — | {ct:.2f} | — | — | — | — |")
            else:
                lines.append(f"| `{m}` | {ds} | {r}% | ⏳ 排队中 | — | {cv:.2f} | — | — | {ct:.2f} | — | — | — | — |")

    rec_by_method = {rec["method"]: rec for rec in all_records}
    lines.extend([
        "",
        "## 三(续)、2³ 完整插拔消融矩阵进度（v1 / v2 / v3 两两与三合一组合，对比 BCP 基线）",
        "",
        "| 组合配置 | 沙盒 | 完成 | 均值 Test Dice (%) | 均值 Δtest(vs BCP) | 均值 IoU (%) | 均值 HD95 (px) | 当前状态 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ])
    ablation_matrix = [
        ("v1",       "only_DualStrong"),
        ("v2",       "only_DACR_Head"),
        ("v3",       "only_SDM_NormalSample"),
        ("v1+v2",    "combo_DualStrong_DACR"),
        ("v1+v3",    "combo_DualStrong_SDM_NormalSample"),
        ("v2+v3",    "combo_DACR_SDM_NormalSample"),
        ("v1+v2+v3", "combo_SDM_NormalSample"),
    ]
    for cfg_lbl, am in ablation_matrix:
        rec = rec_by_method.get(am)
        if not rec:
            continue
        drows = rec["done_rows"]
        nd = len(drows)
        if drows:
            t_mean = sum(x[2]["test"] for x in drows) / nd
            dt_vals = [x[2]["test"] - bcp_test[(x[0], x[1])] for x in drows if (x[0], x[1]) in bcp_test]
            iou_vals = [x[2]["iou"] for x in drows if x[2]["iou"] is not None]
            h_mean = sum(x[2]["hd95"] for x in drows) / nd
            t_s = f"{t_mean:.2f}"
            dt_s = f"{sum(dt_vals)/len(dt_vals):+.2f}%" if dt_vals else "—"
            i_s = f"{sum(iou_vals)/len(iou_vals):.2f}" if iou_vals else "—"
            h_s = f"{h_mean:.2f}"
        else:
            t_s = dt_s = i_s = h_s = "—"
        lines.append(f"| `{cfg_lbl}` | `{am}` | {nd}/8 | {t_s} | {dt_s} | {i_s} | {h_s} | {rec['verdict']} |")

    lines.extend([
        "",
        "### 插拔消融逐格明细（#20 v3 / #21 v1+v3 / #22 v2+v3，对比 BCP 基线）",
        "",
        "| 沙盒 | 数据集 | 比例 | 状态 | Val (%) | BCP Val | Δval | Test (%) | BCP Test | Δtest | IoU (%) | HD95 | ΔHD95 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m in ("only_SDM_NormalSample", "combo_DualStrong_SDM_NormalSample", "combo_DACR_SDM_NormalSample"):
        for ds, r in CELLS:
            dm = load_method_cell_metrics(m, ds, r)
            bv_ref = bcp_val.get((ds, r))
            bt_ref = bcp_test.get((ds, r))
            bh_ref = bcp_hd.get((ds, r))
            bv_ref_s = f"{bv_ref:.2f}" if bv_ref is not None else "—"
            bt_ref_s = f"{bt_ref:.2f}" if bt_ref is not None else "—"
            if dm is not None:
                v, t, i, h = dm["val"], dm["test"], dm["iou"], dm["hd95"]
                v_s = f"{v:.2f}" if v is not None else "—"
                dv_s = f"{v-bv_ref:+.2f}%" if (v is not None and bv_ref is not None) else "—"
                dt_s = f"{t-bt_ref:+.2f}%" if bt_ref is not None else "—"
                i_s = f"{i:.2f}" if i is not None else "—"
                dh_s = f"{h-bh_ref:+.2f}" if bh_ref is not None else "—"
                lines.append(
                    f"| `{m}` | {ds} | {r}% | ✅ 完赛 | {v_s} | {bv_ref_s} | {dv_s} | "
                    f"{t:.2f} | {bt_ref_s} | {dt_s} | {i_s} | {h:.2f} | {dh_s} |"
                )
            elif (m, ds, r) in active_map:
                cdir = INNOV_DIR / m / "result" / ds / f"{r}pct/seed1337" / TAG
                prog, cur_bv = parse_live_cell_progress(cdir)
                cur_bv_s = f"{cur_bv:.2f}" if cur_bv is not None else "—"
                dv_s = f"{cur_bv-bv_ref:+.2f}%" if (cur_bv is not None and bv_ref is not None) else "—"
                lines.append(f"| `{m}` | {ds} | {r}% | 🏃 {prog} | {cur_bv_s} | {bv_ref_s} | {dv_s} | — | {bt_ref_s} | — | — | — | — |")
            else:
                lines.append(f"| `{m}` | {ds} | {r}% | ⏳ 排队中 | — | {bv_ref_s} | — | — | {bt_ref_s} | — | — | — | — |")

    lines.extend([
        "",
        "## 四、全量已完成沙盒逐格测试明细（#1～#22，对比原始 BCP 基线）",
        "",
        "| 方法 | 数据集 | 比例 | Val Dice | BCP Val | Δval | Test Dice | BCP Test | Δtest | Test IoU | Test HD95 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for rec in all_records:
        m = rec["method"]
        for ds, r, dm in rec["done_rows"]:
            v, t, iou, h95 = dm["val"], dm["test"], dm["iou"], dm["hd95"]
            bv = bcp_val.get((ds, r))
            bt = bcp_test.get((ds, r))
            vs = f"{v:.2f}" if v is not None else "—"
            bvs = f"{bv:.2f}" if bv is not None else "—"
            dvs = f"{v-bv:+.2f}%" if (v is not None and bv is not None) else "—"
            ts_s = f"{t:.2f}" if t is not None else "—"
            bts = f"{bt:.2f}" if bt is not None else "—"
            dts = f"{t-bt:+.2f}%" if (t is not None and bt is not None) else "—"
            ious = f"{iou:.2f}" if iou is not None else "—"
            lines.append(f"| `{m}` | {ds} | {r}% | {vs} | {bvs} | {dvs} | {ts_s} | {bts} | {dts} | {ious} | {h95:.2f} |")

    status_md = "\n".join(lines) + "\n"

    # Build full metrics.md restoring the 4 per-dataset tables + complexity table
    mlines = [
        "# BCP 创新点全量消融 · 验证与测试指标汇总 (`metrics.md`)",
        "",
        f"> 更新：{ts} ｜ 服务器：`{host}` ｜ 累计完成 **{total_done_cells}** 格 ｜ 淘汰阈值：BUSI/DDTI > 1.50% ｜ TN3K/BUSI-WHU > 1.00%",
        "",
    ]
    for ds in DATASETS:
        mlines.extend([
            f"## {ds}",
            "",
            "| 方法 | 10% Val | 20% Val | 10% Test | 20% Test | 10% HD95 | 20% HD95 | 当前判定 |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ])
        bv10 = f"{bcp_val[(ds, '10')]:.2f}" if (ds, "10") in bcp_val else "—"
        bv20 = f"{bcp_val[(ds, '20')]:.2f}" if (ds, "20") in bcp_val else "—"
        bt10 = f"{bcp_test[(ds, '10')]:.2f}" if (ds, "10") in bcp_test else "—"
        bt20 = f"{bcp_test[(ds, '20')]:.2f}" if (ds, "20") in bcp_test else "—"
        bh10 = f"{bcp_hd[(ds, '10')]:.2f}" if (ds, "10") in bcp_hd else "—"
        bh20 = f"{bcp_hd[(ds, '20')]:.2f}" if (ds, "20") in bcp_hd else "—"
        mlines.append(f"| **BCP (基线)** | {bv10} | {bv20} | {bt10} | {bt20} | {bh10} | {bh20} | 基准 |")

        for rec in all_records:
            if (
                not rec["done_rows"]
                and rec["method"] not in THIRD_INNOV_METHODS
                and rec["method"] not in ABLATION_NO_PRUNE_METHODS
            ):
                # Keep historical eliminated methods even if 0 cells on this dataset when they ran >=1 cell overall
                continue
            cmap = rec["cell_map"]
            c10 = cmap.get((ds, "10"))
            c20 = cmap.get((ds, "20"))
            v10 = f"{c10['val']:.2f}" if (c10 and c10["val"] is not None) else "—"
            v20 = f"{c20['val']:.2f}" if (c20 and c20["val"] is not None) else "—"
            t10 = f"{c10['test']:.2f}" if (c10 and c10["test"] is not None) else "—"
            t20 = f"{c20['test']:.2f}" if (c20 and c20["test"] is not None) else "—"
            h10 = f"{c10['hd95']:.2f}" if c10 else "—"
            h20 = f"{c20['hd95']:.2f}" if c20 else "—"
            mlines.append(f"| `{rec['method']}` | {v10} | {v20} | {t10} | {t20} | {h10} | {h20} | {rec['verdict']} |")
        mlines.append("")

    mlines.extend([
        "## 推理复杂度（256×256，单分支）",
        "",
        "| 方法 | 参数量 (M) | FLOPs (G) | 单图耗时 (ms) |",
        "|---|---:|---:|---:|",
    ])
    for cm_label, cm_key in [("BCP (基线)", "BCP")] + [(f"`{m}`", m) for m, _, _ in ALL_METHODS]:
        comp = load_method_complexity(cm_key)
        if comp is not None:
            pm, fg, ms = comp
            pm_s = f"{float(pm):.2f}" if pm is not None else "—"
            fg_s = f"{float(fg):.2f}" if fg is not None else "—"
            ms_s = f"{float(ms):.2f}" if ms is not None else "—"
            mlines.append(f"| {cm_label} | {pm_s} | {fg_s} | {ms_s} |")

    metrics_md = "\n".join(mlines) + "\n"

    (BCP_CREATE_REPO / "STATUS.md").write_text(status_md, encoding="utf-8")
    (BCP_CREATE_REPO / "metrics.md").write_text(metrics_md, encoding="utf-8")
    (BCP_CREATE_REPO / "status.json").write_text(json.dumps(summary_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_50, json_50 = build_50pct_report(ts)
    (BCP_CREATE_REPO / "STATUS_50PCT.md").write_text(md_50, encoding="utf-8")
    (BCP_CREATE_REPO / "status_50pct.json").write_text(json.dumps(json_50, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    run_git(BCP_CREATE_REPO, ["add", "STATUS.md", "metrics.md", "status.json", "STATUS_50PCT.md", "status_50pct.json"])
    st = run_git(BCP_CREATE_REPO, ["status", "--porcelain"]).stdout.strip()
    if not st:
        print(f"[{ts}] [BCP_create] 无变化跳过", flush=True)
        return
    run_git(BCP_CREATE_REPO, ["commit", "-m", f"3090 live status (all-22 preserved): total_done={total_done_cells}, queue_done={q_st.get('completed_count', 0)} active={len(active_map)} pending={q_st.get('pending_count', 0)}"])
    run_git(BCP_CREATE_REPO, ["push", "-u", "origin", BRANCH])
    sha = run_git(BCP_CREATE_REPO, ["rev-parse", "--short", "HEAD"]).stdout.strip()
    print(f"[{ts}] [BCP_create] 推送成功 commit={sha} (total_done={total_done_cells})", flush=True)


def sync_second_once():
    ensure_repo_synced(SECOND_REPO, SECOND_REMOTE)
    ts = now_str()

    st_p = INNOV_DIR / "run_top3_3090_status.json"
    q_st = json.loads(st_p.read_text(encoding="utf-8")) if st_p.is_file() else {}

    # Incrementally mirror code & completed JSONs for all active sandboxes in 基线/创新点/ -> second-repo/基线/<m>/
    h = hashlib.sha256(b"all22_live_status_v5")
    h.update(json.dumps({
        "completed": q_st.get("completed_count", 0),
        "active": len(q_st.get("active", [])),
        "pruned": sorted(q_st.get("pruned_methods", {}).keys()),
    }, sort_keys=True).encode())

    for m, _, _ in ALL_METHODS:
        if m not in ACTIVE_INNOV_METHODS:
            continue
        src_m = INNOV_DIR / m
        dst_m = SECOND_REPO / "基线" / m
        dst_m.mkdir(parents=True, exist_ok=True)
        for fn in ("run.py", "README.md"):
            sf = src_m / fn
            if sf.is_file():
                shutil.copy2(sf, dst_m / fn)
                h.update(f"{m}/{fn}".encode())
                h.update(sf.read_bytes())
        src_code = src_m / "code"
        if src_code.is_dir():
            for p in sorted(src_code.rglob("*.py")):
                if "__pycache__" in p.parts:
                    continue
                rel = p.relative_to(src_code)
                dp = dst_m / "code" / rel
                dp.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dp)
                h.update(f"{m}/code/{rel}".encode())
                h.update(p.read_bytes())
        for ds, r in CELLS:
            src_od = src_m / "result" / ds / f"{r}pct/seed1337" / TAG
            if not ((src_od / ".done").is_file() and (src_od / "test_metrics.json").is_file()):
                continue
            dst_od = dst_m / "result" / ds / f"{r}pct/seed1337" / TAG
            dst_od.mkdir(parents=True, exist_ok=True)
            for fn in ("config.json", "test_metrics.json", "run_summary.json"):
                sf = src_od / fn
                if sf.is_file():
                    shutil.copy2(sf, dst_od / fn)
                    h.update(f"{m}/{ds}/{r}/{fn}".encode())
                    h.update(sf.read_bytes())

    # Copy latest master tables & 3090 queue script (never touches README.md!)
    docs_dst = SECOND_REPO / "docs"
    docs_dst.mkdir(parents=True, exist_ok=True)
    for fn in ("全量对比与创新点论文总表_20261208.md", "全量对比与创新点论文总表_20261208.csv"):
        sf = ROOT_DIR / fn
        if sf.is_file():
            shutil.copy2(sf, docs_dst / fn)
            h.update(f"docs/{fn}".encode())
            h.update(sf.read_bytes())
    for fn in ("run_top3_3090.py", "combo_val_baseline.json", "sync_3090_github.py"):
        sf = INNOV_DIR / fn
        if sf.is_file():
            shutil.copy2(sf, SECOND_REPO / fn)
            h.update(fn.encode())
            h.update(sf.read_bytes())

    fp_now = h.hexdigest()
    fp_path = SECOND_REPO / ".git/last_3090_sync_fp"
    if fp_path.is_file() and fp_path.read_text(encoding="utf-8").strip() == fp_now:
        print(f"[{ts}] [second] 无代码或新完赛结果变化，跳过推送", flush=True)
        return

    # Regenerate LIVE_STATUS.md preserving #1-#18 order (plus any extra archived folders)
    bcp_val, bcp_test, _ = load_bcp_baselines()
    sec_base = SECOND_REPO / "基线"
    ordered_entries = [(m, batch, desc) for m, batch, desc in ALL_METHODS]
    known_names = {m for m, _, _ in ALL_METHODS}
    for p in sorted(sec_base.iterdir()):
        if p.is_dir() and p.name not in known_names:
            ordered_entries.append((p.name, "历史归档", "历史沙盒"))

    live_lines = [
        "# 实时实验状态与最新结果汇总 (`LIVE_STATUS.md`)",
        "",
        f"> 生成时间：{ts} ｜ 服务器：`{socket.gethostname()}` (RTX 3090)",
        f"> 3090 队列：已完成 `{q_st.get('completed_count', 0)}` ｜ 运行中 `{len(q_st.get('active', []))}` ｜ 排队 `{q_st.get('pending_count', 0)}` ｜ 已熔断 `{list(q_st.get('pruned_methods', {}).keys())}`",
        "",
        "## 一、全量创新沙盒总览（#1～#22 原第一/二批完整保留 + 3090 第三创新点与插拔消融追加）",
        "",
        "| 批次 | 沙盒 | 说明 | 完成格数 | 均值 Val (%) | 均值 Δval(vs BCP) | 均值 Test (%) | 均值 Δtest(vs BCP) | 均值 HD95 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    detail_rows = []
    for m, batch, desc in ordered_entries:
        rows = []
        for ds, r in CELLS:
            dm = load_method_cell_metrics(m, ds, r)
            if dm is None:
                continue
            v, t, h95 = dm["val"], dm["test"], dm["hd95"]
            bv = bcp_val.get((ds, r))
            bt = bcp_test.get((ds, r))
            rows.append((ds, r, v, bv, t, bt, h95))
            detail_rows.append((m, ds, r, v, bv, t, bt, h95))
        if rows:
            n = len(rows)
            v_vals = [x[2] for x in rows if x[2] is not None]
            dv_vals = [x[2] - x[3] for x in rows if x[2] is not None and x[3] is not None]
            t_avg = sum(x[4] for x in rows) / n
            dt_vals = [x[4] - x[5] for x in rows if x[5] is not None]
            h_avg = sum(x[6] for x in rows) / n
            vs = f"{sum(v_vals)/len(v_vals):.2f}" if v_vals else "—"
            dvs = f"{sum(dv_vals)/len(dv_vals):+.2f}%" if dv_vals else "—"
            dts = f"{sum(dt_vals)/len(dt_vals):+.2f}%" if dt_vals else "—"
            live_lines.append(f"| {batch} | `{m}` | {desc} | {n}/8 | {vs} | {dvs} | {t_avg:.2f} | {dts} | {h_avg:.2f} |")
        else:
            live_lines.append(f"| {batch} | `{m}` | {desc} | 0/8 | — | — | — | — | — |")

    live_lines.extend([
        "",
        "## 二、已完成沙盒逐格测试指标（对比原始 BCP 基线）",
        "",
        "| 方法 | 数据集 | 比例 | Val Dice | BCP Val | Δval | Test Dice | BCP Test | Δtest | Test HD95 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m, ds, r, v, bv, t, bt, h95 in detail_rows:
        vs = f"{v:.2f}" if v is not None else "—"
        bvs = f"{bv:.2f}" if bv is not None else "—"
        dvs = f"{v - bv:+.2f}%" if (v is not None and bv is not None) else "—"
        bts = f"{bt:.2f}" if bt is not None else "—"
        dts = f"{t - bt:+.2f}%" if bt is not None else "—"
        live_lines.append(f"| `{m}` | {ds} | {r}% | {vs} | {bvs} | {dvs} | {t:.2f} | {bts} | {dts} | {h95:.2f} |")

    (SECOND_REPO / "LIVE_STATUS.md").write_text("\n".join(live_lines) + "\n", encoding="utf-8")

    run_git(SECOND_REPO, ["add", "-A"])
    st = run_git(SECOND_REPO, ["status", "--porcelain"]).stdout.splitlines()
    if not st:
        fp_path.write_text(fp_now, encoding="utf-8")
        print(f"[{ts}] [second] 工作区无变化跳过", flush=True)
        return
    run_git(SECOND_REPO, ["commit", "-m", f"3090 auto-sync (all-22 preserved): update {len(st)} file(s)"])
    run_git(SECOND_REPO, ["push", "-u", "origin", BRANCH])
    fp_path.write_text(fp_now, encoding="utf-8")
    sha = run_git(SECOND_REPO, ["rev-parse", "--short", "HEAD"]).stdout.strip()
    print(f"[{ts}] [second] 推送成功 commit={sha} ({len(st)} file(s))", flush=True)


def acquire_lock():
    f = open(LOCK_PATH, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        f.write(f"{os.getpid()}\n")
        f.flush()
        return f
    except OSError:
        print("Another sync_3090_github.py is already running; exiting.", file=sys.stderr, flush=True)
        sys.exit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=180)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    if args.once:
        publish_bcp_create_once()
        sync_second_once()
        return

    _lock = acquire_lock()
    print(f"[{now_str()}] 3090 GitHub 实时同步启动 pid={os.getpid()} interval={args.interval}s", flush=True)
    while True:
        try:
            publish_bcp_create_once()
        except Exception as exc:
            print(f"[{now_str()}] [BCP_create 异常] {exc}", flush=True)
        try:
            sync_second_once()
        except Exception as exc:
            print(f"[{now_str()}] [second 异常] {exc}", flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
