#!/usr/bin/env python3
"""RTX 3090 Live GitHub Publisher & Metrics Mirror Daemon.

100% read-only on `/home/zyf/Desktop/第二方向/基线/创新点/`:
  1. Updates `Cc-zyf/BCP_create` (`STATUS.md`, `metrics.md`, `status.json`) every `--interval` sec.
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

INNOV_METHODS = [
    ("combo_SDM_Rect",        "第三点 #1", "组合基线 + 几何距离冲突伪标签校正"),
    ("combo_StripCtx_Bot",    "第三点 #2", "组合基线 + 瓶颈零初始化条带上下文块"),
    ("combo_FreqAmp_Mix",     "第三点 #3", "组合基线 + 单流低频振幅混合"),
    ("combo_SDM_AuxOnly",     "第三点消融", "组合基线 + 几何距离分支（仅多任务监督）"),
    ("combo_DualStrong_DACR", "组合基线",  "DualStrong(#5) + DACR_Head(#7) 二合一组合"),
    ("only_DualStrong",       "创新点 #1", "异质双强视图协同一致性"),
    ("only_DACR_Head",        "创新点 #2", "多尺度空洞上下文零初始化修正头 (aux=0)"),
    ("ctrl_SpatialStrong",    "配对对照",  "普通空域强增强配对对照"),
]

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


def load_bcp_baselines():
    bcp_val = {}
    bcp_test = {}
    bv_p = INNOV_DIR / "bcp_val_baseline.json"
    if bv_p.is_file():
        raw = json.loads(bv_p.read_text(encoding="utf-8"))
        for ds in DATASETS:
            for r in RATIOS:
                v = raw.get(ds, {}).get(r)
                if isinstance(v, dict):
                    v = v.get("val_dice", v.get("val_dice_pct", v.get("val")))
                if v is not None:
                    bcp_val[(ds, r)] = float(v) * 100.0 if float(v) <= 1.0 else float(v)
    for ds, r in CELLS:
        p = ROOT_DIR / "对比/BCP/result" / ds / f"{r}pct/seed1337" / TAG / "test_metrics.json"
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            td = float(d["test_dice"])
            bcp_test[(ds, r)] = td * 100.0 if td <= 1.0 else td
            if (ds, r) not in bcp_val and d.get("val_dice") is not None:
                vd = float(d["val_dice"])
                bcp_val[(ds, r)] = vd * 100.0 if vd <= 1.0 else vd
    return bcp_val, bcp_test


def load_combo_baselines():
    c_val, c_test, c_hd = {}, {}, {}
    for ds, r in CELLS:
        p = INNOV_DIR / "combo_DualStrong_DACR/result" / ds / f"{r}pct/seed1337" / TAG / "test_metrics.json"
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            vd = float(d["val_dice"])
            td = float(d["test_dice"])
            c_val[(ds, r)] = vd * 100.0 if vd <= 1.0 else vd
            c_test[(ds, r)] = td * 100.0 if td <= 1.0 else td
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
            bv_raw = float(bvf.read_text(encoding="utf-8").strip())
            bv = bv_raw * 100.0 if bv_raw <= 1.0 else bv_raw
        except Exception:
            pass
    return f"{phase} {cur_it}/{total_it} ({pct:.1f}%)", bv


def read_done_metrics(method_dir: Path, ds: str, r: str):
    od = method_dir / "result" / ds / f"{r}pct/seed1337" / TAG
    tm_p = od / "test_metrics.json"
    if not ((od / ".done").is_file() and tm_p.is_file()):
        return None
    d = json.loads(tm_p.read_text(encoding="utf-8"))
    vd = d.get("val_dice")
    td = d.get("test_dice")
    ti = d.get("test_iou")
    th = d.get("test_hd95_raw_px")
    return {
        "val": (float(vd) * 100.0 if vd is not None and float(vd) <= 1.0 else (float(vd) if vd is not None else None)),
        "test": float(td) * 100.0 if float(td) <= 1.0 else float(td),
        "iou": float(ti) * 100.0 if float(ti) <= 1.0 else float(ti),
        "hd95": float(th),
    }


def publish_bcp_create_once():
    ensure_repo_synced(BCP_CREATE_REPO, BCP_CREATE_REMOTE)
    bcp_val, bcp_test = load_bcp_baselines()
    c_val, c_test, c_hd = load_combo_baselines()

    st_p = INNOV_DIR / "run_top3_3090_status.json"
    q_st = json.loads(st_p.read_text(encoding="utf-8")) if st_p.is_file() else {}
    active_map = {(a["method"], a["dataset"], str(a["ratio"])): a for a in q_st.get("active", [])}
    pruned_map = q_st.get("pruned_methods", {})
    gpu_str = get_gpu_summary()
    host = socket.gethostname()
    ts = now_str()

    # Build STATUS.md
    lines = [
        "# BCP 第三创新点 3090 实时调度看板 (`基线/创新点`)",
        "",
        f"> 更新：{ts} ｜ 服务器：`{host}`（RTX 3090）",
        f"> **GPU**：{gpu_str}",
        f"> **验证集熔断规则（严格零测试集泄露）**：基准对齐 `combo_DualStrong_DACR` 8 格 Val Dice；掉分阈值 `BUSI/DDTI > 1.50% | TN3K/BUSI-WHU > 1.00%`。",
        f"> **24 格三强队列状态**：已完成 **{q_st.get('completed_count', 0)}/24** ｜ 运行中 **{len(active_map)}** ｜ 排队 **{q_st.get('pending_count', 0)}** ｜ 失败 **{len(q_st.get('failed', []))}** ｜ 已熔断 **{len(pruned_map)}**",
        "",
        "## 一、当前 RTX 3090 正在运行任务",
        "",
        "| 沙盒 | 数据集 | 比例 | PID | 运行时长 | 当前进度 | 当前最佳 Val (%) | 组合基线 Val (%) |",
        "|---|---|---:|---:|---:|---|---:|---:|",
    ]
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
        "## 二、创新点核心沙盒总览（对比 `combo_DualStrong_DACR` 与 `BCP`）",
        "",
        "| 批次 | 沙盒 | 说明 | 完成格数 | 均值 Val (Δvs组合) | 均值 Test (Δvs组合 / ΔvsBCP) | 均值 HD95 (Δvs组合) | 状态 |",
        "|---|---|---|---:|---|---|---|---|",
    ])

    summary_json = {"updated_at": ts, "host": host, "gpu": gpu_str, "queue": q_st, "methods": {}}

    for m, batch, desc in INNOV_METHODS:
        done_rows = []
        for ds, r in CELLS:
            dm = read_done_metrics(INNOV_DIR / m, ds, r)
            if dm is not None:
                done_rows.append((ds, r, dm))
        n_done = len(done_rows)
        if n_done > 0:
            avg_v = sum(x[2]["val"] for x in done_rows if x[2]["val"] is not None) / n_done
            avg_dv_c = sum((x[2]["val"] - c_val[(x[0], x[1])]) for x in done_rows if x[2]["val"] is not None) / n_done
            avg_t = sum(x[2]["test"] for x in done_rows) / n_done
            avg_dt_c = sum((x[2]["test"] - c_test[(x[0], x[1])]) for x in done_rows) / n_done
            avg_dt_b = sum((x[2]["test"] - bcp_test[(x[0], x[1])]) for x in done_rows) / n_done
            avg_h = sum(x[2]["hd95"] for x in done_rows) / n_done
            avg_dh_c = sum((x[2]["hd95"] - c_hd[(x[0], x[1])]) for x in done_rows) / n_done
            v_str = f"{avg_v:.2f}% ({avg_dv_c:+.2f}%)"
            t_str = f"{avg_t:.2f}% ({avg_dt_c:+.2f}% / {avg_dt_b:+.2f}%)"
            h_str = f"{avg_h:.2f} ({avg_dh_c:+.2f})"
        else:
            v_str = t_str = h_str = "—"

        if m in pruned_map:
            st_lbl = f"❌ 熔断 ({pruned_map[m]})"
        elif n_done == 8:
            st_lbl = "✅ 8/8 完赛"
        elif any(am == m for am, _, _ in active_map):
            st_lbl = "🏃 运行中"
        else:
            st_lbl = "⏳ 待启动"

        lines.append(f"| {batch} | `{m}` | {desc} | {n_done}/8 | {v_str} | {t_str} | {h_str} | {st_lbl} |")
        summary_json["methods"][m] = {"batch": batch, "done": n_done, "status": st_lbl, "cells": {f"{ds}_{r}pct": dm for ds, r, dm in done_rows}}

    lines.extend([
        "",
        "## 三、第三创新点三强逐格明细（对比组合基线 `combo_DualStrong_DACR`）",
        "",
        "| 沙盒 | 数据集 | 比例 | 状态 | Val (%) | 组合基线 Val | Δval | Test (%) | 组合基线 Test | Δtest | IoU (%) | HD95 | ΔHD95 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m in ("combo_SDM_Rect", "combo_StripCtx_Bot", "combo_FreqAmp_Mix"):
        for ds, r in CELLS:
            dm = read_done_metrics(INNOV_DIR / m, ds, r)
            cv, ct, ch = c_val[(ds, r)], c_test[(ds, r)], c_hd[(ds, r)]
            if dm is not None:
                v, t, i, h = dm["val"], dm["test"], dm["iou"], dm["hd95"]
                lines.append(
                    f"| `{m}` | {ds} | {r}% | ✅ 完赛 | {v:.2f} | {cv:.2f} | {v-cv:+.2f}% | "
                    f"{t:.2f} | {ct:.2f} | {t-ct:+.2f}% | {i:.2f} | {h:.2f} | {h-ch:+.2f} |"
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

    status_md = "\n".join(lines) + "\n"

    # Build concise metrics.md (completed cells across all 8 innovation methods)
    mlines = [
        "# 创新点实测指标总表 (`metrics.md`)",
        "",
        f"> 更新：{ts} ｜ 服务器：`{host}`",
        "",
        "| 方法 | BUSI 10 | BUSI 20 | DDTI 10 | DDTI 20 | TN3K 10 | TN3K 20 | B-WHU 10 | B-WHU 20 | 已完赛均值 Dice / HD95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, _, _ in INNOV_METHODS:
        row_s = []
        ds_list, hs_list = [], []
        for ds, r in CELLS:
            dm = read_done_metrics(INNOV_DIR / m, ds, r)
            if dm is not None:
                row_s.append(f"{dm['test']:.2f}")
                ds_list.append(dm["test"])
                hs_list.append(dm["hd95"])
            else:
                row_s.append("—")
        m_s = f"{sum(ds_list)/len(ds_list):.2f}% / {sum(hs_list)/len(hs_list):.2f}" if ds_list else "—"
        mlines.append(f"| `{m}` | {' | '.join(row_s)} | {m_s} |")
    metrics_md = "\n".join(mlines) + "\n"

    (BCP_CREATE_REPO / "STATUS.md").write_text(status_md, encoding="utf-8")
    (BCP_CREATE_REPO / "metrics.md").write_text(metrics_md, encoding="utf-8")
    (BCP_CREATE_REPO / "status.json").write_text(json.dumps(summary_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    run_git(BCP_CREATE_REPO, ["add", "STATUS.md", "metrics.md", "status.json"])
    st = run_git(BCP_CREATE_REPO, ["status", "--porcelain"]).stdout.strip()
    if not st:
        print(f"[{ts}] [BCP_create] 无变化跳过", flush=True)
        return
    run_git(BCP_CREATE_REPO, ["commit", "-m", f"3090 live status: done={q_st.get('completed_count', 0)}/24 active={len(active_map)}"])
    run_git(BCP_CREATE_REPO, ["push", "-u", "origin", BRANCH])
    sha = run_git(BCP_CREATE_REPO, ["rev-parse", "--short", "HEAD"]).stdout.strip()
    print(f"[{ts}] [BCP_create] 推送成功 commit={sha}", flush=True)


def sync_second_once():
    ensure_repo_synced(SECOND_REPO, SECOND_REMOTE)
    ts = now_str()

    # Incrementally mirror code & completed JSONs for all 8 methods in 基线/创新点/ -> second-repo/基线/<m>/
    h = hashlib.sha256()
    for m, _, _ in INNOV_METHODS:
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

    # Copy latest master tables & 3090 queue script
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

    # Regenerate LIVE_STATUS.md from all sandboxes present in second-repo/基线/
    bcp_val, bcp_test = load_bcp_baselines()
    c_val, c_test, c_hd = load_combo_baselines()
    st_p = INNOV_DIR / "run_top3_3090_status.json"
    q_st = json.loads(st_p.read_text(encoding="utf-8")) if st_p.is_file() else {}

    live_lines = [
        "# 实时实验状态与最新结果汇总 (`LIVE_STATUS.md`)",
        "",
        f"> 生成时间：{ts} ｜ 服务器：`{socket.gethostname()}` (RTX 3090)",
        f"> 3090 三强队列：已完成 `{q_st.get('completed_count', 0)}/24` ｜ 运行中 `{len(q_st.get('active', []))}` ｜ 排队 `{q_st.get('pending_count', 0)}` ｜ 已熔断 `{list(q_st.get('pruned_methods', {}).keys())}`",
        "",
        "## 一、创新沙盒总览（含 3090 最新第三创新点完赛结果）",
        "",
        "| 沙盒 | 完成格数 | 均值 Val (%) | 均值 Δval(vs BCP) | 均值 Test (%) | 均值 Δtest(vs BCP) | 均值 HD95 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    detail_rows = []
    sec_base = SECOND_REPO / "基线"
    for mdir in sorted(p for p in sec_base.iterdir() if p.is_dir()):
        m = mdir.name
        rows = []
        for ds, r in CELLS:
            tm_p = mdir / "result" / ds / f"{r}pct/seed1337" / TAG / "test_metrics.json"
            if not tm_p.is_file():
                continue
            d = json.loads(tm_p.read_text(encoding="utf-8"))
            vd = d.get("val_dice")
            v = (float(vd) * 100.0 if vd is not None and float(vd) <= 1.0 else (float(vd) if vd is not None else None))
            t = float(d["test_dice"]) * 100.0 if float(d["test_dice"]) <= 1.0 else float(d["test_dice"])
            h95 = float(d["test_hd95_raw_px"])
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
            live_lines.append(f"| `{m}` | {n}/8 | {vs} | {dvs} | {t_avg:.2f} | {dts} | {h_avg:.2f} |")
        else:
            live_lines.append(f"| `{m}` | 0/8 | — | — | — | — | — |")

    live_lines.extend([
        "",
        "## 二、已完成沙盒逐格测试指标",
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
    run_git(SECOND_REPO, ["commit", "-m", f"3090 auto-sync: update {len(st)} file(s)"])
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
