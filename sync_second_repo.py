#!/usr/bin/env python3
"""Mirror code, split manifests, docs, and best-checkpoint evaluation JSONs
(NO weights *.pth, NO images, NO tfevents, NO verbose logs) from
/home/zyf/Desktop/第二方向 -> /home/zyf/Desktop/第二方向/second-repo,
update LIVE_STATUS.md, and push changes to git@github.com:Cc-zyf/second.git.
"""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

SRC_ROOT = Path("/home/zyf/Desktop/第二方向")
REPO_DIR = SRC_ROOT / "second-repo"
LOCK_PATH = SRC_ROOT / "second-repo.lock"
REMOTE_URL = "git@github.com:Cc-zyf/second.git"
BRANCH = "main"
TZ = timezone(timedelta(hours=8))

MAX_SINGLE_FILE_BYTES = 2 * 1024 * 1024  # 2 MB hard safety cap
MAX_OUTSIDE_RESULT_BYTES = 512 * 1024    # 512 KB for non-result text/code files
MAX_TOTAL_MB = 80.0

SKIP_DIR_NAMES = {
    ".git", "__pycache__", "log", "logs", "pre_train", "self_train",
    "images", "masks", "weights",
    "checkpoints", "vis", "preds", "predictions", "wandb", ".ipynb_checkpoints",
}
RESULT_DIR_NAMES = {"result", "results"}
RESULT_ALLOWED_FILES = {"test_metrics.json", "run_summary.json", "config.json", "val_metrics.json"}
CODE_TEXT_EXTS = {".py", ".sh", ".yaml", ".yml", ".md", ".cfg", ".ini", ".json", ".txt"}
SKIP_FILE_NAMES = {"log.txt", "nohup.out", "train.log", "dispatch_bcp_pool_queue.lock"}

DOC_FILES = [
    "全量对比模型重测核对表_20261201.md",
    "全量实验指标与耗时显存汇总_20261129.md",
    "对比实验结果与配置汇总.md",
    "实验配置对照表.md",
    "训练耗时显存统计汇总.csv",
]

BASE_TOP_FILES = [
    "dispatch_bcp_pool_queue.py",
    "dispatch_bcp_create_queue.py",
    "bcp_val_baseline.json",
    "bcp_create_queue_status.json",
    "bcp_pool_queue_status.json",
]

SANDBOX_DESCS = {
    "only_MLSD": "第一批(已停) · 多尺度局部-周围差分特征块 (MLSD)",
    "only_CFAF": "第一批(已停) · 跨尺度双向互导与特征仲裁融合头 (CFAF)",
    "only_FSPC": "第一批(已停) · 前景-外围环带三元原型校准块 (FSPC)",
    "DC_UNet": "诊断对比版 · 结构隔离双路径网络（含 branches 诊断脚本）",
    "only_ConfMixSup": "第二批 #1 · 单视图置信度降权简版 (Dice+CE 同步加权)",
    "ctrl_SpatialStrong": "第二批 对照 · 普通空域强增强配对对照（与 #4 同预算）",
    "only_WSP_Dual": "第二批 #4 · 小波子带结构保持强弱双流 (WSP-Dual)",
    "only_HIP_BCP": "第二批 #2 · 前景完整性引导固定面积随机矩形混合",
    "only_UMS_BCP": "第二批 #3 · 尺度自适应金字塔切块 (UMS-BCP)",
    "only_DACR_Head": "第二批 #7 · 多尺度空洞上下文零初始化修正头 (aux=0)",
    "only_FeatDrop": "第二批 #6 · 共享解码器瓶颈双掩码单向扰动",
    "only_WFD_Skip": "第二批 #8 · 小波频空解耦跳连注意力块",
    "only_DualStrong": "第二批 #5 · 异质双强视图协同",
    "only_DC_UNet": "第二批 #9 · 结构隔离双路径凸组合网络",
    "combo_FreqAmp_Mix": "第三点候选 #3 · 组合基线 + 单流低频振幅跨图混合",
    "combo_StripCtx_Bot": "第三点候选 #2 · 组合基线 + 瓶颈零初始化多方向条带上下文",
    "combo_SDM_Rect": "第三点候选 #1 · 组合基线 + 几何距离冲突伪标签校正",
    "combo_SDM_AuxOnly": "第三点消融 · 组合基线 + 几何距离分支（仅多任务监督）",
    "combo_DualStrong_DACR": "组合基线 · DualStrong(#5) + DACR_Head(#7)",
}

GITIGNORE_TEXT = """# Hard block weights, datasets, logs, caches, and oversized artifacts
*.pth
*.pt
*.ckpt
*.safetensors
*.bin
*.onnx
*.h5
*.hdf5
*.npy
*.npz
*.tar
*.tar.gz
*.zip
events.out.tfevents*
*.log
*.out
*.bak*
*.lock
__pycache__/
*.py[cod]
数据集/
weights/
second-repo/
"""


def now_str() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %z")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def is_backup_or_bad(path: Path) -> bool:
    name = path.name
    low = name.lower()
    if name in SKIP_FILE_NAMES or name.startswith("events.out.tfevents"):
        return True
    if ".bak" in low or low.endswith(".pyc") or low.endswith(".pyo"):
        return True
    if any(low.endswith(ext) for ext in (".pth", ".pt", ".ckpt", ".bin", ".npy", ".npz", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".pdf", ".o", ".so", ".log", ".out")):
        return True
    return False


def collect_allowlist():
    """Return list of (src_path, rel_dest_str) strictly filtered by allowlist."""
    items = []

    # Top-level README, manifest, requirements, publisher, sync script
    if (SRC_ROOT / "SECOND_REPO_README.md").is_file():
        items.append((SRC_ROOT / "SECOND_REPO_README.md", "README.md"))
    for fn in ("requirements.txt", "SPLIT_MANIFEST.json", "publish_bcp_create.py", "sync_second_repo.py"):
        p = SRC_ROOT / fn
        if p.is_file() and p.stat().st_size <= MAX_SINGLE_FILE_BYTES:
            items.append((p, fn))

    # Docs
    for fn in DOC_FILES:
        p = SRC_ROOT / fn
        if p.is_file() and p.stat().st_size <= MAX_SINGLE_FILE_BYTES:
            items.append((p, f"docs/{fn}"))

    # semi/*.py
    semi_dir = SRC_ROOT / "semi"
    if semi_dir.is_dir():
        for p in sorted(semi_dir.glob("*.py")):
            if not is_backup_or_bad(p):
                items.append((p, f"semi/{p.name}"))

    # tools/*.py (non-recursive skip seed42数据集, or recurse carefully)
    tools_dir = SRC_ROOT / "tools"
    if tools_dir.is_dir():
        for p in sorted(tools_dir.glob("*.py")):
            if not is_backup_or_bad(p):
                items.append((p, f"tools/{p.name}"))

    # semi_supervised_splits/
    splits_dir = SRC_ROOT / "semi_supervised_splits"
    if splits_dir.is_dir():
        for root, dirs, files in os.walk(splits_dir):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIR_NAMES)
            rp = Path(root)
            for fn in sorted(files):
                fp = rp / fn
                if fp.suffix.lower() in (".txt", ".json") and fp.stat().st_size <= MAX_SINGLE_FILE_BYTES and not is_backup_or_bad(fp):
                    items.append((fp, str(fp.relative_to(SRC_ROOT)).replace("\\", "/")))

    # runs/ comparison launchers & evaluation scripts (.py / .sh only)
    runs_dir = SRC_ROOT / "runs"
    if runs_dir.is_dir():
        for root, dirs, files in os.walk(runs_dir):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIR_NAMES and not d.startswith(".git"))
            rp = Path(root)
            for fn in sorted(files):
                fp = rp / fn
                if fp.suffix.lower() in (".py", ".sh") and fp.stat().st_size <= MAX_OUTSIDE_RESULT_BYTES and not is_backup_or_bad(fp):
                    items.append((fp, str(fp.relative_to(SRC_ROOT)).replace("\\", "/")))

    # 基线 top-level files
    base_dir = SRC_ROOT / "基线"
    for fn in BASE_TOP_FILES:
        p = base_dir / fn
        if p.is_file() and p.stat().st_size <= MAX_SINGLE_FILE_BYTES:
            items.append((p, f"基线/{fn}"))
    for p in sorted(base_dir.glob("*.py")):
        if not is_backup_or_bad(p) and f"基线/{p.name}" not in {r for _, r in items}:
            items.append((p, f"基线/{p.name}"))

    # 对比/*/ and 基线/*/
    for group in ("对比", "基线"):
        gdir = SRC_ROOT / group
        if not gdir.is_dir():
            continue
        for sub in sorted(gdir.iterdir()):
            if not sub.is_dir() or sub.name in SKIP_DIR_NAMES:
                continue
            for root, dirs, files in os.walk(sub):
                rp = Path(root)
                rel_parts = rp.relative_to(sub).parts
                in_result = any(pt in RESULT_DIR_NAMES for pt in rel_parts)
                dirs[:] = sorted(
                    d for d in dirs
                    if d not in SKIP_DIR_NAMES and not d.startswith(".git")
                )
                for fn in sorted(files):
                    fp = rp / fn
                    if is_backup_or_bad(fp):
                        continue
                    try:
                        sz = fp.stat().st_size
                    except OSError:
                        continue
                    if in_result:
                        if fn in RESULT_ALLOWED_FILES and sz <= MAX_SINGLE_FILE_BYTES:
                            items.append((fp, str(fp.relative_to(SRC_ROOT)).replace("\\", "/")))
                    else:
                        if fp.suffix.lower() in CODE_TEXT_EXTS and sz <= MAX_OUTSIDE_RESULT_BYTES:
                            items.append((fp, str(fp.relative_to(SRC_ROOT)).replace("\\", "/")))

    return items


def read_json(p: Path):
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _to_pct(v):
    if not isinstance(v, (int, float)):
        return None
    vf = float(v)
    return round(vf * 100.0 if vf <= 1.0 else vf, 2)


def generate_live_status_md() -> str:
    val_tbl = read_json(SRC_ROOT / "基线/bcp_val_baseline.json") or {}
    qstat = read_json(SRC_ROOT / "基线/bcp_pool_queue_status.json") or {}

    bcp_test = {}
    for ds in ("BUSI", "DDTI", "TN3K", "BUSI-WHU"):
        for r in ("10", "20"):
            tm = read_json(SRC_ROOT / "对比/BCP/result" / ds / f"{r}pct/seed1337/seedfix-r1/test_metrics.json")
            if tm and tm.get("test_dice") is not None:
                bcp_test[(ds, r)] = round(float(tm["test_dice"]) * 100.0, 2)

    all_sandboxes = [
        "only_MLSD", "only_CFAF", "only_FSPC", "DC_UNet",
        "only_ConfMixSup", "ctrl_SpatialStrong", "only_WSP_Dual",
        "only_HIP_BCP", "only_UMS_BCP", "only_DACR_Head",
        "only_FeatDrop", "only_WFD_Skip", "only_DualStrong", "only_DC_UNet", "combo_FreqAmp_Mix", "combo_StripCtx_Bot", "combo_SDM_Rect", "combo_SDM_AuxOnly", "combo_DualStrong_DACR",
    ]

    cell_rows = []
    by_method = {}
    for m in all_sandboxes:
        m_cells = []
        for ds in ("BUSI", "DDTI", "TN3K", "BUSI-WHU"):
            for r in ("10", "20"):
                d = SRC_ROOT / "基线" / m / "result" / ds / f"{r}pct/seed1337/seedfix-r1"
                tm = read_json(d / "test_metrics.json")
                rs = read_json(d / "run_summary.json")
                if not tm:
                    continue
                val_p = _to_pct(tm.get("val_dice") if tm.get("val_dice") is not None else (rs or {}).get("val_dice"))
                test_p = _to_pct(tm.get("test_dice"))
                hd95 = round(float(tm["test_hd95_raw_px"]), 2) if tm.get("test_hd95_raw_px") is not None else None
                b_val = val_tbl.get(ds, {}).get(r, {}).get("val_dice_pct")
                b_test = bcp_test.get((ds, r))
                d_val = round(val_p - float(b_val), 2) if (val_p is not None and b_val is not None) else None
                d_test = round(test_p - float(b_test), 2) if (test_p is not None and b_test is not None) else None
                row = {
                    "method": m, "dataset": ds, "ratio": r,
                    "val": val_p, "bcp_val": b_val, "d_val": d_val,
                    "test": test_p, "bcp_test": b_test, "d_test": d_test,
                    "hd95": hd95,
                    "params_m": (rs or {}).get("params_inference_M"),
                    "hours": (rs or {}).get("training_time_hours"),
                }
                cell_rows.append(row)
                m_cells.append(row)
        by_method[m] = m_cells

    running_list = qstat.get("running") or []
    running_methods = {x.get("method") for x in running_list}
    elim_map = qstat.get("eliminated_methods") or {}
    pass_map = qstat.get("passed_methods") or {}

    L = [
        "# 实时实验状态与最新结果汇总 (`LIVE_STATUS.md`)",
        "",
        f"> 生成时间：{now_str()}",
        f"> 调度器模式：`{qstat.get('mode', 'unknown')}` ｜ 并发通道：`{qstat.get('channels', [])}` ｜ 验证集熔断阈值：`{qstat.get('drop_threshold_rule', 'BUSI/DDTI > 1.50% | TN3K/BUSI-WHU > 1.00%')}`",
        "",
        "## 一、当前正在 GPU 运行的任务",
        "",
    ]
    if running_list:
        L += [
            "| 通道 | 沙盒方法 | 数据集 | 比例 | 阶段耗时 (min) | 峰值显存 (MB) |",
            "|---:|---|---|---:|---:|---:|",
        ]
        for x in running_list:
            L.append(
                f"| CH{x.get('channel', '?')} | `{x.get('method')}` | {x.get('dataset')} | {x.get('ratio')}% | {x.get('elapsed_min', '—')} | {x.get('peak_vram_mb', '—')} |"
            )
    else:
        L.append("当前调度队列无正在运行中的任务。")

    L += [
        "",
        f"- 调度统计：已完成 `{len(qstat.get('completed', []))}` ｜ 失败 `{len(qstat.get('failed', []))}` ｜ 熔断取消 `{len(qstat.get('cancelled_by_threshold', []))}` ｜ 待跑 `{qstat.get('pending_count', '—')}`",
        "",
        "## 二、创新沙盒总览（第一批已停归档 + 第二批候选池）",
        "",
        "| 沙盒 | 说明 | 完成格数 | 平均 Δval | 最差 Δval | 平均 Δtest(参考) | 当前状态 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for m in all_sandboxes:
        cells = by_method.get(m, [])
        dvs = [c["d_val"] for c in cells if c["d_val"] is not None]
        dts = [c["d_test"] for c in cells if c["d_test"] is not None]
        mdv = f"{sum(dvs)/len(dvs):+.2f}%" if dvs else "—"
        wdv = f"{min(dvs):+.2f}%" if dvs else "—"
        mdt = f"{sum(dts)/len(dts):+.2f}%" if dts else "—"
        if m in ("only_MLSD", "only_CFAF", "only_FSPC"):
            st = "第一批已停跑归档"
        elif m == "DC_UNet":
            st = "辅助诊断版"
        elif m in elim_map:
            st = f"已淘汰: {elim_map[m].get('reason', 'val_drop')}"
        elif m in pass_map:
            st = "8/8 全部通过"
        elif m in running_methods:
            st = "运行中"
        elif len(cells) > 0:
            st = "进行中/部分完成"
        else:
            st = "排队等待"
        L.append(f"| `{m}` | {SANDBOX_DESCS.get(m, m)} | {len(cells)}/8 | {mdv} | {wdv} | {mdt} | {st} |")

    L += [
        "",
        "## 三、已完成沙盒逐格测试指标（与原始 BCP 对比）",
        "",
        "| 方法 | 数据集 | 比例 | Val Dice | BCP Val | Δval | Test Dice | BCP Test | Δtest | Test HD95 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in cell_rows:
        dv_s = f"{c['d_val']:+.2f}%" if c["d_val"] is not None else "—"
        dt_s = f"{c['d_test']:+.2f}%" if c["d_test"] is not None else "—"
        L.append(
            f"| `{c['method']}` | {c['dataset']} | {c['ratio']}% | "
            f"{c['val'] if c['val'] is not None else '—'} | {c['bcp_val'] if c['bcp_val'] is not None else '—'} | {dv_s} | "
            f"{c['test'] if c['test'] is not None else '—'} | {c['bcp_test'] if c['bcp_test'] is not None else '—'} | {dt_s} | "
            f"{c['hd95'] if c['hd95'] is not None else '—'} |"
        )
    L.append("")
    return "\n".join(L)


def compute_semantic_fingerprint(items) -> str:
    """Hash all mirrored code/docs/results excluding volatile live timestamps/elapsed fields."""
    h = hashlib.sha256()
    for src, rel in sorted(items, key=lambda x: x[1]):
        if rel == "基线/bcp_pool_queue_status.json":
            q = read_json(src) or {}
            stable_q = {
                "mode": q.get("mode"),
                "gate_metric": q.get("gate_metric"),
                "budget_mb": q.get("budget_mb"),
                "drop_thresholds_pct": q.get("drop_thresholds_pct"),
                "channels": q.get("channels"),
                "candidate_pool": q.get("candidate_pool"),
                "completed": q.get("completed"),
                "failed": q.get("failed"),
                "needs_review": q.get("needs_review"),
                "cancelled_by_threshold": q.get("cancelled_by_threshold"),
                "eliminated_methods": q.get("eliminated_methods"),
                "passed_methods": q.get("passed_methods"),
                "incomplete_methods": q.get("incomplete_methods"),
                "running_cells": [
                    (r.get("channel"), r.get("method"), r.get("dataset"), r.get("ratio"), r.get("pid"))
                    for r in (q.get("running") or [])
                ],
            }
            payload = json.dumps(stable_q, sort_keys=True, ensure_ascii=False).encode("utf-8")
            h.update(f"{rel}:{sha256_bytes(payload)}\n".encode("utf-8"))
        else:
            h.update(f"{rel}:{sha256_file(src)}\n".encode("utf-8"))
    return h.hexdigest()


def run_git(args, check=True):
    res = subprocess.run(
        ["git", "-C", str(REPO_DIR)] + args,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
    )
    if check and res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed (rc={res.returncode}):\n{res.stdout}")
    return res


def ensure_repo_initialized():
    REPO_DIR.mkdir(parents=True, exist_ok=True)
    if not (REPO_DIR / ".git").is_dir():
        subprocess.run(["git", "init", str(REPO_DIR)], check=True)
    run_git(["checkout", "-B", BRANCH])
    run_git(["config", "user.name", "Cc-zyf"])
    run_git(["config", "user.email", "Cc-zyf@users.noreply.github.com"])
    remotes = run_git(["remote"], check=False).stdout.splitlines()
    if "origin" in remotes:
        run_git(["remote", "set-url", "origin", REMOTE_URL])
    else:
        run_git(["remote", "add", "origin", REMOTE_URL])


def sync_mirror(items):
    ensure_repo_initialized()
    (REPO_DIR / ".gitignore").write_text(GITIGNORE_TEXT, encoding="utf-8")

    desired_rels = {rel for _, rel in items} | {".gitignore", "LIVE_STATUS.md", "CHANGELOG.md"}

    # Remove stale files no longer in allowlist
    removed = 0
    for root, dirs, files in os.walk(REPO_DIR):
        dirs[:] = [d for d in dirs if d != ".git"]
        rp = Path(root)
        for fn in files:
            fp = rp / fn
            rel = str(fp.relative_to(REPO_DIR)).replace("\\", "/")
            if rel not in desired_rels:
                fp.unlink()
                removed += 1

    # Clean empty dirs
    for root, dirs, files in os.walk(REPO_DIR, topdown=False):
        rp = Path(root)
        if rp == REPO_DIR or ".git" in rp.relative_to(REPO_DIR).parts:
            continue
        try:
            if not any(rp.iterdir()):
                rp.rmdir()
        except OSError:
            pass

    # Copy changed files
    copied = 0
    total_bytes = 0
    max_file = (0, "")
    for src, rel in items:
        sz = src.stat().st_size
        total_bytes += sz
        if sz > max_file[0]:
            max_file = (sz, rel)
        dst = REPO_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_file() and dst.stat().st_size == sz and sha256_file(dst) == sha256_file(src):
            continue
        shutil.copy2(src, dst)
        copied += 1

    return copied, removed, total_bytes, max_file


def append_changelog(summary: str, changed_preview: list):
    cl_path = REPO_DIR / "CHANGELOG.md"
    if not cl_path.is_file():
        cl_path.write_text("# 变更日志 (`CHANGELOG.md`)\n\n", encoding="utf-8")
    old = cl_path.read_text(encoding="utf-8")
    detail = ", ".join(changed_preview[:8]) + (f" 等 {len(changed_preview)} 项" if len(changed_preview) > 8 else "")
    entry = f"- **{now_str()}** | {summary}" + (f" (`{detail}`)" if detail else "") + "\n"
    lines = old.splitlines(keepends=True)
    if len(lines) >= 2 and lines[0].startswith("# "):
        new_text = "".join(lines[:2]) + entry + "".join(lines[2:])
    else:
        new_text = old + entry
    cl_path.write_text(new_text, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--message", default=None, help="Explicit commit message")
    ap.add_argument("--auto", action="store_true", help="Skip commit/push if no code/result/status change")
    ap.add_argument("--dry-run", action="store_true", help="Audit allowlist counts & sizes without touching git remote")
    ap.add_argument("--no-push", action="store_true", help="Stage/commit locally without git push")
    args = ap.parse_args()

    lock_f = open(LOCK_PATH, "w")
    try:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("Another sync_second_repo.py is running; exiting cleanly.", flush=True)
        return

    items = collect_allowlist()
    total_mb = sum(src.stat().st_size for src, _ in items) / (1024 * 1024)
    max_sz, max_rel = max(((src.stat().st_size, rel) for src, rel in items), default=(0, ""))

    if args.dry_run:
        print(f"DRY-RUN: files={len(items)}, total_size={total_mb:.2f} MB, largest={max_sz/1024:.1f} KB ({max_rel})")
        bad = [rel for _, rel in items if any(rel.lower().endswith(e) for e in (".pth", ".pt", ".ckpt", ".png", ".jpg", ".log", ".out")) or ".git/" in rel]
        print("Bad files check:", bad)
        return

    if total_mb > MAX_TOTAL_MB:
        raise RuntimeError(f"Mirror size {total_mb:.2f} MB exceeds hard limit {MAX_TOTAL_MB} MB!")
    if max_sz > MAX_SINGLE_FILE_BYTES:
        raise RuntimeError(f"Single file {max_rel} ({max_sz} bytes) exceeds 2 MB limit!")

    fp_path = REPO_DIR / ".git/last_sync_fingerprint"
    fp_now = compute_semantic_fingerprint(items)
    if args.auto and fp_path.is_file() and fp_path.read_text(encoding="utf-8").strip() == fp_now:
        print(f"[{now_str()}] No code/result changes; skipping commit.", flush=True)
        return

    copied, removed, _, _ = sync_mirror(items)
    (REPO_DIR / "LIVE_STATUS.md").write_text(generate_live_status_md(), encoding="utf-8")

    run_git(["add", "-A"])
    st = run_git(["status", "--porcelain"]).stdout.splitlines()
    if not st:
        fp_path.write_text(fp_now, encoding="utf-8")
        print(f"[{now_str()}] Working tree clean; nothing to commit.", flush=True)
        return

    changed_paths = [line[3:].strip().strip('"') for line in st if line.strip()]
    changed_non_meta = [p for p in changed_paths if p not in ("LIVE_STATUS.md", "CHANGELOG.md")]
    summary = args.message or f"auto-sync: update {len(changed_non_meta) or len(changed_paths)} file(s)"
    append_changelog(summary, changed_non_meta or changed_paths)
    run_git(["add", "-A"])
    run_git(["commit", "-m", summary])
    fp_path.write_text(fp_now, encoding="utf-8")

    if not args.no_push:
        run_git(["push", "-u", "origin", BRANCH])
        commit_id = run_git(["rev-parse", "--short", "HEAD"]).stdout.strip()
        print(f"[{now_str()}] Synced & pushed {commit_id}: {summary} (files={len(items)}, {total_mb:.2f} MB)", flush=True)
    else:
        print(f"[{now_str()}] Committed locally (no-push): {summary}", flush=True)


if __name__ == "__main__":
    main()
