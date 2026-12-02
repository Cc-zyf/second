#!/usr/bin/env python3
"""Colab Live GitHub Publisher & Google Drive Backup Daemon.

Runs alongside an active training queue on Google Colab (zero interruption):
  1. Publishes live dashboard (STATUS.md, status.json, metrics.md) to Cc-zyf/BCP_create.git every 180s.
  2. Syncs code & newly finished test/val JSON metrics to Cc-zyf/second.git ONLY when content changes.
  3. Mirrors finished .done cells & best .pth weights to Google Drive (/content/drive/MyDrive/BCP_second/results_backup).

Usage:
  export GH_PUSH_TOKEN="github_pat_..."
  python3 -u colab_github_sync.py
"""

import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parent
DRIVE_BACKUP_DIR = Path("/content/drive/MyDrive/BCP_second/results_backup")
LOCK_PATH = WORK_DIR / "colab_github_sync.lock"
ASKPASS_PATH = Path("/tmp/.colab_gh_askpass.sh")

BCP_CREATE_REMOTE = "https://github.com/Cc-zyf/BCP_create.git"
SECOND_REMOTE = "https://github.com/Cc-zyf/second.git"
BRANCH = "main"
TZ = timezone(timedelta(hours=8))


def now_str() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S")


def setup_git_auth(token: str):
    """Configure non-interactive GIT_ASKPASS without storing token in .git/config or logs."""
    script = (
        "#!/bin/sh\n"
        'case "$1" in\n'
        '  *Username*) echo "x-access-token" ;;\n'
        '  *Password*) printf "%s\\n" "$GH_PUSH_TOKEN" ;;\n'
        '  *) printf "%s\\n" "$GH_PUSH_TOKEN" ;;\n'
        "esac\n"
    )
    ASKPASS_PATH.write_text(script, encoding="utf-8")
    ASKPASS_PATH.chmod(0o700)
    os.environ["GH_PUSH_TOKEN"] = token
    os.environ["GIT_ASKPASS"] = str(ASKPASS_PATH)
    os.environ["GIT_TERMINAL_PROMPT"] = "0"


def backup_to_drive():
    if not Path("/content/drive/MyDrive").is_dir():
        return 0
    DRIVE_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    copied = 0
    keep_names = (".done", "config.json", "test_metrics.json", "run_summary.json", "training_curve.csv", "training_curve.png")
    for done_flag in (WORK_DIR / "基线").rglob(".done"):
        src_cell = done_flag.parent
        rel_cell = src_cell.relative_to(WORK_DIR / "基线")
        dst_cell = DRIVE_BACKUP_DIR / "基线" / rel_cell
        if (dst_cell / ".done").is_file():
            continue
        dst_cell.mkdir(parents=True, exist_ok=True)
        for fn in keep_names:
            sf = src_cell / fn
            if sf.is_file():
                shutil.copy2(sf, dst_cell / fn)
        ckpt = src_cell / "self_train/unet_best_model.pth"
        if ckpt.is_file():
            (dst_cell / "self_train").mkdir(parents=True, exist_ok=True)
            shutil.copy2(ckpt, dst_cell / "self_train/unet_best_model.pth")
        copied += 1
    for fn in ("bcp_pool_queue_status.json", "dispatch_bcp_pool_queue.log"):
        sp = WORK_DIR / "基线" / fn
        if sp.is_file():
            (DRIVE_BACKUP_DIR / "基线").mkdir(parents=True, exist_ok=True)
            shutil.copy2(sp, DRIVE_BACKUP_DIR / "基线" / fn)
    return copied


def run_bcp_create_once(dry_run: bool = False):
    sys.path.insert(0, str(WORK_DIR))
    import publish_bcp_create as pub

    pub.PROJECT = WORK_DIR
    pub.SANDBOX_ROOT = WORK_DIR / "基线"
    pub.BASE = WORK_DIR / "training-status-bcp-create"
    pub.REPO = pub.BASE / "repo"
    pub.VAL_BASE_PATH = pub.SANDBOX_ROOT / "bcp_val_baseline.json"
    pub.DEFAULT_REMOTE = BCP_CREATE_REMOTE

    return pub.run_once(BCP_CREATE_REMOTE, init=False, render_only=dry_run)


def sync_second_once(dry_run: bool = False):
    sys.path.insert(0, str(WORK_DIR))
    import sync_second_repo as ssr

    # Ensure SECOND_REPO_README.md exists so mirror never drops README.md
    if not (WORK_DIR / "SECOND_REPO_README.md").is_file() and (WORK_DIR / "README.md").is_file():
        shutil.copy2(WORK_DIR / "README.md", WORK_DIR / "SECOND_REPO_README.md")

    repo_dir = WORK_DIR / "second-repo"
    ssr.SRC_ROOT = WORK_DIR
    ssr.REPO_DIR = repo_dir
    ssr.LOCK_PATH = WORK_DIR / "second-repo.lock"
    ssr.REMOTE_URL = SECOND_REMOTE

    items = ssr.collect_allowlist()
    existing_rels = {rel for _, rel in items}
    for extra in ("BCP_Colab_Runner.ipynb", "colab_github_sync.py", "requirements.txt", "SPLIT_MANIFEST.json"):
        ep = WORK_DIR / extra
        if ep.is_file() and extra not in existing_rels:
            items.append((ep, extra))

    if dry_run:
        print(f"[DRY-RUN second] items={len(items)} files ready")
        return True

    # Clone existing second.git on first run so pushes fast-forward cleanly
    if not (repo_dir / ".git").is_dir():
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        res = subprocess.run(
            ["git", "clone", "--depth", "1", "-b", BRANCH, SECOND_REMOTE, str(repo_dir)],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180,
        )
        if res.returncode != 0:
            raise RuntimeError(f"git clone second.git failed:\n{res.stdout}")

    fp_path = repo_dir / ".git/last_sync_fingerprint"
    fp_now = ssr.compute_semantic_fingerprint(items)
    if fp_path.is_file() and fp_path.read_text(encoding="utf-8").strip() == fp_now:
        print(f"[{now_str()}] [second] 无代码或完赛结果变化，跳过推送", flush=True)
        return True

    ssr.sync_mirror(items)
    (repo_dir / "LIVE_STATUS.md").write_text(ssr.generate_live_status_md(), encoding="utf-8")
    ssr.run_git(["add", "-A"])
    st = ssr.run_git(["status", "--porcelain"]).stdout.splitlines()
    if not st:
        fp_path.write_text(fp_now, encoding="utf-8")
        print(f"[{now_str()}] [second] 工作区无变更，跳过推送", flush=True)
        return True

    changed = [line[3:].strip().strip('"') for line in st if line.strip()]
    changed_non_meta = [p for p in changed if p not in ("LIVE_STATUS.md", "CHANGELOG.md")]
    summary = f"colab auto-sync: update {len(changed_non_meta) or len(changed)} file(s)"
    ssr.append_changelog(summary, changed_non_meta or changed)
    ssr.run_git(["add", "-A"])
    ssr.run_git(["commit", "-m", summary])
    ssr.run_git(["pull", "--rebase", "origin", BRANCH], check=False)
    ssr.run_git(["push", "-u", "origin", BRANCH])
    fp_path.write_text(fp_now, encoding="utf-8")
    sha = ssr.run_git(["rev-parse", "--short", "HEAD"]).stdout.strip()
    print(f"[{now_str()}] [second] 推送成功 commit={sha}: {summary}", flush=True)
    return True


def acquire_lock():
    f = open(LOCK_PATH, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        f.write(f"{os.getpid()}\n")
        f.flush()
        return f
    except OSError:
        print("Another colab_github_sync.py is already running; exiting.", file=sys.stderr)
        sys.exit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=180)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.dry_run:
        token = os.environ.get("GH_PUSH_TOKEN", "").strip()
        if not token:
            print("ERROR: Please set GH_PUSH_TOKEN in environment first.", file=sys.stderr)
            sys.exit(1)
        setup_git_auth(token)

    if args.dry_run or args.once:
        run_bcp_create_once(dry_run=args.dry_run)
        sync_second_once(dry_run=args.dry_run)
        if not args.dry_run:
            backup_to_drive()
        return

    _lock = acquire_lock()
    print(f"[{now_str()}] Colab GitHub 实时同步启动 pid={os.getpid()} interval={args.interval}s workdir={WORK_DIR}", flush=True)
    while True:
        try:
            n_drv = backup_to_drive()
            if n_drv:
                print(f"[{now_str()}] 已备份 {n_drv} 个新完赛格到 Google Drive", flush=True)
        except Exception as e:
            print(f"[{now_str()}] [Drive备份异常] {e}", file=sys.stderr, flush=True)
        try:
            run_bcp_create_once(dry_run=False)
        except Exception as e:
            print(f"[{now_str()}] [BCP_create 推送异常] {e}", file=sys.stderr, flush=True)
        try:
            sync_second_once(dry_run=False)
        except Exception as e:
            print(f"[{now_str()}] [second 推送异常] {e}", file=sys.stderr, flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
