#!/bin/bash
# 守护脚本：监控 URPC 和 MC-Net 两个队列，任一跑完后自动启动 DCDT 接替。
# 用法: nohup bash runs/watch_and_launch_dcdt.sh > runs/watch-dcdt.log 2>&1 &
set -u

ROOT="/home/zyf/Desktop/第二方向"
PY="/home/zyf/anaconda3/envs/mamba/bin/python"
URPC_PID=3989745
MCNET_PID=3992635
DCDT_STARTED=0

log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

log "守护脚本启动，监控 URPC($URPC_PID) 和 MC-Net($MCNET_PID)，任一结束后启动 DCDT"

while true; do
    urpc_alive=0; mcnet_alive=0
    kill -0 "$URPC_PID" 2>/dev/null && urpc_alive=1
    kill -0 "$MCNET_PID" 2>/dev/null && mcnet_alive=1

    if [ "$DCDT_STARTED" -eq 0 ]; then
        # DCDT 尚未启动：任一队列结束就启动
        if [ "$urpc_alive" -eq 0 ] || [ "$mcnet_alive" -eq 0 ]; then
            log "检测到队列结束 (URPC alive=$urpc_alive, MCNET alive=$mcnet_alive)，启动 DCDT"
            # 检查 GPU 显存是否够（DCDT 需 ~7.2GB，留 1GB 余量）
            free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
            if [ -n "$free_mb" ] && [ "$free_mb" -lt 9000 ]; then
                log "显存不足 (free=${free_mb}MB < 9000MB)，等待 60s 重试"
                sleep 60
                continue
            fi
            nohup "$PY" "$ROOT/runs/dispatch-next3.py" --methods DCDT --tag seedfix-r1 \
                > "$ROOT/runs/dispatch-dcdt.log" 2>&1 &
            log "DCDT 队列已启动 PID=$!"
            DCDT_STARTED=1
        fi
    else
        # DCDT 已启动：等两个原队列都结束后，守护脚本也退出
        if [ "$urpc_alive" -eq 0 ] && [ "$mcnet_alive" -eq 0 ]; then
            log "URPC 和 MC-Net 均已结束，DCDT 已在跑，守护脚本退出"
            exit 0
        fi
    fi

    sleep 60
done
