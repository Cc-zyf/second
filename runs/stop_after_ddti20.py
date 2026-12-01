#!/usr/bin/env python3
"""监控 CPS DDTI 20% (pid 991741) 跑完后，停掉 dispatch 父进程 (594722)，
阻止其自动启动 TN3K 10%/20%。DDTI 20% 自身的训练与 test 评测会正常完成。
"""

import os
import subprocess
import time

RUN_PID = 991741      # 当前 DDTI 20% 的 run.py 子进程
DISPATCH_PID = 594722  # dispatch-cps-ict.py --methods CPS 父进程


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def main():
    print(f"监控开始: 等 run.py({RUN_PID}) 结束 -> 停 dispatch({DISPATCH_PID})", flush=True)
    while alive(RUN_PID):
        time.sleep(20)
    # run.py 已结束，给 dispatch 写 .done 的窗口留一点余量，但要在启动 TN3K 前拦截
    # dispatch 在 subprocess.run 返回后会立即写 .done 再启动下一个 job，
    # 这里立即 kill dispatch 父进程即可阻止。
    print(f"run.py({RUN_PID}) 已结束，正在停止 dispatch({DISPATCH_PID}) ...", flush=True)
    if alive(DISPATCH_PID):
        try:
            os.kill(DISPATCH_PID, 15)  # SIGTERM
        except Exception as e:
            print(f"SIGTERM 失败: {e}", flush=True)
        time.sleep(3)
        if alive(DISPATCH_PID):
            try:
                os.kill(DISPATCH_PID, 9)  # SIGKILL
                print(f"dispatch({DISPATCH_PID}) 已用 SIGKILL 停止", flush=True)
            except Exception as e:
                print(f"SIGKILL 失败: {e}", flush=True)
        else:
            print(f"dispatch({DISPATCH_PID}) 已停止", flush=True)
    else:
        print(f"dispatch({DISPATCH_PID}) 已不存在", flush=True)
    print("监控结束", flush=True)


if __name__ == "__main__":
    main()
