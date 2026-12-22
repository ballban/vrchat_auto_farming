"""Step 1: Minimal VRChat OSC input & fishing action test script.

Verifies:
1. VRChat is receiving OSC messages on 127.0.0.1:9000 (Jump / LookHorizontal).
2. Which input endpoint actually casts/reels the rod in Pokopoko Farm
   (UseRight / UseAxisRight / UseLeft / GrabRight / GrabAxisRight / mouse click).
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import time

from osc_client import VRChatOSCClient

DEFAULT_BUTTONS = ("Jump", "UseRight", "UseLeft", "GrabRight", "GrabLeft", "MoveForward")
DEFAULT_AXES = ("LookHorizontal", "UseAxisRight", "UseAxisLeft", "GrabAxisRight", "GrabAxisLeft")


def send_left_mouse_click(hold_sec: float = 0.08) -> None:
    """Send a foreground left mouse click via Win32 mouse_event (Windows only)."""
    if sys.platform != "win32":
        raise RuntimeError("Mouse click test is only supported on Windows.")
    mouseeventf_leftdown = 0x0002
    mouseeventf_leftup = 0x0004
    user32 = ctypes.windll.user32
    try:
        user32.mouse_event(mouseeventf_leftdown, 0, 0, 0, 0)
        time.sleep(max(0.02, hold_sec))
    finally:
        user32.mouse_event(mouseeventf_leftup, 0, 0, 0, 0)


def countdown(seconds: float, label: str) -> None:
    if seconds <= 0:
        return
    print(f"[等待 {seconds:.0f}s] {label} ...")
    remaining = int(seconds)
    while remaining > 0:
        print(f"  {remaining}...", flush=True)
        time.sleep(1.0)
        remaining -= 1
    frac = seconds - int(seconds)
    if frac > 0:
        time.sleep(frac)


def prompt_float(message: str, default: float) -> float:
    raw = input(f"{message} (默认 {default}): ").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        print(f"  输入无效，使用默认值 {default}")
        return default


def run_cycle(
    client: VRChatOSCClient,
    mode: str,
    hold_sec: float,
    wait_sec: float,
) -> None:
    """Run one cast -> wait -> reel cycle for quick manual timing check."""
    print(f"\n[循环测试] 方式={mode}, 按住={hold_sec:.2f}s, 等待={wait_sec:.2f}s")
    print("  第 1 次触发（抛竿）...")
    trigger_mode(client, mode, hold_sec)
    print(f"  等待 {wait_sec:.2f}s...")
    time.sleep(max(0.1, wait_sec))
    print("  第 2 次触发（收杆）...")
    trigger_mode(client, mode, hold_sec)
    print("  完成。\n")


def trigger_mode(client: VRChatOSCClient, mode: str, hold_sec: float) -> None:
    if mode in ("UseRight", "UseLeft", "GrabRight", "GrabLeft", "Jump"):
        client.tap_button(mode, hold_sec=hold_sec)
    elif mode in ("UseAxisRight", "UseAxisLeft", "GrabAxisRight", "GrabAxisLeft"):
        client.pulse_axis(mode, value=1.0, hold_sec=hold_sec)
    elif mode == "MouseLeft":
        send_left_mouse_click(hold_sec=hold_sec)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def print_menu(host: str, port: int, delay: float) -> None:
    print(
        f"""
========================================
VRChat OSC 第一步测试工具 -> {host}:{port}
当前触发前延迟: {delay:.1f}s (方便切回游戏或观察后台)
请先在 VRChat 内开启: Action Menu -> Options -> OSC -> Enabled
========================================
  [1] 连接自检: Jump (/input/Jump)          ← 看到角色跳起来说明 OSC 通了
  [2] 连接自检: 视角左右轻转 (LookHorizontal)
  [3] 测试右手使用: /input/UseRight      (int 1->0)
  [4] 测试右手扳机: /input/UseAxisRight  (float 1.0->0.0)
  [5] 测试左手使用: /input/UseLeft       (int 1->0)
  [6] 测试右手抓取: /input/GrabRight     (int 1->0)
  [7] 测试右手抓取轴: /input/GrabAxisRight (float 1.0->0.0)
  [8] 对比测试: 前台鼠标左键点击 (需切到 VRChat 窗口)
  [9] 两连发测试: 抛竿 -> 等待 -> 收杆
  [d] 修改触发前延迟 / 按住时长
  [r] 紧急复位所有常用 OSC 输入为 0
  [0] 退出
"""
    )


def interactive_loop(client: VRChatOSCClient, delay: float) -> None:
    hold_sec = 0.15
    print_menu(client.host, client.port, delay)

    while True:
        choice = input("请选择操作 > ").strip().lower()
        if choice == "0" or choice == "q":
            break
        if choice == "h":
            print_menu(client.host, client.port, delay)
            continue
        if choice == "d":
            delay = max(0.0, prompt_float("触发前延迟秒数", delay))
            hold_sec = max(0.02, prompt_float("单次按住秒数", hold_sec))
            print(f"已更新: 延迟={delay:.1f}s, 按住={hold_sec:.2f}s")
            continue
        if choice == "r":
            client.reset_inputs(DEFAULT_BUTTONS, DEFAULT_AXES)
            print("已发送所有常用 OSC 输入的 0/0.0 复位信号。")
            continue

        if choice == "1":
            countdown(delay, "准备发送 /input/Jump")
            client.tap_button("Jump", hold_sec=hold_sec)
            print("已发送 /input/Jump (1 -> 0)。观察角色是否跳跃。")
        elif choice == "2":
            countdown(delay, "准备发送 /input/LookHorizontal (右转 -> 左转)")
            client.pulse_axis("LookHorizontal", value=0.6, hold_sec=0.25)
            time.sleep(0.2)
            client.pulse_axis("LookHorizontal", value=-0.6, hold_sec=0.25)
            print("已发送 /input/LookHorizontal。观察视角是否轻微摆动。")
        elif choice == "3":
            countdown(delay, "准备发送 /input/UseRight")
            client.tap_button("UseRight", hold_sec=hold_sec)
            print(f"已发送 /input/UseRight (按住 {hold_sec:.2f}s)。")
        elif choice == "4":
            countdown(delay, "准备发送 /input/UseAxisRight")
            client.pulse_axis("UseAxisRight", value=1.0, hold_sec=hold_sec)
            print(f"已发送 /input/UseAxisRight (1.0, 按住 {hold_sec:.2f}s)。")
        elif choice == "5":
            countdown(delay, "准备发送 /input/UseLeft")
            client.tap_button("UseLeft", hold_sec=hold_sec)
            print(f"已发送 /input/UseLeft (按住 {hold_sec:.2f}s)。")
        elif choice == "6":
            countdown(delay, "准备发送 /input/GrabRight")
            client.tap_button("GrabRight", hold_sec=hold_sec)
            print(f"已发送 /input/GrabRight (按住 {hold_sec:.2f}s)。")
        elif choice == "7":
            countdown(delay, "准备发送 /input/GrabAxisRight")
            client.pulse_axis("GrabAxisRight", value=1.0, hold_sec=hold_sec)
            print(f"已发送 /input/GrabAxisRight (1.0, 按住 {hold_sec:.2f}s)。")
        elif choice == "8":
            click_delay = max(2.0, delay)
            countdown(click_delay, "请立即切回 VRChat 窗口，即将发送前台鼠标左键点击")
            send_left_mouse_click(hold_sec=hold_sec)
            print(f"已发送前台鼠标左键点击 (按住 {hold_sec:.2f}s)。")
        elif choice == "9":
            print("可选方式: UseRight / UseAxisRight / UseLeft / GrabRight / GrabAxisRight / MouseLeft")
            mode = input("输入方式 (默认 UseRight): ").strip() or "UseRight"
            if mode not in ("UseRight", "UseAxisRight", "UseLeft", "GrabRight", "GrabAxisRight", "MouseLeft"):
                print(f"不支持的方式: {mode}")
                continue
            wait_sec = max(0.2, prompt_float("两次触发间隔秒数", 3.0))
            cycle_delay = max(2.0, delay) if mode == "MouseLeft" else delay
            countdown(cycle_delay, f"准备执行 {mode} 两连发测试")
            run_cycle(client, mode, hold_sec, wait_sec)
        else:
            print("无效选项，输入 h 重新查看菜单。")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VRChat OSC Step 1 test tool")
    parser.add_argument("--host", default="127.0.0.1", help="VRChat OSC host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=9000, help="VRChat OSC port (default: 9000)")
    parser.add_argument("--delay", type=float, default=2.0, help="Seconds to wait before sending (default: 2.0)")
    parser.add_argument("--hold", type=float, default=0.15, help="Hold duration in seconds (default: 0.15)")
    parser.add_argument(
        "--action",
        choices=("Jump", "LookHorizontal", "UseRight", "UseAxisRight", "UseLeft", "GrabRight", "GrabAxisRight", "MouseLeft"),
        help="Send a single action non-interactively and exit",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with VRChatOSCClient(host=args.host, port=args.port) as client:
        try:
            if args.action:
                countdown(args.delay, f"准备发送 {args.action}")
                if args.action == "LookHorizontal":
                    client.pulse_axis("LookHorizontal", value=0.6, hold_sec=0.25)
                    time.sleep(0.2)
                    client.pulse_axis("LookHorizontal", value=-0.6, hold_sec=0.25)
                else:
                    trigger_mode(client, args.action, hold_sec=args.hold)
                print(f"已执行: {args.action}")
                return 0

            interactive_loop(client, delay=args.delay)
        except KeyboardInterrupt:
            print("\n收到中断信号，正在复位所有 OSC 输入...")
            client.reset_inputs(DEFAULT_BUTTONS, DEFAULT_AXES)
        finally:
            client.reset_all()
    print("已安全退出。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
