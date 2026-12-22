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
    print(f"[待機 {seconds:.0f}s] {label} ...")
    remaining = int(seconds)
    while remaining > 0:
        print(f"  {remaining}...", flush=True)
        time.sleep(1.0)
        remaining -= 1
    frac = seconds - int(seconds)
    if frac > 0:
        time.sleep(frac)


def prompt_float(message: str, default: float) -> float:
    raw = input(f"{message} (既定値 {default}): ").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        print(f"  入力が無効です。既定値 {default} を使用します")
        return default


def run_cycle(
    client: VRChatOSCClient,
    mode: str,
    hold_sec: float,
    wait_sec: float,
) -> None:
    """Run one cast -> wait -> reel cycle for quick manual timing check."""
    print(f"\n[サイクルテスト] 方式={mode}, 押し時間={hold_sec:.2f}s, 待機={wait_sec:.2f}s")
    print("  1回目トリガー（キャスト）...")
    trigger_mode(client, mode, hold_sec)
    print(f"  {wait_sec:.2f}s 待機中...")
    time.sleep(max(0.1, wait_sec))
    print("  2回目トリガー（巻き上げ）...")
    trigger_mode(client, mode, hold_sec)
    print("  完了。\n")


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
VRChat OSC 接続テストツール -> {host}:{port}
送信前の遅延時間: {delay:.1f}s (ゲームへ戻る・裏で確認する時間)
先に VRChat 内で有効化: Action Menu -> Options -> OSC -> Enabled
========================================
  [1] 接続確認: Jump (/input/Jump)          <- ジャンプすれば OSC 通信OK
  [2] 接続確認: 視点の左右微動 (LookHorizontal)
  [3] 右手使用テスト: /input/UseRight      (int 1->0)
  [4] 右手トリガー軸: /input/UseAxisRight  (float 1.0->0.0)
  [5] 左手使用テスト: /input/UseLeft       (int 1->0)
  [6] 右手掴みテスト: /input/GrabRight     (int 1->0)
  [7] 右手掴み軸テスト: /input/GrabAxisRight (float 1.0->0.0)
  [8] 比較テスト: 前面マウス左クリック (VRChat を前面にしてください)
  [9] 2連続テスト: キャスト -> 待機 -> 巻き上げ
  [d] 遅延時間 / 押し時間を変更
  [r] よく使う OSC 入力をすべて 0 に緊急リセット
  [0] 終了
"""
    )


def interactive_loop(client: VRChatOSCClient, delay: float) -> None:
    hold_sec = 0.15
    print_menu(client.host, client.port, delay)

    while True:
        choice = input("操作を選択 > ").strip().lower()
        if choice == "0" or choice == "q":
            break
        if choice == "h":
            print_menu(client.host, client.port, delay)
            continue
        if choice == "d":
            delay = max(0.0, prompt_float("送信前の遅延秒数", delay))
            hold_sec = max(0.02, prompt_float("1回の押し時間(秒)", hold_sec))
            print(f"更新しました: 遅延={delay:.1f}s, 押し時間={hold_sec:.2f}s")
            continue
        if choice == "r":
            client.reset_inputs(DEFAULT_BUTTONS, DEFAULT_AXES)
            print("よく使う OSC 入力へ 0 / 0.0 リセット信号を送信しました。")
            continue

        if choice == "1":
            countdown(delay, "/input/Jump を送信します")
            client.tap_button("Jump", hold_sec=hold_sec)
            print("/input/Jump (1 -> 0) を送信しました。ジャンプするか確認してください。")
        elif choice == "2":
            countdown(delay, "/input/LookHorizontal (右 -> 左) を送信します")
            client.pulse_axis("LookHorizontal", value=0.6, hold_sec=0.25)
            time.sleep(0.2)
            client.pulse_axis("LookHorizontal", value=-0.6, hold_sec=0.25)
            print("/input/LookHorizontal を送信しました。視点がわずかに動くか確認してください。")
        elif choice == "3":
            countdown(delay, "/input/UseRight を送信します")
            client.tap_button("UseRight", hold_sec=hold_sec)
            print(f"/input/UseRight (押し時間 {hold_sec:.2f}s) を送信しました。")
        elif choice == "4":
            countdown(delay, "/input/UseAxisRight を送信します")
            client.pulse_axis("UseAxisRight", value=1.0, hold_sec=hold_sec)
            print(f"/input/UseAxisRight (1.0, 押し時間 {hold_sec:.2f}s) を送信しました。")
        elif choice == "5":
            countdown(delay, "/input/UseLeft を送信します")
            client.tap_button("UseLeft", hold_sec=hold_sec)
            print(f"/input/UseLeft (押し時間 {hold_sec:.2f}s) を送信しました。")
        elif choice == "6":
            countdown(delay, "/input/GrabRight を送信します")
            client.tap_button("GrabRight", hold_sec=hold_sec)
            print(f"/input/GrabRight (押し時間 {hold_sec:.2f}s) を送信しました。")
        elif choice == "7":
            countdown(delay, "/input/GrabAxisRight を送信します")
            client.pulse_axis("GrabAxisRight", value=1.0, hold_sec=hold_sec)
            print(f"/input/GrabAxisRight (1.0, 押し時間 {hold_sec:.2f}s) を送信しました。")
        elif choice == "8":
            click_delay = max(2.0, delay)
            countdown(click_delay, "VRChat ウィンドウへ切り替えてください。前面左クリックを送信します")
            send_left_mouse_click(hold_sec=hold_sec)
            print(f"前面マウス左クリック (押し時間 {hold_sec:.2f}s) を送信しました。")
        elif choice == "9":
            print("選択可能な方式: UseRight / UseAxisRight / UseLeft / GrabRight / GrabAxisRight / MouseLeft")
            mode = input("入力方式 (既定値 UseRight): ").strip() or "UseRight"
            if mode not in ("UseRight", "UseAxisRight", "UseLeft", "GrabRight", "GrabAxisRight", "MouseLeft"):
                print(f"未対応の方式です: {mode}")
                continue
            wait_sec = max(0.2, prompt_float("2回の送信間隔(秒)", 3.0))
            cycle_delay = max(2.0, delay) if mode == "MouseLeft" else delay
            countdown(cycle_delay, f"{mode} の2連続テストを実行します")
            run_cycle(client, mode, hold_sec, wait_sec)
        else:
            print("無効な選択です。h でメニューを再表示できます。")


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
                countdown(args.delay, f"{args.action} を送信します")
                if args.action == "LookHorizontal":
                    client.pulse_axis("LookHorizontal", value=0.6, hold_sec=0.25)
                    time.sleep(0.2)
                    client.pulse_axis("LookHorizontal", value=-0.6, hold_sec=0.25)
                else:
                    trigger_mode(client, args.action, hold_sec=args.hold)
                print(f"実行しました: {args.action}")
                return 0

            interactive_loop(client, delay=args.delay)
        except KeyboardInterrupt:
            print("\n中断シグナルを受け取りました。全 OSC 入力をリセットしています...")
            client.reset_inputs(DEFAULT_BUTTONS, DEFAULT_AXES)
        finally:
            client.reset_all()
    print("安全に終了しました。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
