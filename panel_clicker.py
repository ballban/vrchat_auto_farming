"""Safe panel click driver for VRChat Desktop world-space UI boards.

Uses dynamic normalized coordinates produced by vision_panel.py.
Verified working sequence in VRChat Desktop (no Alt tap):
  1. Bring VRChat to foreground (SetForegroundWindow, no Alt).
  2. Hold VK_TAB (0x09) so moving the mouse unlocks the cursor without turning.
  3. SetCursorPos + 2px relative MOUSEEVENTF_MOVE wiggle (refreshes Unity hover).
  4. SendInput left-button down (hold 0.22s) / up.
  5. Release VK_TAB, restore cursor position and previous foreground window.
"""

from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes

import win32gui

from osc_client import VRChatOSCClient

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

KEYEVENTF_KEYUP = 0x0002
VK_TAB = 0x09
SCAN_TAB = 0x0F

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", _INPUT_UNION),
    ]


class _POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


def _send_input_item(inp: _INPUT) -> int:
    if sys.platform != "win32":
        return 0
    return int(ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)))


def _send_tab(pressed: bool) -> int:
    flags = 0 if pressed else KEYEVENTF_KEYUP
    inp = _INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=_KEYBDINPUT(VK_TAB, SCAN_TAB, flags, 0, None)))
    return _send_input_item(inp)


def _send_mouse_button(down: bool) -> int:
    flags = MOUSEEVENTF_LEFTDOWN if down else MOUSEEVENTF_LEFTUP
    inp = _INPUT(type=INPUT_MOUSE, union=_INPUT_UNION(mi=_MOUSEINPUT(0, 0, 0, flags, 0, None)))
    return _send_input_item(inp)


def _send_mouse_wiggle(dx: int, dy: int = 0) -> int:
    inp = _INPUT(type=INPUT_MOUSE, union=_INPUT_UNION(mi=_MOUSEINPUT(dx, dy, 0, MOUSEEVENTF_MOVE, 0, None)))
    return _send_input_item(inp)


def normalized_to_screen(hwnd: int, nx: float, ny: float) -> tuple[int, int]:
    """Convert normalized client coordinates [0, 1] into desktop screen pixels."""
    left, top, right, bottom = win32gui.GetClientRect(hwnd)
    width = max(1, right - left)
    height = max(1, bottom - top)
    scr_x, scr_y = win32gui.ClientToScreen(hwnd, (0, 0))
    px = int(round(scr_x + max(0.0, min(1.0, nx)) * width))
    py = int(round(scr_y + max(0.0, min(1.0, ny)) * height))
    return px, py


def _focus_window(hwnd: int) -> bool:
    """Bring target window to foreground without sending Alt (which disrupts Tab in Unity)."""
    if not hwnd or not win32gui.IsWindow(hwnd) or win32gui.IsIconic(hwnd):
        return False
    if win32gui.GetForegroundWindow() == hwnd:
        return True
    try:
        win32gui.SetForegroundWindow(hwnd)
    except Exception:  # noqa: BLE001
        pass
    time.sleep(0.25)
    return win32gui.GetForegroundWindow() == hwnd


class PanelClicker:
    """Executes brief foreground VK_TAB + left-click bursts with diagnostics and restore."""

    def __init__(
        self,
        osc: VRChatOSCClient,
        click_mode: str = "tab_mouse",
        restore_focus: bool = True,
        focus_wait_sec: float = 0.30,
        tab_hold_sec: float = 0.30,
        click_hold_sec: float = 0.22,
    ) -> None:
        self.osc = osc
        self.click_mode = click_mode
        self.restore_focus = restore_focus
        self.focus_wait_sec = max(0.04, float(focus_wait_sec))
        self.tab_hold_sec = max(0.04, float(tab_hold_sec))
        self.click_hold_sec = max(0.04, float(click_hold_sec))
        self.last_diag: str = ""

    def click_points(
        self,
        hwnd: int,
        points: list[tuple[float, float]],
        gap_sec: float = 0.50,
    ) -> None:
        if not points:
            return
        if sys.platform != "win32":
            raise RuntimeError("Tab + mouse clicking is only supported on Windows.")
        if not hwnd or not win32gui.IsWindow(hwnd) or win32gui.IsIconic(hwnd):
            raise RuntimeError("VRChat ウィンドウが無効または最小化されているため、パネルをクリックできません。")

        user32 = ctypes.windll.user32
        prev_fg = win32gui.GetForegroundWindow()
        orig_pt = _POINT()
        has_orig_pt = bool(user32.GetCursorPos(ctypes.byref(orig_pt)))
        switched = False
        tab_held = False
        fg_ok = False
        tab_sent = 0
        down_sent = 0
        up_sent = 0
        last_px = (0, 0)
        actual_px = (0, 0)

        try:
            if prev_fg != hwnd:
                switched = True
                fg_ok = _focus_window(hwnd)
                if self.focus_wait_sec > 0.25:
                    time.sleep(self.focus_wait_sec - 0.25)
            else:
                fg_ok = True

            tab_sent = _send_tab(True)
            tab_held = tab_sent > 0
            time.sleep(self.tab_hold_sec)

            for idx, (nx, ny) in enumerate(points):
                sx, sy = normalized_to_screen(hwnd, nx, ny)
                last_px = (sx, sy)
                user32.SetCursorPos(sx, sy)
                time.sleep(0.20)
                _send_mouse_wiggle(2, 0)
                time.sleep(0.08)
                _send_mouse_wiggle(-2, 0)
                time.sleep(0.12)
                cur_pt = _POINT()
                if user32.GetCursorPos(ctypes.byref(cur_pt)):
                    actual_px = (int(cur_pt.x), int(cur_pt.y))
                down_sent = _send_mouse_button(True)
                time.sleep(self.click_hold_sec)
                up_sent = _send_mouse_button(False)
                time.sleep(0.20)
                if idx + 1 < len(points) and gap_sec > 0:
                    time.sleep(gap_sec)
        finally:
            try:
                _send_mouse_button(False)
            except Exception:  # noqa: BLE001
                pass
            if tab_held:
                try:
                    _send_tab(False)
                except Exception:  # noqa: BLE001
                    pass
            if has_orig_pt:
                try:
                    user32.SetCursorPos(orig_pt.x, orig_pt.y)
                except Exception:  # noqa: BLE001
                    pass
            if switched and self.restore_focus and prev_fg and win32gui.IsWindow(prev_fg):
                time.sleep(0.12)
                _focus_window(prev_fg)
            self.last_diag = (
                f"fg_ok={fg_ok} tab={tab_sent} down={down_sent} up={up_sent} "
                f"target_px={last_px} cursor_px={actual_px}"
            )

    def click_point(self, hwnd: int, nx: float, ny: float) -> None:
        self.click_points(hwnd, [(nx, ny)], gap_sec=0.0)
