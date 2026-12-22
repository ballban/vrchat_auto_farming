"""Background window capture for Windows using PrintWindow (PW_RENDERFULLCONTENT).

Allows capturing an occluded (non-minimized) VRChat window without bringing it
to the foreground or hijacking the mouse cursor. Properly releases all GDI
handles on every frame so long AFK sessions do not leak resources.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass

import numpy as np
import win32gui
import win32ui

PW_CLIENTONLY = 0x00000001
PW_RENDERFULLCONTENT = 0x00000002

SRCCOPY = 0x00CC0020
BI_RGB = 0
DIB_RGB_COLORS = 0


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    width: int
    height: int

    def label(self) -> str:
        return f"{self.title} ({self.width}x{self.height}) [0x{self.hwnd:X}]"


def list_capturable_windows(min_size: int = 120) -> list[WindowInfo]:
    """Return visible top-level windows sorted with VRChat first."""
    results: list[WindowInfo] = []

    def _enum_cb(hwnd: int, _extra: int) -> None:
        if not win32gui.IsWindowVisible(hwnd):
            return
        title = win32gui.GetWindowText(hwnd).strip()
        if not title:
            return
        try:
            left, top, right, bottom = win32gui.GetClientRect(hwnd)
        except win32gui.error:
            return
        w, h = right - left, bottom - top
        if w < min_size or h < min_size:
            return
        results.append(WindowInfo(hwnd=hwnd, title=title, width=w, height=h))

    win32gui.EnumWindows(_enum_cb, 0)
    results.sort(key=lambda info: (0 if info.title.lower() == "vrchat" else 1 if "vrchat" in info.title.lower() else 2, info.title.lower()))
    return results


def find_vrchat_window() -> WindowInfo | None:
    """Find the most likely VRChat window."""
    for info in list_capturable_windows(min_size=1):
        if info.title.lower() == "vrchat":
            return info
    for info in list_capturable_windows(min_size=1):
        if "vrchat" in info.title.lower():
            return info
    return None


def _bitmap_to_rgb(mem_dc_handle: int, bmp_handle: int, width: int, height: int) -> np.ndarray:
    """Read a GDI bitmap into a contiguous (H, W, 3) uint8 RGB array (top-down)."""
    bmi = BITMAPINFO()
    bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bmi.bmiHeader.biWidth = width
    bmi.bmiHeader.biHeight = -height  # negative = top-down DIB
    bmi.bmiHeader.biPlanes = 1
    bmi.bmiHeader.biBitCount = 32
    bmi.bmiHeader.biCompression = BI_RGB

    buf = np.empty((height, width, 4), dtype=np.uint8)
    lines = ctypes.windll.gdi32.GetDIBits(
        mem_dc_handle,
        bmp_handle,
        0,
        height,
        buf.ctypes.data_as(ctypes.c_void_p),
        ctypes.byref(bmi),
        DIB_RGB_COLORS,
    )
    if lines != height:
        raise RuntimeError(f"GetDIBits returned {lines} lines (expected {height})")

    # Convert BGRA -> RGB without needing OpenCV.
    return np.ascontiguousarray(buf[:, :, 2::-1])


def capture_window_rgb(hwnd: int) -> tuple[np.ndarray | None, str | None]:
    """Capture the client area of a window as an (H, W, 3) RGB uint8 array.

    Returns (image, error_message). On success error_message is None.
    """
    if not hwnd or not win32gui.IsWindow(hwnd):
        return None, "対象ウィンドウが閉じられたか無効です"
    if win32gui.IsIconic(hwnd):
        return None, "対象ウィンドウが最小化されています（元に戻し、他のウィンドウの裏に配置してください）"

    try:
        cl_left, cl_top, cl_right, cl_bottom = win32gui.GetClientRect(hwnd)
        cl_w, cl_h = cl_right - cl_left, cl_bottom - cl_top
        if cl_w <= 0 or cl_h <= 0:
            return None, "対象ウィンドウのサイズが無効です"
    except win32gui.error as exc:
        return None, f"ウィンドウサイズの取得に失敗しました: {exc}"

    hwnd_dc = None
    mfc_dc = None
    save_dc = None
    bitmap = None
    old_obj = None

    try:
        hwnd_dc = win32gui.GetWindowDC(hwnd)
        mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
        save_dc = mfc_dc.CreateCompatibleDC()
        bitmap = win32ui.CreateBitmap()
        bitmap.CreateCompatibleBitmap(mfc_dc, cl_w, cl_h)
        old_obj = save_dc.SelectObject(bitmap)

        user32 = ctypes.windll.user32
        ok = user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), PW_CLIENTONLY | PW_RENDERFULLCONTENT)
        if not ok:
            # Fallback to full window render when PW_CLIENTONLY is rejected.
            win_left, win_top, win_right, win_bottom = win32gui.GetWindowRect(hwnd)
            scr_left, scr_top = win32gui.ClientToScreen(hwnd, (0, 0))
            full_w, full_h = win_right - win_left, win_bottom - win_top
            if full_w > 0 and full_h > 0:
                save_dc.SelectObject(old_obj)
                old_obj = None
                win32gui.DeleteObject(bitmap.GetHandle())
                bitmap = win32ui.CreateBitmap()
                bitmap.CreateCompatibleBitmap(mfc_dc, full_w, full_h)
                old_obj = save_dc.SelectObject(bitmap)

                ok = user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), PW_RENDERFULLCONTENT)
                if ok:
                    full_rgb = _bitmap_to_rgb(save_dc.GetSafeHdc(), bitmap.GetHandle(), full_w, full_h)
                    off_x = max(0, scr_left - win_left)
                    off_y = max(0, scr_top - win_top)
                    cropped = full_rgb[off_y : off_y + cl_h, off_x : off_x + cl_w]
                    if cropped.shape[0] > 0 and cropped.shape[1] > 0:
                        return np.ascontiguousarray(cropped), None

            # Last resort: standard BitBlt (works when window is visible on screen).
            save_dc.SelectObject(old_obj)
            old_obj = None
            win32gui.DeleteObject(bitmap.GetHandle())
            bitmap = win32ui.CreateBitmap()
            bitmap.CreateCompatibleBitmap(mfc_dc, cl_w, cl_h)
            old_obj = save_dc.SelectObject(bitmap)
            save_dc.BitBlt((0, 0), (cl_w, cl_h), mfc_dc, (0, 0), SRCCOPY)

        rgb = _bitmap_to_rgb(save_dc.GetSafeHdc(), bitmap.GetHandle(), cl_w, cl_h)
        return rgb, None
    except Exception as exc:  # noqa: BLE001
        return None, f"キャプチャに失敗しました: {exc}"
    finally:
        if save_dc is not None and old_obj is not None:
            try:
                save_dc.SelectObject(old_obj)
            except Exception:  # noqa: BLE001
                pass
        if bitmap is not None:
            try:
                win32gui.DeleteObject(bitmap.GetHandle())
            except Exception:  # noqa: BLE001
                pass
        if save_dc is not None:
            try:
                save_dc.DeleteDC()
            except Exception:  # noqa: BLE001
                pass
        if mfc_dc is not None:
            try:
                mfc_dc.DeleteDC()
            except Exception:  # noqa: BLE001
                pass
        if hwnd_dc is not None:
            try:
                win32gui.ReleaseDC(hwnd, hwnd_dc)
            except Exception:  # noqa: BLE001
                pass


def is_frame_mostly_black(rgb: np.ndarray, mean_threshold: float = 1.5) -> bool:
    """Quick sanity check to detect black captures caused by GPU surface restrictions."""
    if rgb.size == 0:
        return True
    # Sample a strided subset so this check stays virtually free.
    sample = rgb[::8, ::8]
    return float(sample.mean()) < mean_threshold
