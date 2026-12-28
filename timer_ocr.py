"""Lightweight remaining-time and dish-name OCR for Pokopoko Farm cooking panels.

Uses Windows' built-in Windows.Media.Ocr engine via a hidden PowerShell helper
(zero third-party pip packages required). Batches all currently cooking slots
and visible recipe rows into a single call (~0.25-0.55s) and returns:
- remaining seconds per 1-based cooking slot
- dish names per 1-based cooking slot (e.g. "Roast Chicken")
- dish names per 1-based recipe row (e.g. "Gingerbread Cookie")
"""

from __future__ import annotations

import atexit
from difflib import SequenceMatcher
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vision_panel import BoxNorm

_PS_SCRIPT_PATH: Path | None = None

_PS_OCR_SCRIPT = r'''
param([string]$PathsJoined)
$Paths = $PathsJoined -split '\|'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($op, $type) {
    $m = $asTaskGeneric.MakeGenericMethod($type)
    $t = $m.Invoke($null, @($op))
    $t.Wait(-1) | Out-Null
    return $t.Result
}
[Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.SoftwareBitmap, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
[Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
[Windows.Storage.Streams.DataWriter, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null

$eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage((New-Object Windows.Globalization.Language("en-US")))
if (-not $eng) {
    $eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}
if (-not $eng) {
    exit 0
}
foreach ($p in $Paths) {
    if (-not $p -or -not (Test-Path -LiteralPath $p)) { continue }
    $bytes = [System.IO.File]::ReadAllBytes($p)
    $mem = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
    $dw = New-Object Windows.Storage.Streams.DataWriter($mem)
    $dw.WriteBytes($bytes)
    [void](Await ($dw.StoreAsync()) ([uint32]))
    $mem.Seek(0)
    $dec = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($mem)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bmp = Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $res = Await ($eng.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
    $dw.DetachStream() | Out-Null
    $dw.Dispose()
    $mem.Dispose()
    $key = [System.IO.Path]::GetFileName($p)
    $linesText = ($res.Lines | ForEach-Object { $_.Text }) -join ' || '
    Write-Output ($key + " => " + $linesText)
}
'''


def _ensure_ps_script() -> Path:
    global _PS_SCRIPT_PATH
    if _PS_SCRIPT_PATH is not None and _PS_SCRIPT_PATH.exists():
        return _PS_SCRIPT_PATH
    fp = Path(tempfile.gettempdir()) / "vrchat_farm_timer_ocr.ps1"
    fp.write_text(_PS_OCR_SCRIPT, encoding="utf-8")
    _PS_SCRIPT_PATH = fp
    return fp


def parse_remaining_seconds(text: str) -> int | None:
    """Parse VRChat cooking timer strings like '2:33 left', '2-33 left', '1:02:05', '45s'."""
    if not text:
        return None
    s = text.strip().lower()
    # Normalize common OCR punctuation variants seen in small colon glyphs.
    s = s.replace("o", "0") if re.fullmatch(r"[\do:\-\.,;•·'\s]+(left)?", s) else s

    # H:MM:SS
    m_hms = re.search(r"(\d{1,2})\s*[:\-.,;•·'—`]\s*(\d{2})\s*[:\-.,;•·'—`]\s*(\d{2})", s)
    if m_hms:
        hh, mm, ss = int(m_hms.group(1)), int(m_hms.group(2)), int(m_hms.group(3))
        if mm < 60 and ss < 60:
            total = hh * 3600 + mm * 60 + ss
            if 0 < total <= 24 * 3600:
                return total

    # M:SS (e.g. "2:33 left", "2-33 left", "12.05 left")
    m_ms = re.search(r"(\d{1,2})\s*[:\-.,;•·'—`]\s*(\d{2})", s)
    if m_ms:
        mm, ss = int(m_ms.group(1)), int(m_ms.group(2))
        if ss < 60:
            total = mm * 60 + ss
            if 0 < total <= 24 * 3600:
                return total

    # "4m 24s" / "1h 2m" / "45s"
    hh = mm = ss = 0
    found = False
    m_h = re.search(r"(\d{1,2})\s*h\b", s)
    m_m = re.search(r"(\d{1,2})\s*m\b", s)
    m_s = re.search(r"(\d{1,2})\s*s\b", s)
    if m_h:
        hh = int(m_h.group(1))
        found = True
    if m_m:
        mm = int(m_m.group(1))
        found = True
    if m_s:
        ss = int(m_s.group(1))
        found = True
    if found:
        total = hh * 3600 + mm * 60 + ss
        if 0 < total <= 24 * 3600:
            return total

    return None


def clean_dish_name(text: str) -> str:
    """Extract a clean dish name from OCR output (strips duration/coins/XP metadata)."""
    if not text:
        return ""
    s = re.sub(r"\s+", " ", text).strip()
    # Cut off trailing recipe metadata like "6m 10s · 25,000 coins · 1,820 XP" or "0:42 left".
    s = re.split(
        r"\s+(?:\d{1,2}\s*[hms]\b|\d{1,2}\s*[:\-.,;]\s*\d{2}\b|[\u00b7\u2022\|]|coins?\b|xp\b|left\b)",
        s,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    s = re.sub(r"^[^A-Za-z]+", "", s)
    s = re.sub(r"[^A-Za-z0-9'&\-\s]+$", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) < 2 or not re.search(r"[A-Za-z]{2,}", s):
        return ""
    return s


def normalize_dish_key(name: str) -> str:
    """Normalize a dish name for fuzzy case-insensitive matching."""
    return re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).strip()


def match_dish_name(ocr_name: str, target_name: str, min_ratio: float = 0.72) -> bool:
    """Return True if ocr_name matches target_name (exact, substring, or fuzzy)."""
    a = normalize_dish_key(ocr_name)
    b = normalize_dish_key(target_name)
    if not a or not b:
        return False
    if a == b or b in a or (len(a) >= 4 and a in b):
        return True
    return SequenceMatcher(None, a, b).ratio() >= min_ratio


def _parse_slot_lines(raw_text: str) -> tuple[str, int | None]:
    """Parse 'Dish Name || 0:42 left' returned from Windows.Media.Ocr Lines."""
    if not raw_text:
        return ("", None)
    parts = [p.strip() for p in raw_text.split("||") if p.strip()]
    dish_name = ""
    rem_sec: int | None = None
    for part in parts:
        sec = parse_remaining_seconds(part)
        if sec is not None and rem_sec is None:
            rem_sec = sec
            # In case a single OCR line glued dish name + timer together.
            if not dish_name:
                maybe_name = clean_dish_name(part)
                if maybe_name and len(maybe_name) >= 3:
                    dish_name = maybe_name
            continue
        if not dish_name:
            cand = clean_dish_name(part)
            if cand:
                dish_name = cand
    if rem_sec is None:
        rem_sec = parse_remaining_seconds(" ".join(parts))
    return (dish_name, rem_sec)


def _find_progress_bar_top(rgb: np.ndarray, box: BoxNorm) -> int | None:
    """Locate the top pixel row of a cooking slot's orange progress bar."""
    h, w = rgb.shape[:2]
    x1 = max(0, min(w - 1, int(box.x1 * w)))
    x2 = max(x1 + 1, min(w, int(box.x2 * w)))
    y1 = max(0, min(h - 1, int((box.y1 - 0.18 * box.h) * h)))
    y2 = max(y1 + 1, min(h, int((box.y2 + 0.18 * box.h) * h)))
    patch = rgb[y1:y2, x1:x2].astype(np.int16)
    if patch.size == 0:
        return None
    orange = (
        (patch[:, :, 0] > 195)
        & (patch[:, :, 0] - patch[:, :, 2] > 85)
        & (patch[:, :, 1] > 110)
        & (patch[:, :, 1] < 215)
    )
    rows = np.where(orange.mean(axis=1) > 0.35)[0]
    if len(rows) == 0:
        return None
    return y1 + int(rows[0])


def _render_timer_crop(
    crop_rgb: np.ndarray,
    mode: str = "thr30",
    target_h: float = 64.0,
) -> Image.Image:
    gray = crop_rgb.mean(axis=2)
    h = max(1, gray.shape[0])
    # Target crisp OCR height across 720p..4K windows.
    scale = max(2, min(6, int(round(target_h / h))))
    bg = float(np.percentile(gray, 85))
    hi = Image.fromarray(gray.astype(np.uint8), mode="L").resize(
        (max(1, gray.shape[1] * scale), max(1, gray.shape[0] * scale)),
        Image.Resampling.BICUBIC,
    )
    arr = np.array(hi, dtype=np.float32)
    if mode == "gray":
        out = np.clip((arr - (bg - 85.0)) / 75.0 * 255.0, 0, 255).astype(np.uint8)
    else:
        delta_map = {"thr24": 24.0, "thr30": 30.0, "thr45": 45.0}
        delta = delta_map.get(mode, 30.0)
        out = np.where(arr < bg - delta, 0, 255).astype(np.uint8)
    im = Image.fromarray(out, mode="L")
    padded = Image.new("L", (im.width + 60, im.height + 50), 255)
    padded.paste(im, (30, 25))
    return padded


def _run_ps_ocr(paths: list[Path]) -> dict[str, str]:
    if not paths or sys.platform != "win32":
        return {}
    script = _ensure_ps_script()
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script),
                "-PathsJoined",
                "|".join(str(p) for p in paths),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8.0,
            creationflags=flags,
        )
    except Exception:  # noqa: BLE001
        return {}
    results: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if " => " in line:
            key, val = line.split(" => ", 1)
            results[key.strip()] = val.strip()
    return results


def _extract_slot_crop(rgb: np.ndarray, box: BoxNorm) -> np.ndarray | None:
    """Crop dish name + timer text strictly above the slot's orange progress bar."""
    h, w = rgb.shape[:2]
    bar_top = _find_progress_bar_top(rgb, box)
    box_h_px = max(12, int(round(box.h * h)))
    x1 = max(0, min(w - 1, int((box.x1 + 0.21 * box.w) * w)))
    x2 = max(x1 + 1, min(w, int((box.x1 + 0.99 * box.w) * w)))
    if bar_top is not None:
        y2 = max(4, min(h, bar_top - 2))
        y1 = max(0, min(y2 - 4, bar_top - int(round(box_h_px * 1.05))))
    else:
        y1 = max(0, min(h - 1, int((box.y1 - 0.35 * box.h) * h)))
        y2 = max(y1 + 4, min(h, int((box.y1 + 0.60 * box.h) * h)))
    crop = rgb[y1:y2, x1:x2]
    if crop.shape[0] < 8 or crop.shape[1] < 16:
        return None
    return crop


def _extract_recipe_row_crop(
    rgb: np.ndarray,
    panel: BoxNorm,
    cook_box: BoxNorm,
) -> np.ndarray | None:
    """Crop a recipe row's title text (left of quantity/Cook button, right of icon)."""
    h, w = rgb.shape[:2]
    pw = panel.w
    x1 = max(0, min(w - 1, int((panel.x1 + 0.095 * pw) * w)))
    x2 = max(x1 + 1, min(w, int(min(cook_box.x1 - 0.08 * pw, panel.x1 + 0.56 * pw) * w)))
    y1 = max(0, min(h - 1, int((cook_box.y1 - 0.08 * cook_box.h) * h)))
    y2 = max(y1 + 4, min(h, int((cook_box.y1 + 0.48 * cook_box.h) * h)))
    crop = rgb[y1:y2, x1:x2]
    if crop.shape[0] < 6 or crop.shape[1] < 24:
        return None
    return crop


def _parse_recipe_row_lines(raw_text: str) -> str:
    """Take the dish name from the first OCR line, dropping faded metadata lines."""
    if not raw_text:
        return ""
    for part in raw_text.split("||"):
        cand = clean_dish_name(part)
        # Drop stray single-char OCR artifacts (e.g. 'I' / '|' from faded metadata separator).
        cand = re.sub(r"\s+[Iil1\|]$", "", cand).strip()
        if cand:
            return cand
    return ""


def read_cooking_panel_ocr(
    rgb: np.ndarray,
    slots: list[tuple[BoxNorm, str]],
    panel: BoxNorm | None = None,
    cook_row_targets: dict[int, tuple[Any, bool]] | None = None,
) -> tuple[dict[int, int], dict[int, str], dict[int, str]]:
    """Read timers + dish names for cooking slots and visible recipe rows in one OCR batch.

    Returns (slot_timers, slot_dish_names, recipe_row_names).
    """
    if sys.platform != "win32" or rgb.size == 0:
        return ({}, {}, {})

    slot_targets: list[tuple[int, np.ndarray]] = []
    for idx, (box, state) in enumerate(slots or [], 1):
        if state != "cooking":
            continue
        crop = _extract_slot_crop(rgb, box)
        if crop is not None:
            slot_targets.append((idx, crop))

    row_targets: list[tuple[int, np.ndarray]] = []
    if panel is not None and cook_row_targets:
        for row_idx, (target, _craftable) in sorted(cook_row_targets.items()):
            crop = _extract_recipe_row_crop(rgb, panel, target.box)
            if crop is not None:
                row_targets.append((row_idx, crop))

    if not slot_targets and not row_targets:
        return ({}, {}, {})

    slot_timers: dict[int, int] = {}
    slot_names: dict[int, str] = {}
    row_names: dict[int, str] = {}

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        paths1: list[Path] = []
        for idx, crop in slot_targets:
            fp = tdir / f"s1_{idx}.png"
            _render_timer_crop(crop, "thr30", target_h=96.0).save(fp)
            paths1.append(fp)
        for row_idx, crop in row_targets:
            fp = tdir / f"r1_{row_idx}.png"
            # Stricter threshold suppresses faded duration/coins/XP metadata next to dish names.
            _render_timer_crop(crop, "thr45", target_h=64.0).save(fp)
            paths1.append(fp)

        raw1 = _run_ps_ocr(paths1)
        missed_slots: list[tuple[int, np.ndarray]] = []
        for idx, crop in slot_targets:
            txt = raw1.get(f"s1_{idx}.png", "")
            dish, sec = _parse_slot_lines(txt)
            if dish:
                slot_names[idx] = dish
            if sec is not None:
                slot_timers[idx] = sec
            if not dish or sec is None:
                missed_slots.append((idx, crop))

        missed_rows: list[tuple[int, np.ndarray]] = []
        for row_idx, crop in row_targets:
            txt = raw1.get(f"r1_{row_idx}.png", "")
            dish = _parse_recipe_row_lines(txt)
            if dish:
                row_names[row_idx] = dish
            else:
                missed_rows.append((row_idx, crop))

        # Pass 2: softer threshold only for items missing a timer or dish name.
        if missed_slots or missed_rows:
            paths2: list[Path] = []
            for idx, crop in missed_slots:
                fp = tdir / f"s2_{idx}.png"
                _render_timer_crop(crop, "thr24", target_h=96.0).save(fp)
                paths2.append(fp)
            for row_idx, crop in missed_rows:
                fp = tdir / f"r2_{row_idx}.png"
                _render_timer_crop(crop, "thr30", target_h=64.0).save(fp)
                paths2.append(fp)
            raw2 = _run_ps_ocr(paths2)
            for idx, _crop in missed_slots:
                txt = raw2.get(f"s2_{idx}.png", "")
                dish, sec = _parse_slot_lines(txt)
                if dish and idx not in slot_names:
                    slot_names[idx] = dish
                if sec is not None and idx not in slot_timers:
                    slot_timers[idx] = sec
            for row_idx, _crop in missed_rows:
                txt = raw2.get(f"r2_{row_idx}.png", "")
                dish = _parse_recipe_row_lines(txt)
                if dish and row_idx not in row_names:
                    row_names[row_idx] = dish

    return (slot_timers, slot_names, row_names)


def read_cooking_timers(
    rgb: np.ndarray,
    slots: list[tuple[BoxNorm, str]],
) -> dict[int, int]:
    """Read remaining cooking seconds for all 'cooking' slots (1-based index -> seconds)."""
    timers, _slot_names, _row_names = read_cooking_panel_ocr(rgb, slots)
    return timers


def _cleanup_ps_script() -> None:
    if _PS_SCRIPT_PATH is not None and _PS_SCRIPT_PATH.exists():
        try:
            _PS_SCRIPT_PATH.unlink()
        except OSError:
            pass


atexit.register(_cleanup_ps_script)
