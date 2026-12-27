"""Lightweight remaining-time OCR for Pokopoko Farm cooking slots.

Uses Windows' built-in Windows.Media.Ocr engine via a hidden PowerShell helper
(zero third-party pip packages required). Batches all currently cooking slots
into a single call (~0.25-0.45s) and returns remaining seconds per 1-based slot.
"""

from __future__ import annotations

import atexit
import re
import subprocess
import sys
import tempfile
from pathlib import Path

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
    Write-Output ($key + " => " + $res.Text)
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


def _render_timer_crop(crop_rgb: np.ndarray, mode: str = "thr30") -> Image.Image:
    gray = crop_rgb.mean(axis=2)
    h = max(1, gray.shape[0])
    # Target ~64px height so Windows OCR stays crisp across 720p..4K windows.
    scale = max(2, min(6, int(round(64.0 / h))))
    bg = float(np.percentile(gray, 85))
    hi = Image.fromarray(gray.astype(np.uint8), mode="L").resize(
        (max(1, gray.shape[1] * scale), max(1, gray.shape[0] * scale)),
        Image.Resampling.BICUBIC,
    )
    arr = np.array(hi, dtype=np.float32)
    if mode == "gray":
        out = np.clip((arr - (bg - 85.0)) / 75.0 * 255.0, 0, 255).astype(np.uint8)
    else:
        delta = 30.0 if mode == "thr30" else 24.0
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
            timeout=5.0,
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


def read_cooking_timers(
    rgb: np.ndarray,
    slots: list[tuple[BoxNorm, str]],
) -> dict[int, int]:
    """Read remaining cooking seconds for all 'cooking' slots (1-based index -> seconds)."""
    if sys.platform != "win32" or rgb.size == 0 or not slots:
        return {}

    h, w = rgb.shape[:2]
    targets: list[tuple[int, np.ndarray]] = []
    for idx, (box, state) in enumerate(slots, 1):
        if state != "cooking":
            continue
        x1 = max(0, min(w - 1, int((box.x1 + 0.22 * box.w) * w)))
        x2 = max(x1 + 1, min(w, int((box.x1 + 0.96 * box.w) * w)))
        y1 = max(0, min(h - 1, int((box.y1 + 0.24 * box.h) * h)))
        y2 = max(y1 + 1, min(h, int((box.y1 + 0.66 * box.h) * h)))
        crop = rgb[y1:y2, x1:x2]
        if crop.shape[0] >= 4 and crop.shape[1] >= 12:
            targets.append((idx, crop))

    if not targets:
        return {}

    parsed: dict[int, int] = {}
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # Pass 1: crisp binary threshold (best hit rate on VRChat timer text).
        paths1: list[Path] = []
        name_to_idx: dict[str, int] = {}
        for idx, crop in targets:
            fp = tdir / f"p1_{idx}.png"
            _render_timer_crop(crop, "thr30").save(fp)
            paths1.append(fp)
            name_to_idx[fp.name] = idx

        raw1 = _run_ps_ocr(paths1)
        missed: list[tuple[int, np.ndarray]] = []
        for idx, crop in targets:
            txt = raw1.get(f"p1_{idx}.png", "")
            sec = parse_remaining_seconds(txt)
            if sec is not None:
                parsed[idx] = sec
            else:
                missed.append((idx, crop))

        # Pass 2: fallback softer threshold only for slots missed in pass 1.
        if missed:
            paths2: list[Path] = []
            for idx, crop in missed:
                fp = tdir / f"p2_{idx}.png"
                _render_timer_crop(crop, "thr24").save(fp)
                paths2.append(fp)
            raw2 = _run_ps_ocr(paths2)
            for idx, _crop in missed:
                txt = raw2.get(f"p2_{idx}.png", "")
                sec = parse_remaining_seconds(txt)
                if sec is not None:
                    parsed[idx] = sec

    return parsed


def _cleanup_ps_script() -> None:
    if _PS_SCRIPT_PATH is not None and _PS_SCRIPT_PATH.exists():
        try:
            _PS_SCRIPT_PATH.unlink()
        except OSError:
            pass


atexit.register(_cleanup_ps_script)
