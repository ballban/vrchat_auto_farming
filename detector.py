"""Pure-NumPy visual bite detector using an EMA baseline inside a user ROI.

Tracks how much the ROI diverges from its recent rolling appearance. Works for:
- Bobber dipping / disappearing
- Water ripples or splash bursts
- Sudden bite prompt icons or color flashes
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DetectionSample:
    score: float
    mean_diff: float
    p95_diff: float
    is_spike: bool
    triggered: bool


class BiteDetector:
    """EMA-baseline frame-difference detector with consecutive-frame debouncing."""

    def __init__(
        self,
        threshold: float = 18.0,
        alpha: float = 0.08,
        confirm_frames: int = 2,
        p95_weight: float = 0.65,
    ) -> None:
        self.threshold = float(threshold)
        self.alpha = float(alpha)
        self.confirm_frames = max(1, int(confirm_frames))
        self.p95_weight = float(max(0.0, min(1.0, p95_weight)))

        self._baseline: np.ndarray | None = None
        self._streak: int = 0

    def reset(self) -> None:
        """Clear baseline and consecutive-spike counter (call after each cast)."""
        self._baseline = None
        self._streak = 0

    def update(self, roi_rgb: np.ndarray, warmup_only: bool = False) -> DetectionSample:
        """Feed a cropped (H, W, 3) RGB uint8 ROI frame and return detection metrics."""
        if roi_rgb.size == 0:
            return DetectionSample(score=0.0, mean_diff=0.0, p95_diff=0.0, is_spike=False, triggered=False)

        # Downsample very large ROIs to keep CPU usage tiny and filter pixel noise.
        h, w = roi_rgb.shape[:2]
        step = max(1, max(h, w) // 160)
        frame = roi_rgb[::step, ::step, :].astype(np.float32)

        if self._baseline is None or self._baseline.shape != frame.shape:
            self._baseline = frame.copy()
            self._streak = 0
            return DetectionSample(score=0.0, mean_diff=0.0, p95_diff=0.0, is_spike=False, triggered=False)

        # Per-pixel max channel diff captures both brightness splashes and colored bobber/UI changes.
        diff = np.abs(frame - self._baseline).max(axis=2)
        mean_diff = float(diff.mean())
        p95_diff = float(np.percentile(diff, 95))
        score = (1.0 - self.p95_weight) * mean_diff + self.p95_weight * p95_diff

        if warmup_only:
            # Adapt quickly during settling so post-cast waves become the new baseline.
            adapt = max(self.alpha, 0.35)
            self._baseline += adapt * (frame - self._baseline)
            self._streak = 0
            return DetectionSample(score=score, mean_diff=mean_diff, p95_diff=p95_diff, is_spike=False, triggered=False)

        is_spike = score >= self.threshold
        if is_spike:
            self._streak += 1
            # Slow down baseline adaptation during a spike so sustained ripples stay above threshold.
            self._baseline += (self.alpha * 0.15) * (frame - self._baseline)
        else:
            self._streak = 0
            self._baseline += self.alpha * (frame - self._baseline)

        triggered = self._streak >= self.confirm_frames
        return DetectionSample(
            score=score,
            mean_diff=mean_diff,
            p95_diff=p95_diff,
            is_spike=is_spike,
            triggered=triggered,
        )


def crop_roi_normalized(rgb: np.ndarray, roi_norm: tuple[float, float, float, float]) -> np.ndarray:
    """Crop an RGB frame using normalized (x, y, w, h) coordinates in [0.0, 1.0]."""
    h, w = rgb.shape[:2]
    nx, ny, nw, nh = roi_norm
    x1 = max(0, min(w - 1, int(round(nx * w))))
    y1 = max(0, min(h - 1, int(round(ny * h))))
    x2 = max(x1 + 1, min(w, int(round((nx + nw) * w))))
    y2 = max(y1 + 1, min(h, int(round((ny + nh) * h))))
    return rgb[y1:y2, x1:x2]
