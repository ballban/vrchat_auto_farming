"""Dynamic visual detector for Pokopoko Farm Cooking and Errands panels.

Finds the cream UI board and its interactive buttons directly from whatever is
currently visible on screen (no fixed screen-coordinate calibration boxes needed).
Pure NumPy implementation with fast downsampled connected-component labeling.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

APPLIANCE_ROW1 = ("Pot", "Grill", "Frying Pan", "Stone Oven", "Steamer", "Juicer")
APPLIANCE_ROW2 = ("Oven", "Rice Cooker", "Skewers", "Fryer", "Teapot")


@dataclass(frozen=True)
class BoxNorm:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5


@dataclass(frozen=True)
class DetectedTarget:
    kind: str  # "take" | "cook" | "tab" | "cooking_bar" | "order"
    label: str
    box: BoxNorm
    click_x: float
    click_y: float
    area_px: int = 0


@dataclass
class CookingDetection:
    panel: BoxNorm | None = None
    active_tabs: list[DetectedTarget] = field(default_factory=list)
    take_buttons: list[DetectedTarget] = field(default_factory=list)
    cooking_bars: list[DetectedTarget] = field(default_factory=list)
    cook_buttons: list[DetectedTarget] = field(default_factory=list)
    cook_row_targets: dict[int, tuple[DetectedTarget, bool]] = field(default_factory=dict)
    tab_targets: dict[str, DetectedTarget] = field(default_factory=dict)


@dataclass
class ErrandsDetection:
    panel: BoxNorm | None = None
    slots: list[tuple[BoxNorm, bool]] = field(default_factory=list)
    order_buttons: list[DetectedTarget] = field(default_factory=list)

    @property
    def empty_count(self) -> int:
        return sum(1 for _box, occ in self.slots if not occ)


def _downsample(rgb: np.ndarray, max_width: int = 250) -> np.ndarray:
    step = max(1, rgb.shape[1] // max_width)
    return rgb[::step, ::step, :].astype(np.int16)


def find_panel_bbox(rgb: np.ndarray, min_coverage: float = 0.25) -> BoxNorm | None:
    """Locate the warm-cream Pokopoko Farm board in normalized [0, 1] coordinates."""
    if rgb.size == 0:
        return None
    s = _downsample(rgb, max_width=250)
    r, g, b = s[:, :, 0], s[:, :, 1], s[:, :, 2]
    cream = (
        (r >= 195)
        & (g >= 185)
        & (b >= 140)
        & (r - b >= 12)
        & (r - b <= 68)
        & (np.abs(r - g) <= 28)
    )
    # Also include green active-tab pixels so a selected tab on row 1 does not shift y1 down.
    green_ui = (g - r > 22) & (g - b > 35) & (g > 115)
    board_mask = cream | green_ui
    row_cov = board_mask.mean(axis=1)
    col_cov = cream.mean(axis=0)
    ys = np.where(row_cov > min_coverage)[0]
    xs = np.where(col_cov > min_coverage)[0]
    if len(ys) < 12 or len(xs) < 12:
        return None

    sh, sw = cream.shape
    x1, x2 = float(xs[0]) / sw, float(xs[-1] + 1) / sw
    y1, y2 = float(ys[0]) / sh, float(ys[-1] + 1) / sh
    if (x2 - x1) < 0.25 or (y2 - y1) < 0.30:
        return None
    return BoxNorm(x1, y1, x2, y2)


def _find_blobs(mask: np.ndarray, min_px: int = 15) -> list[tuple[BoxNorm, int]]:
    """4-connected component finder returning normalized bounding boxes and pixel areas."""
    h, w = mask.shape
    vis = np.zeros_like(mask, dtype=bool)
    results: list[tuple[BoxNorm, int]] = []
    for y in range(h):
        row = mask[y]
        for x in range(w):
            if row[x] and not vis[y, x]:
                stack = [(y, x)]
                vis[y, x] = True
                ymin = ymax = y
                xmin = xmax = x
                cnt = 0
                while stack:
                    cy, cx = stack.pop()
                    cnt += 1
                    if cy < ymin:
                        ymin = cy
                    if cy > ymax:
                        ymax = cy
                    if cx < xmin:
                        xmin = cx
                    if cx > xmax:
                        xmax = cx
                    if cy > 0 and mask[cy - 1, cx] and not vis[cy - 1, cx]:
                        vis[cy - 1, cx] = True
                        stack.append((cy - 1, cx))
                    if cy + 1 < h and mask[cy + 1, cx] and not vis[cy + 1, cx]:
                        vis[cy + 1, cx] = True
                        stack.append((cy + 1, cx))
                    if cx > 0 and mask[cy, cx - 1] and not vis[cy, cx - 1]:
                        vis[cy, cx - 1] = True
                        stack.append((cy, cx - 1))
                    if cx + 1 < w and mask[cy, cx + 1] and not vis[cy, cx + 1]:
                        vis[cy, cx + 1] = True
                        stack.append((cy, cx + 1))
                if cnt >= min_px:
                    box = BoxNorm(xmin / w, ymin / h, (xmax + 1) / w, (ymax + 1) / h)
                    results.append((box, cnt))
    return results


def _derive_appliance_tabs(panel: BoxNorm) -> dict[str, DetectedTarget]:
    """Compute the 11 appliance tab centers relative to the detected panel bounds."""
    targets: dict[str, DetectedTarget] = {}
    pw, ph = panel.w, panel.h
    # Tabs sit inside the top ~12% of the board (6 on row 1, 5 on row 2).
    left_x = panel.x1 + 0.03 * pw
    usable_w = 0.94 * pw
    slot_w = usable_w / 6.0

    r1_y1, r1_y2 = panel.y1 + 0.002 * ph, panel.y1 + 0.052 * ph
    for i, name in enumerate(APPLIANCE_ROW1):
        x1 = left_x + i * slot_w
        x2 = x1 + slot_w * 0.94
        box = BoxNorm(x1, r1_y1, x2, r1_y2)
        targets[name] = DetectedTarget("tab", name, box, box.cx, box.cy)

    # Row 2 center measured at rel_y ~0.088-0.092 (well below Row 1 bottom ~0.052).
    r2_y1, r2_y2 = panel.y1 + 0.066 * ph, panel.y1 + 0.118 * ph
    for i, name in enumerate(APPLIANCE_ROW2):
        x1 = left_x + i * slot_w
        x2 = x1 + slot_w * 0.94
        box = BoxNorm(x1, r2_y1, x2, r2_y2)
        targets[name] = DetectedTarget("tab", name, box, box.cx, box.cy)

    return targets


def _derive_cook_rows(rgb: np.ndarray, panel: BoxNorm) -> dict[int, tuple[DetectedTarget, bool]]:
    """Detect actual Cook buttons (bright-green craftable OR muted-olive disabled) for rows 1..3."""
    s = _downsample(rgb, max_width=250)
    r, g, b = s[:, :, 0], s[:, :, 1], s[:, :, 2]
    sh, sw = s.shape[:2]
    pw, ph = panel.w, panel.h

    # Match both bright-green (craftable) and muted-olive (disabled/shortage) Cook buttons.
    cook_like = (
        ((g - r > 22) & (g - b > 35) & (g > 115))
        | ((r > 175) & (g > 175) & (b > 115) & (b < 168) & (np.abs(r - g) < 24) & (g - b > 28))
    )

    # Restrict strictly to the Cook button column (left of Pour/Serve, right of dish names).
    x_min = max(0, int((panel.x1 + 0.62 * pw) * sw))
    x_max = min(sw, int((panel.x1 + 0.78 * pw) * sw))
    y_min = max(0, int((panel.y1 + 0.28 * ph) * sh))
    y_max = min(sh, int((panel.y1 + 0.80 * ph) * sh))
    mask = np.zeros_like(cook_like)
    mask[y_min:y_max, x_min:x_max] = cook_like[y_min:y_max, x_min:x_max]

    raw_blobs: list[tuple[BoxNorm, int]] = []
    for box, area in _find_blobs(mask, min_px=55):
        if box.h / ph < 0.042 or box.w / pw < 0.050 or box.w / pw > 0.16:
            continue
        raw_blobs.append((box, area))
    raw_blobs.sort(key=lambda item: item[0].cy)

    # Merge any vertically adjacent split pieces belonging to the same button row.
    merged: list[BoxNorm] = []
    for box, _area in raw_blobs:
        if merged and abs(box.cy - merged[-1].cy) < 0.06 * ph:
            prev = merged[-1]
            merged[-1] = BoxNorm(
                min(prev.x1, box.x1),
                min(prev.y1, box.y1),
                max(prev.x2, box.x2),
                max(prev.y2, box.y2),
            )
        else:
            merged.append(box)

    rows: dict[int, tuple[DetectedTarget, bool]] = {}
    for idx, box in enumerate(merged[:3], 1):
        bx1 = max(0, min(sw - 1, int(box.x1 * sw)))
        bx2 = max(bx1 + 1, min(sw, int(box.x2 * sw)))
        by1 = max(0, min(sh - 1, int(box.y1 * sh)))
        by2 = max(by1 + 1, min(sh, int(box.y2 * sh)))
        patch = s[by1:by2, bx1:bx2]
        craftable = False
        if patch.size > 0:
            g_minus_r = float((patch[:, :, 1] - patch[:, :, 0]).mean())
            g_minus_b = float((patch[:, :, 1] - patch[:, :, 2]).mean())
            craftable = (g_minus_r >= 22.0) and (g_minus_b >= 35.0)
        rows[idx] = (DetectedTarget("cook", f"Row {idx}", box, box.cx, box.cy), craftable)
    return rows


def detect_cooking_panel(rgb: np.ndarray) -> CookingDetection:
    """Detect the Cooking panel and all live green Take / Cook / Tab elements."""
    panel = find_panel_bbox(rgb)
    if panel is None:
        return CookingDetection()

    result = CookingDetection(
        panel=panel,
        tab_targets=_derive_appliance_tabs(panel),
        cook_row_targets=_derive_cook_rows(rgb, panel),
    )
    s = _downsample(rgb, max_width=250)
    r, g, b = s[:, :, 0], s[:, :, 1], s[:, :, 2]

    green = (g - r > 22) & (g - b > 35) & (g > 115)
    orange = (r > 195) & (r - b > 95) & (g > 120) & (g < 205)

    pw, ph = panel.w, panel.h
    px_pad = 0.02 * pw
    py_top = max(0.0, panel.y1 - 0.03 * ph)

    # 1. Classify green blobs strictly inside the panel bounds.
    for box, area in _find_blobs(green, min_px=55):
        if not (panel.x1 - px_pad <= box.cx <= panel.x2 + px_pad and py_top <= box.cy <= panel.y2):
            continue
        rel_y = (box.cy - panel.y1) / ph
        rel_h = box.h / ph
        rel_w = box.w / pw

        # Reject thin decorative borders or tiny highlights.
        if rel_h < 0.030 or rel_w < 0.050:
            continue

        if rel_y < 0.138:
            # Appliance tab row (either selected tab or green Ready badge).
            closest_name = min(
                result.tab_targets.keys(),
                key=lambda name: abs(result.tab_targets[name].click_x - box.cx)
                + abs(result.tab_targets[name].click_y - box.cy) * 2.0,
            )
            result.active_tabs.append(
                DetectedTarget("tab", closest_name, box, box.cx, box.cy, area)
            )
        elif 0.138 <= rel_y <= 0.275 and rel_h >= 0.048:
            # Ready campfire card: target the dark-green Take pill centroid directly.
            sh, sw = s.shape[:2]
            bx1 = max(0, int(box.x1 * sw))
            bx2 = min(sw, max(bx1 + 1, int(box.x2 * sw)))
            by1 = max(0, int(box.y1 * sh))
            by2 = min(sh, max(by1 + 1, int(box.y2 * sh)))
            patch = s[by1:by2, bx1:bx2]
            pill = (patch[:, :, 1] > 115) & (patch[:, :, 0] < 105) & (patch[:, :, 2] < 105)
            pys, pxs = np.where(pill)
            if len(pys) >= 4:
                take_x = (bx1 + float(pxs.mean())) / sw
                take_y = (by1 + float(pys.mean())) / sh
            else:
                take_x = box.cx
                take_y = box.y1 + box.h * 0.78
            result.take_buttons.append(
                DetectedTarget("take", "Take", box, take_x, take_y, area)
            )
        elif 0.28 <= rel_y <= 0.72 and rel_w <= 0.18:
            # Bright-green craftable Cook button (disabled/shortage buttons are muted gray/olive).
            result.cook_buttons.append(
                DetectedTarget("cook", "Cook", box, box.cx, box.cy, area)
            )

    # 2. Classify the 4 unlocked campfire slots (Free=flat cream sat=0.00, Cooking=dish icon/bar sat>55).
    sh_full, sw_full = rgb.shape[:2]
    for i in range(4):
        rx1 = 0.04 + i * 0.23
        rx2 = rx1 + 0.20
        bx1 = max(0.0, panel.x1 + rx1 * pw)
        bx2 = min(1.0, panel.x1 + rx2 * pw)
        by1 = max(0.0, panel.y1 + 0.135 * ph)
        by2 = min(1.0, panel.y1 + 0.215 * ph)
        px1 = max(0, min(sw_full - 1, int(bx1 * sw_full)))
        px2 = max(px1 + 1, min(sw_full, int(bx2 * sw_full)))
        py1 = max(0, min(sh_full - 1, int(by1 * sh_full)))
        py2 = max(py1 + 1, min(sh_full, int(by2 * sh_full)))
        patch = rgb[py1:py2, px1:px2].astype(np.int16)
        if patch.size == 0:
            continue
        green_frac = float(((patch[:, :, 1] - patch[:, :, 0] > 22) & (patch[:, :, 1] - patch[:, :, 2] > 35) & (patch[:, :, 1] > 115)).mean())
        if green_frac >= 0.08:
            continue  # Already counted as a Ready/Take card above.
        sat = patch.max(axis=2) - patch.min(axis=2)
        sat_frac = float((sat > 55).mean())
        if sat_frac >= 0.015:
            box = BoxNorm(bx1, by1, bx2, by2)
            result.cooking_bars.append(
                DetectedTarget("cooking_bar", f"Cooking {i + 1}", box, box.cx, box.cy)
            )

    result.take_buttons.sort(key=lambda t: t.click_x)
    result.cook_buttons.sort(key=lambda t: t.click_y)
    result.cooking_bars.sort(key=lambda t: t.click_x)
    result.active_tabs.sort(key=lambda t: t.area_px, reverse=True)
    return result


def detect_errands_panel(rgb: np.ndarray, slot_count: int = 5) -> ErrandsDetection:
    """Detect the Errands board, top-row order slots, and Order button positions."""
    panel = find_panel_bbox(rgb)
    if panel is None:
        return ErrandsDetection()

    pw, ph = panel.w, panel.h
    sh, sw = rgb.shape[:2]
    det = ErrandsDetection(panel=panel)

    # Top row order slots sit roughly at rel_y in [0.12, 0.22], rel_x in [0.18, 0.78].
    band_x1 = panel.x1 + 0.19 * pw
    band_x2 = panel.x1 + 0.79 * pw
    slot_w = (band_x2 - band_x1) / max(1, slot_count)
    sy1 = panel.y1 + 0.125 * ph
    sy2 = panel.y1 + 0.215 * ph

    for i in range(slot_count):
        bx1 = band_x1 + i * slot_w + slot_w * 0.10
        bx2 = band_x1 + (i + 1) * slot_w - slot_w * 0.10
        box = BoxNorm(bx1, sy1, bx2, sy2)
        px1 = max(0, min(sw - 1, int(bx1 * sw)))
        px2 = max(px1 + 1, min(sw, int(bx2 * sw)))
        py1 = max(0, min(sh - 1, int(sy1 * sh)))
        py2 = max(py1 + 1, min(sh, int(sy2 * sh)))
        patch = rgb[py1:py2, px1:px2].astype(np.int16)
        if patch.size == 0:
            det.slots.append((box, False))
            continue
        dark_frac = float((patch.mean(axis=2) < 170).mean())
        blue_frac = float(((patch[:, :, 2] - patch[:, :, 0] > 18) & (patch[:, :, 2] > 140)).mean())
        occupied = (dark_frac >= 0.0025) or (blue_frac >= 0.0025)
        det.slots.append((box, occupied))

    # 5 ingredient Order buttons on the right column of the panel.
    order_cx = panel.x1 + 0.82 * pw
    row_ys = (0.37, 0.445, 0.52, 0.595, 0.67)
    for i, ry in enumerate(row_ys, 1):
        cy = panel.y1 + ry * ph
        bw, bh = 0.11 * pw, 0.032 * ph
        box = BoxNorm(order_cx - bw, cy - bh, order_cx + bw, cy + bh)
        det.order_buttons.append(DetectedTarget("order", f"Order {i}", box, order_cx, cy))

    return det
