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
    enabled: bool = True


@dataclass
class CookingDetection:
    panel: BoxNorm | None = None
    active_tabs: list[DetectedTarget] = field(default_factory=list)
    take_buttons: list[DetectedTarget] = field(default_factory=list)
    cooking_bars: list[DetectedTarget] = field(default_factory=list)
    slots: list[tuple[BoxNorm, str]] = field(default_factory=list)  # "ready" | "cooking" | "empty" | "locked"
    cook_buttons: list[DetectedTarget] = field(default_factory=list)
    cook_row_targets: dict[int, tuple[DetectedTarget, bool]] = field(default_factory=dict)
    tab_targets: dict[str, DetectedTarget] = field(default_factory=dict)

    @property
    def locked_count(self) -> int:
        return sum(1 for _box, st in self.slots if st == "locked")

    @property
    def empty_count(self) -> int:
        return sum(1 for _box, st in self.slots if st == "empty")

    @property
    def unlocked_count(self) -> int:
        if not self.slots:
            return 0
        raw = sum(1 for _box, st in self.slots if st != "locked")
        return max(1, min(8, raw))

    @property
    def occupied_count(self) -> int:
        return sum(1 for _box, st in self.slots if st in ("ready", "cooking"))


@dataclass
class ErrandsDetection:
    panel: BoxNorm | None = None
    slots: list[tuple[BoxNorm, bool]] = field(default_factory=list)
    slot_states: list[str] = field(default_factory=list)  # "occupied" | "locked" | "empty"
    order_buttons: list[DetectedTarget] = field(default_factory=list)

    @property
    def occupied_count(self) -> int:
        if self.slot_states:
            return sum(1 for st in self.slot_states if st == "occupied")
        return sum(1 for _box, occ in self.slots if occ)

    @property
    def locked_count(self) -> int:
        return sum(1 for st in self.slot_states if st == "locked")

    @property
    def empty_count(self) -> int:
        if self.slot_states:
            return sum(1 for st in self.slot_states if st == "empty")
        return sum(1 for _box, occ in self.slots if not occ)

    @property
    def orderable_count(self) -> int:
        return sum(1 for btn in self.order_buttons if btn.enabled)


def _downsample(rgb: np.ndarray, max_width: int = 250) -> np.ndarray:
    step = max(1, rgb.shape[1] // max_width)
    return rgb[::step, ::step, :].astype(np.int16)


def find_panel_bbox(rgb: np.ndarray, min_coverage: float = 0.25) -> BoxNorm | None:
    """Locate the warm-cream Pokopoko Farm board in normalized [0, 1] coordinates.

    Uses the largest connected cream component so background furniture (such as the
    warm-tan counter bar at the bottom of the screen) cannot stretch the panel bbox.
    """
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
    green_ui = (g - r > 22) & (g - b > 35) & (g > 115)
    sh, sw = cream.shape
    min_area = max(300, int(sh * sw * 0.05))
    blobs = _find_blobs(cream, min_px=min_area)
    blobs = [
        item for item in blobs
        if item[0].w >= 0.25 and item[0].h >= 0.30
    ]
    if not blobs:
        return None
    blobs.sort(key=lambda item: item[1], reverse=True)
    box = blobs[0][0]

    # Expand y1 slightly upward only if green active-tab pixels sit immediately above
    # the cream body inside [x1, x2] (prevents a selected Row 1 tab from shifting y1 down).
    ix1 = max(0, int(box.x1 * sw))
    ix2 = min(sw, int(box.x2 * sw))
    iy1 = max(0, int(box.y1 * sh))
    max_up = max(1, int(box.h * 0.06 * sh))
    new_iy1 = iy1
    if ix2 > ix1:
        for y in range(iy1 - 1, max(-1, iy1 - max_up - 1), -1):
            if float(green_ui[y, ix1:ix2].mean()) >= 0.08:
                new_iy1 = y
            else:
                break
    y1 = float(new_iy1) / sh
    return BoxNorm(box.x1, y1, box.x2, box.y2)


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
    """Detect actual Cook buttons (bright-green craftable OR muted-olive disabled) for rows 1..3.

    Crops the Cook column directly from the full-resolution frame and downsamples relative
    to the crop width so buttons remain crisp even on large displays (avoids screen-wide
    ::10 aliasing). Detects bright-green craftable buttons separately from muted-olive
    disabled buttons so warm gold/tan recipe row borders (where R > G) never merge onto
    a green Cook button.
    """
    full_h, full_w = rgb.shape[:2]
    pw, ph = panel.w, panel.h

    # Restrict strictly to the Cook button column (left of Pour/Serve, right of dish names).
    cx1_norm = max(0.0, panel.x1 + 0.59 * pw)
    cx2_norm = min(1.0, panel.x1 + 0.80 * pw)
    cy1_norm = max(0.0, panel.y1 + 0.28 * ph)
    cy2_norm = min(1.0, panel.y1 + 0.80 * ph)

    px1 = max(0, min(full_w - 1, int(cx1_norm * full_w)))
    px2 = max(px1 + 1, min(full_w, int(cx2_norm * full_w)))
    py1 = max(0, min(full_h - 1, int(cy1_norm * full_h)))
    py2 = max(py1 + 1, min(full_h, int(cy2_norm * full_h)))

    crop = rgb[py1:py2, px1:px2]
    if crop.size == 0:
        return {}
    # Keep crop around ~64px wide (Cook buttons ~36-42px wide -> crisp gaps, fast labeling).
    step = max(1, crop.shape[1] // 64)
    s = crop[::step, ::step, :].astype(np.int16)
    r, g, b = s[:, :, 0], s[:, :, 1], s[:, :, 2]
    sh, sw = s.shape[:2]
    crop_w_norm = (px2 - px1) / full_w
    crop_h_norm = (py2 - py1) / full_h

    green_mask = (g - r > 22) & (g - b > 35) & (g > 115)
    # Require olive (G >= R - 2) so warm gold/brown horizontal borders (R >> G) do not match.
    olive_mask = (
        (r > 170)
        & (g > 170)
        & (b > 115)
        & (b < 168)
        & (g - r >= -2)
        & (g - r <= 22)
        & (g - b > 28)
    )

    panel_area_px = max(1.0, (sw / max(0.05, crop_w_norm / pw)) * (sh / max(0.05, crop_h_norm / ph)))
    cook_min_px = max(25, int(panel_area_px * 0.004))

    def _to_full_norm(bx: BoxNorm) -> BoxNorm:
        return BoxNorm(
            (px1 + bx.x1 * (px2 - px1)) / full_w,
            (py1 + bx.y1 * (py2 - py1)) / full_h,
            (px1 + bx.x2 * (px2 - px1)) / full_w,
            (py1 + bx.y2 * (py2 - py1)) / full_h,
        )

    def _collect_buttons(src: np.ndarray) -> list[BoxNorm]:
        raw: list[BoxNorm] = []
        for local_box, _area in _find_blobs(src, min_px=cook_min_px):
            box = _to_full_norm(local_box)
            if box.h / ph < 0.042 or box.w / pw < 0.050 or box.w / pw > 0.17:
                continue
            raw.append(box)
        raw.sort(key=lambda bx: bx.cy)
        merged: list[BoxNorm] = []
        for box in raw:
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
        return merged

    found: list[tuple[BoxNorm, bool]] = [(bx, True) for bx in _collect_buttons(green_mask)]
    for obx in _collect_buttons(olive_mask):
        if any(abs(obx.cy - gbx.cy) < 0.06 * ph for gbx, _ in found):
            continue
        found.append((obx, False))
    found.sort(key=lambda item: item[0].cy)

    rows: dict[int, tuple[DetectedTarget, bool]] = {}
    for idx, (box, craftable) in enumerate(found[:3], 1):
        rows[idx] = (DetectedTarget("cook", f"Row {idx}", box, box.cx, box.cy), craftable)
    return rows


def _find_cooking_divider_rel_y(rgb: np.ndarray, panel: BoxNorm) -> float | None:
    """Locate the dark horizontal divider separating the 2x4 campfire grid from recipes."""
    h, w = rgb.shape[:2]
    pw, ph = panel.w, panel.h
    x1 = max(0, int((panel.x1 + 0.05 * pw) * w))
    x2 = min(w, int((panel.x1 + 0.95 * pw) * w))
    y_lo = max(0, int((panel.y1 + 0.255 * ph) * h))
    y_hi = min(h, int((panel.y1 + 0.340 * ph) * h))
    if y_hi <= y_lo or x2 <= x1:
        return None
    strip = rgb[y_lo:y_hi, x1:x2].astype(np.int16)
    dark_frac = (strip.mean(axis=2) < 165).mean(axis=1)
    idxs = np.where(dark_frac > 0.55)[0]
    if len(idxs) == 0:
        return None
    return ((y_lo + int(idxs[0])) / h - panel.y1) / ph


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
    sh, sw = s.shape[:2]

    green = (g - r > 22) & (g - b > 35) & (g > 115)

    pw, ph = panel.w, panel.h
    px_pad = 0.02 * pw
    py_top = max(0.0, panel.y1 - 0.03 * ph)
    panel_area_px = max(1.0, (pw * sw) * (ph * sh))
    tab_min_px = max(12, int(panel_area_px * 0.004))
    cook_btn_min_px = max(15, int(panel_area_px * 0.005))

    # 1. Classify green blobs strictly inside the panel bounds (tabs & craftable Cook buttons).
    for box, area in _find_blobs(green, min_px=tab_min_px):
        if not (panel.x1 - px_pad <= box.cx <= panel.x2 + px_pad and py_top <= box.cy <= panel.y2):
            continue
        rel_y = (box.cy - panel.y1) / ph
        rel_h = box.h / ph
        rel_w = box.w / pw

        # Reject thin decorative borders or tiny highlights.
        if rel_h < 0.030 or rel_w < 0.050:
            continue

        if rel_y < 0.118:
            # Appliance tab row (either selected tab or green Ready badge).
            closest_name = min(
                result.tab_targets.keys(),
                key=lambda name: abs(result.tab_targets[name].click_x - box.cx)
                + abs(result.tab_targets[name].click_y - box.cy) * 2.0,
            )
            result.active_tabs.append(
                DetectedTarget("tab", closest_name, box, box.cx, box.cy, area)
            )
        elif 0.305 < rel_y <= 0.72 and rel_w <= 0.18 and area >= cook_btn_min_px:
            # Bright-green craftable Cook button (disabled/shortage buttons are muted gray/olive).
            result.cook_buttons.append(
                DetectedTarget("cook", "Cook", box, box.cx, box.cy, area)
            )

    # 2. Classify all 8 campfire slots (2 rows x 4 cols) dynamically as ready / cooking / locked / empty.
    #    Anchor Row 2 above the dark horizontal divider so perspective tilt never hits the gold recipe border.
    #    Detect Take buttons per slot at full resolution so adjacent green cards never merge.
    sh_full, sw_full = rgb.shape[:2]
    div_rel_y = _find_cooking_divider_rel_y(rgb, panel)
    div_y = div_rel_y if div_rel_y is not None else 0.295
    r2_y2 = max(0.240, div_y - 0.012)
    r2_y1 = max(0.180, r2_y2 - 0.072)
    r1_y2 = r2_y1 - 0.010
    r1_y1 = max(0.115, r1_y2 - 0.072)
    row_ranges = ((r1_y1, r1_y2), (r2_y1, r2_y2))
    slot_idx = 0
    for ry1, ry2 in row_ranges:
        for col in range(4):
            slot_idx += 1
            rx1 = 0.024 + col * 0.238
            rx2 = rx1 + 0.222
            bx1 = max(0.0, panel.x1 + rx1 * pw)
            bx2 = min(1.0, panel.x1 + rx2 * pw)
            by1 = max(0.0, panel.y1 + ry1 * ph)
            by2 = min(1.0, panel.y1 + ry2 * ph)
            box = BoxNorm(bx1, by1, bx2, by2)
            px1 = max(0, min(sw_full - 1, int(bx1 * sw_full)))
            px2 = max(px1 + 1, min(sw_full, int(bx2 * sw_full)))
            py1 = max(0, min(sh_full - 1, int(by1 * sh_full)))
            py2 = max(py1 + 1, min(sh_full, int(by2 * sh_full)))
            patch = rgb[py1:py2, px1:px2].astype(np.int16)
            if patch.size == 0:
                result.slots.append((box, "empty"))
                continue
            green_frac = float(
                (
                    (patch[:, :, 1] - patch[:, :, 0] > 22)
                    & (patch[:, :, 1] - patch[:, :, 2] > 35)
                    & (patch[:, :, 1] > 115)
                ).mean()
            )
            dark_frac = float((patch.mean(axis=2) < 150).mean())
            orange_frac = float(
                (
                    (patch[:, :, 0] > 195)
                    & (patch[:, :, 0] - patch[:, :, 2] > 85)
                    & (patch[:, :, 1] > 110)
                    & (patch[:, :, 1] < 215)
                ).mean()
            )
            sat_frac = float(((patch.max(axis=2) - patch.min(axis=2)) > 55).mean())

            if green_frac >= 0.08:
                state = "ready"
                pill = (patch[:, :, 1] > 115) & (patch[:, :, 0] < 105) & (patch[:, :, 2] < 105)
                pys, pxs = np.where(pill)
                if len(pys) >= 8:
                    take_x = (px1 + float(pxs.mean())) / sw_full
                    take_y = (py1 + float(pys.mean())) / sh_full
                else:
                    take_x = box.cx
                    take_y = box.y1 + box.h * 0.78
                result.take_buttons.append(
                    DetectedTarget("take", f"Take {slot_idx}", box, take_x, take_y, int(patch.shape[0] * patch.shape[1]))
                )
            elif dark_frac >= 0.35:
                state = "locked"
            elif sat_frac >= 0.008 or orange_frac >= 0.008:
                state = "cooking"
                result.cooking_bars.append(
                    DetectedTarget("cooking_bar", f"Cooking {slot_idx}", box, box.cx, box.cy)
                )
            else:
                state = "empty"
            result.slots.append((box, state))

    result.cook_buttons.sort(key=lambda t: t.click_y)
    result.active_tabs.sort(key=lambda t: t.area_px, reverse=True)
    return result


def find_errands_panel_bbox(rgb: np.ndarray) -> BoxNorm | None:
    """Locate the Errands cream board as the largest connected cream region.

    Isolating the largest component prevents adjacent boards (Shipping / Gacha)
    or bright snowy background from expanding the bounding box across the screen.
    """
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
    sh, sw = cream.shape
    min_area = max(300, int(sh * sw * 0.08))
    blobs = _find_blobs(cream, min_px=min_area)
    if not blobs:
        return None
    blobs.sort(key=lambda item: item[1], reverse=True)
    box = blobs[0][0]
    if box.w < 0.25 or box.h < 0.30:
        return None
    return box


def _fit_errands_top_edges(
    rgb_i: np.ndarray,
    panel: BoxNorm,
    y_top: int,
    y_bot: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit linear left/right inner edges of the Errands board above the item list."""
    h, w = rgb_i.shape[:2]
    pw = panel.w
    cx_px = int((panel.x1 + 0.52 * pw) * w)
    is_wood = (
        (rgb_i[:, :, 0] < 175)
        & (rgb_i[:, :, 1] < 155)
        & (rgb_i[:, :, 2] < 130)
        & (rgb_i[:, :, 0] - rgb_i[:, :, 2] > 10)
    )
    step_y = max(2, (y_bot - y_top) // 35)
    min_run = max(3, int(w * 0.004))
    left_limit = max(0, int((panel.x1 - 0.05) * w))
    right_limit = min(w, int((panel.x2 + 0.05) * w))

    ys_fit: list[int] = []
    lx_fit: list[int] = []
    rx_fit: list[int] = []
    for y in range(y_top + max(2, int(h * 0.01)), max(y_top + 3, y_bot - 2), step_y):
        row = is_wood[y]
        run = 0
        lx: int | None = None
        for x in range(cx_px, left_limit, -1):
            if row[x]:
                run += 1
                if run >= min_run:
                    lx = x + run - 1
                    break
            else:
                run = 0
        run = 0
        rx: int | None = None
        for x in range(cx_px, right_limit):
            if row[x]:
                run += 1
                if run >= min_run:
                    rx = x - run + 1
                    break
            else:
                run = 0
        if lx is not None and rx is not None and (rx - lx) > w * 0.18:
            ys_fit.append(y)
            lx_fit.append(lx)
            rx_fit.append(rx)

    if len(ys_fit) >= 5:
        ys_arr = np.array(ys_fit, dtype=float)
        return (
            np.polyfit(ys_arr, np.array(lx_fit, dtype=float), 1),
            np.polyfit(ys_arr, np.array(rx_fit, dtype=float), 1),
        )
    return (
        np.array([0.0, panel.x1 * w], dtype=float),
        np.array([0.0, panel.x2 * w], dtype=float),
    )


def _detect_errands_order_buttons(
    rgb: np.ndarray,
    panel: BoxNorm,
) -> list[DetectedTarget]:
    """Detect the 5 right-column Order / Full buttons and classify enabled state."""
    s = _downsample(rgb, max_width=250)
    r, g, b = s[:, :, 0], s[:, :, 1], s[:, :, 2]
    sh, sw = s.shape[:2]
    pw, ph = panel.w, panel.h

    # Match muted-olive ("Full / Wait for deliveries"), bright-green, or warm amber ("Order").
    olive = (
        (r > 165)
        & (r < 235)
        & (g > 170)
        & (g < 238)
        & (b > 105)
        & (b < 175)
        & (g - b > 40)
        & (g - r > -15)
        & (g - r < 25)
    )
    green = (g - r > 22) & (g - b > 35) & (g > 115)
    amber = (r > 200) & (g > 150) & (b < 130) & (r - b > 80)

    bx1 = max(0, int((panel.x1 + 0.60 * pw) * sw))
    bx2 = min(sw, int((panel.x1 + 0.98 * pw) * sw))
    by1 = max(0, int((panel.y1 + 0.22 * ph) * sh))
    by2 = min(sh, int((panel.y1 + 0.74 * ph) * sh))

    mask = np.zeros_like(olive)
    mask[by1:by2, bx1:bx2] = (olive | green | amber)[by1:by2, bx1:bx2]

    raw: list[tuple[BoxNorm, int]] = []
    for box, area in _find_blobs(mask, min_px=25):
        rel_w = box.w / pw
        rel_h = box.h / ph
        if rel_w < 0.08 or rel_w > 0.30 or rel_h < 0.032 or rel_h > 0.13:
            continue
        raw.append((box, area))
    raw.sort(key=lambda item: item[0].cy)

    merged: list[tuple[BoxNorm, int]] = []
    for box, area in raw:
        if merged and abs(box.cy - merged[-1][0].cy) < 0.04 * ph:
            prev, prev_area = merged[-1]
            merged[-1] = (
                BoxNorm(
                    min(prev.x1, box.x1),
                    min(prev.y1, box.y1),
                    max(prev.x2, box.x2),
                    max(prev.y2, box.y2),
                ),
                prev_area + area,
            )
        else:
            merged.append((box, area))

    buttons: list[DetectedTarget] = []
    for idx, (box, area) in enumerate(merged[:5], 1):
        px1 = max(0, min(sw - 1, int(box.x1 * sw)))
        px2 = max(px1 + 1, min(sw, int(box.x2 * sw)))
        py1 = max(0, min(sh - 1, int(box.y1 * sh)))
        py2 = max(py1 + 1, min(sh, int(box.y2 * sh)))
        patch = s[py1:py2, px1:px2]
        enabled = True
        if patch.size > 0:
            mr = float(patch[:, :, 0].mean())
            mg = float(patch[:, :, 1].mean())
            mb = float(patch[:, :, 2].mean())
            is_full_olive = (mg - mr < 14.0) and (mg - mb > 35.0) and (mr > 170.0) and (mb > 110.0)
            is_gray = (abs(mr - mg) < 12.0) and (abs(mg - mb) < 12.0)
            enabled = not (is_full_olive or is_gray)
        label = f"Order {idx}" if enabled else f"Full {idx}"
        buttons.append(DetectedTarget("order", label, box, box.cx, box.cy, area, enabled=enabled))
    return buttons


def detect_errands_panel(rgb: np.ndarray, slot_count: int = 15) -> ErrandsDetection:
    """Detect the Errands board, 5x3 order slot grid, and 5 Order/Full buttons."""
    panel = find_errands_panel_bbox(rgb)
    if panel is None:
        return ErrandsDetection()

    pw, ph = panel.w, panel.h
    h, w = rgb.shape[:2]
    det = ErrandsDetection(panel=panel)
    det.order_buttons = _detect_errands_order_buttons(rgb, panel)
    if len(det.order_buttons) < 3:
        # Avoid false positives when looking away from the Errands board.
        return ErrandsDetection()

    # Locate the top Orders 5x3 grid above row 1's button.
    grid_y_bottom = det.order_buttons[0].box.y1 if det.order_buttons else panel.y1 + 0.24 * ph
    y_top = max(0, int(panel.y1 * h))
    y_bot = min(h, max(y_top + 10, int(grid_y_bottom * h)))
    rgb_i = rgb.astype(np.int16)
    l_coef, r_coef = _fit_errands_top_edges(rgb_i, panel, y_top, y_bot)

    # Compute row bands inside [y_top, y_bot] using tan card + blue progress bar pixels.
    row_frac: list[float] = []
    for y in range(y_top, y_bot):
        lx = np.polyval(l_coef, y)
        rx = np.polyval(r_coef, y)
        il = max(0, int(lx + 0.08 * (rx - lx)))
        ir = min(w, int(lx + 0.92 * (rx - lx)))
        seg = rgb_i[y, il:ir]
        if seg.size == 0:
            row_frac.append(0.0)
            continue
        card_px = (
            ((seg[:, 0] >= 210) & (seg[:, 1] >= 195) & (seg[:, 0] - seg[:, 2] >= 36))
            | ((seg[:, 2] - seg[:, 0] > 18) & (seg[:, 2] > 140))
        )
        row_frac.append(float(card_px.mean()))

    min_band_h = max(6, int(h * 0.012))
    bands: list[tuple[int, int]] = []
    in_band = False
    start = 0
    for i, f in enumerate(row_frac):
        if f > 0.35 and not in_band:
            in_band = True
            start = i
        elif f <= 0.35 and in_band:
            in_band = False
            if i - start >= min_band_h:
                bands.append((y_top + start, y_top + i))
    if in_band and len(row_frac) - start >= min_band_h:
        bands.append((y_top + start, y_bot))

    # Fall back to standard 3-row relative grid if cards are blank/all-empty.
    grid_h = max(1, y_bot - y_top)
    if len(bands) != 3:
        bands = [
            (y_top + int(0.12 * grid_h), y_top + int(0.34 * grid_h)),
            (y_top + int(0.37 * grid_h), y_top + int(0.61 * grid_h)),
            (y_top + int(0.66 * grid_h), y_top + int(0.95 * grid_h)),
        ]

    # Compute deskewed column bands along the board width.
    bins = 200
    u_prof = np.zeros(bins)
    u_cnt = np.zeros(bins)
    for ya, yb in bands:
        step = max(1, (yb - ya) // 12)
        for y in range(ya, yb, step):
            lx = np.polyval(l_coef, y)
            rx = np.polyval(r_coef, y)
            bw = rx - lx
            if bw < 30:
                continue
            xs = np.clip((lx + (np.arange(bins) + 0.5) / bins * bw).astype(int), 0, w - 1)
            seg = rgb_i[y, xs]
            card_px = (
                ((seg[:, 0] >= 210) & (seg[:, 1] >= 195) & (seg[:, 0] - seg[:, 2] >= 36))
                | ((seg[:, 2] - seg[:, 0] > 18) & (seg[:, 2] > 140))
            )
            u_prof += card_px
            u_cnt += 1.0
    u_frac = np.divide(u_prof, np.maximum(1.0, u_cnt))

    cols: list[tuple[float, float]] = []
    in_col = False
    for bi, f in enumerate(u_frac):
        if f > 0.35 and not in_col:
            in_col = True
            start = bi
        elif f <= 0.35 and in_col:
            in_col = False
            if bi - start >= 8:
                cols.append((start / bins, bi / bins))
    if in_col and bins - start >= 8:
        cols.append((start / bins, 1.0))

    if len(cols) != 5:
        cols = [
            (0.120, 0.245),
            (0.275, 0.400),
            (0.430, 0.555),
            (0.590, 0.715),
            (0.750, 0.875),
        ]

    # Classify each slot as "occupied", "locked", or "empty".
    for ya, yb in bands:
        yc = 0.5 * (ya + yb)
        lx = np.polyval(l_coef, yc)
        rx = np.polyval(r_coef, yc)
        bw = rx - lx
        yb_pad = min(y_bot, yb + max(2, int((yb - ya) * 0.14)))
        for ua, ub in cols:
            if len(det.slots) >= slot_count:
                break
            x1 = max(0, min(w - 1, int(lx + ua * bw)))
            x2 = max(x1 + 1, min(w, int(lx + ub * bw)))
            box = BoxNorm(x1 / w, ya / h, x2 / w, yb_pad / h)
            patch = rgb_i[ya:yb_pad, x1:x2]
            if patch.size == 0:
                det.slots.append((box, False))
                det.slot_states.append("empty")
                continue
            bot_patch = patch[int(patch.shape[0] * 0.65) :, :]
            blue_bar = float(
                ((bot_patch[:, :, 2] - bot_patch[:, :, 0] > 18) & (bot_patch[:, :, 2] > 140)).mean()
            )
            dark_frac = float((patch.mean(axis=2) < 170).mean())
            ylock = float(
                (
                    (patch[:, :, 0] > 215)
                    & (patch[:, :, 1] > 190)
                    & (patch[:, :, 2] < 155)
                    & (patch[:, :, 0] - patch[:, :, 2] > 70)
                ).mean()
            )
            if blue_bar >= 0.012 or dark_frac >= 0.008:
                state = "occupied"
            elif ylock >= 0.012:
                state = "locked"
            else:
                state = "empty"
            det.slots.append((box, state != "empty"))
            det.slot_states.append(state)

    return det
