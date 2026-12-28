"""Configuration schema and persistence for Pokopoko Farm auto-cooking & errands.

Stores resolution-independent normalized coordinates (0.0 to 1.0) so panel
positions remain valid if the VRChat window is resized.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from macro_engine import MacroStep

CONFIG_PATH = Path(__file__).with_name("cooking_config.json")

APPLIANCE_NAMES = (
    "Pot",
    "Grill",
    "Frying Pan",
    "Stone Oven",
    "Steamer",
    "Juicer",
    "Oven",
    "Rice Cooker",
    "Skewers",
    "Fryer",
    "Teapot",
)


@dataclass
class RectNorm:
    x: float
    y: float
    w: float
    h: float

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.w, self.h)


@dataclass
class PointNorm:
    x: float
    y: float

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass
class CampfireSlotConfig:
    index: int
    rect: RectNorm
    take_point: PointNorm


@dataclass
class ApplianceTabConfig:
    name: str
    rect: RectNorm
    click_point: PointNorm
    enabled: bool = False


@dataclass
class CookRule:
    tab: str = "Juicer"
    dish_name: str = "Watermelon Juice"
    row_index: int = 0  # 0..2 (top favorite rows on page 1)
    enabled: bool = True
    clicks_per_fill: int = 1


@dataclass
class ErrandsRowRule:
    row_index: int  # 0..4 (top favorite rows on page 1)
    item_name: str
    max_orders_per_cycle: int = 1
    enabled: bool = True


@dataclass
class DishOcrRule:
    tab: str = "Oven"
    dish_name: str = ""
    target_count: int = 1
    enabled: bool = False


@dataclass
class CookingSlotPreset:
    slot: int  # 1..8
    enabled: bool = False
    tab: str = "Oven"
    row: int = 1  # 1..3


@dataclass
class CookingConfig:
    osc_host: str = "127.0.0.1"
    osc_port: int = 9000
    click_mode: str = "osc_aim"  # "osc_aim" (pure background OSC) | "osc_use"
    osc_dx_per_unit: float = -0.75
    osc_dy_per_unit: float = 0.75
    osc_calibrated: bool = False
    crosshair_x: float = 0.50
    crosshair_y: float = 0.50
    poll_interval_sec: float = 60.0
    click_gap_sec: float = 0.70
    tab_switch_wait_sec: float = 1.10
    post_take_wait_sec: float = 0.90
    post_cook_wait_sec: float = 1.10
    enable_tab_scan: bool = True

    campfire_slots: list[CampfireSlotConfig] = field(default_factory=list)
    cook_points: list[PointNorm] = field(default_factory=list)
    appliance_tabs: list[ApplianceTabConfig] = field(default_factory=list)
    cook_rules: list[CookRule] = field(default_factory=list)
    dish_ocr_rules: list[DishOcrRule] = field(default_factory=list)
    slot_presets: list[CookingSlotPreset] = field(default_factory=list)
    tab_rows: dict[str, list[int]] = field(default_factory=dict)
    tab_row_counts: dict[str, dict[str, int]] = field(default_factory=dict)

    enable_errands: bool = True
    errands_interval_min: float = 12.0
    errands_check_interval_sec: float = 60.0
    errands_max_slots: int = 12
    errands_slot_rects: list[RectNorm] = field(default_factory=list)
    errands_order_points: list[PointNorm] = field(default_factory=list)
    errands_rules: list[ErrandsRowRule] = field(default_factory=list)

    walk_to_errands_steps: list[MacroStep] = field(default_factory=list)
    walk_to_cooking_steps: list[MacroStep] = field(default_factory=list)

    enable_respawn: bool = True
    respawn_btn_x: float = 0.4682
    respawn_btn_y: float = 0.7869
    respawn_btn_calibrated: bool = True
    respawn_menu_wait_sec: float = 0.65
    respawn_post_wait_sec: float = 1.50
    reset_pitch_before_errands: bool = False
    retry_on_panel_fail: bool = True
    max_move_retries: int = 3
    reset_pitch_macro_name: str = "視点リセット（上端→水平）"
    walk_to_errands_macro_name: str = "原点 → Errands（調達板）"
    walk_to_cooking_macro_name: str = "原点 → 料理板"


def migrate_slot_presets(
    appliance_tabs: list[ApplianceTabConfig],
    tab_rows: dict[str, list[int]],
    tab_row_counts: dict[str, dict[str, int]],
) -> list[CookingSlotPreset]:
    """Build 8 slot presets from legacy tab_rows/tab_row_counts configuration."""
    presets: list[CookingSlotPreset] = []
    enabled_tabs = [t.name for t in appliance_tabs if t.enabled]
    for tab_name in enabled_tabs:
        counts = tab_row_counts.get(tab_name, {})
        for row_num in tab_rows.get(tab_name, []):
            if row_num not in (1, 2, 3):
                continue
            qty = max(1, min(8, int(counts.get(str(row_num), 1))))
            for _ in range(qty):
                if len(presets) >= 8:
                    break
                presets.append(
                    CookingSlotPreset(
                        slot=len(presets) + 1,
                        enabled=True,
                        tab=tab_name,
                        row=row_num,
                    )
                )
            if len(presets) >= 8:
                break
        if len(presets) >= 8:
            break
    while len(presets) < 8:
        presets.append(
            CookingSlotPreset(
                slot=len(presets) + 1,
                enabled=False,
                tab="Oven",
                row=1,
            )
        )
    return presets


def default_cooking_config() -> CookingConfig:
    """Build defaults aligned with the user's Pokopoko Farm Cooking & Errands layout."""
    # Row 1 unlocked campfires (Campfire 1..4)
    slot_centers = (0.242, 0.398, 0.550, 0.702)
    campfires = [
        CampfireSlotConfig(
            index=i + 1,
            rect=RectNorm(round(cx - 0.068, 4), 0.160, 0.136, 0.080),
            take_point=PointNorm(round(cx, 4), 0.225),
        )
        for i, cx in enumerate(slot_centers)
    ]

    # Top 3 dish Cook buttons (favorites appear at the top)
    cook_points = [
        PointNorm(0.605, 0.382),
        PointNorm(0.605, 0.492),
        PointNorm(0.605, 0.602),
    ]

    # Appliance tabs: 6 on row 1, 5 on row 2
    row1_names = APPLIANCE_NAMES[:6]
    row1_xs = (0.205, 0.305, 0.415, 0.525, 0.625, 0.735)
    row2_names = APPLIANCE_NAMES[6:]
    row2_xs = (0.205, 0.305, 0.415, 0.525, 0.625)

    tabs: list[ApplianceTabConfig] = []
    for name, cx in zip(row1_names, row1_xs):
        tabs.append(
            ApplianceTabConfig(
                name=name,
                rect=RectNorm(round(cx - 0.048, 4), 0.045, 0.096, 0.048),
                click_point=PointNorm(round(cx, 4), 0.070),
                enabled=(name == "Juicer"),
            )
        )
    for name, cx in zip(row2_names, row2_xs):
        tabs.append(
            ApplianceTabConfig(
                name=name,
                rect=RectNorm(round(cx - 0.048, 4), 0.100, 0.096, 0.048),
                click_point=PointNorm(round(cx, 4), 0.124),
                enabled=(name == "Oven"),
            )
        )

    cook_rules = [
        CookRule(tab="Juicer", dish_name="Watermelon Juice", row_index=0, enabled=True, clicks_per_fill=1),
        CookRule(tab="Oven", dish_name="Roast Chicken", row_index=0, enabled=False, clicks_per_fill=1),
    ]

    # Errands top row (5 unlocked order slots) and 5 ingredient Order buttons
    errands_xs = (0.315, 0.420, 0.525, 0.625, 0.725)
    errands_slot_rects = [
        RectNorm(round(cx - 0.040, 4), 0.140, 0.080, 0.072)
        for cx in errands_xs
    ]
    errands_order_ys = (0.355, 0.425, 0.495, 0.562, 0.630)
    errands_order_points = [PointNorm(0.798, y) for y in errands_order_ys]

    errands_rules = [
        ErrandsRowRule(row_index=0, item_name="Meat", max_orders_per_cycle=2, enabled=True),
        ErrandsRowRule(row_index=1, item_name="Sugar", max_orders_per_cycle=2, enabled=True),
        ErrandsRowRule(row_index=2, item_name="Soy Sauce", max_orders_per_cycle=1, enabled=True),
        ErrandsRowRule(row_index=3, item_name="Salt", max_orders_per_cycle=1, enabled=False),
        ErrandsRowRule(row_index=4, item_name="Milk", max_orders_per_cycle=1, enabled=False),
    ]

    tab_rows = {name: [1] for name in APPLIANCE_NAMES}
    tab_row_counts = {name: {"1": 1, "2": 1, "3": 1} for name in APPLIANCE_NAMES}

    return CookingConfig(
        campfire_slots=campfires,
        cook_points=cook_points,
        appliance_tabs=tabs,
        cook_rules=cook_rules,
        slot_presets=migrate_slot_presets(tabs, tab_rows, tab_row_counts),
        tab_rows=tab_rows,
        tab_row_counts=tab_row_counts,
        errands_slot_rects=errands_slot_rects,
        errands_order_points=errands_order_points,
        errands_rules=errands_rules,
        walk_to_errands_steps=[],
        walk_to_cooking_steps=[],
    )


def _step_from_dict(data: dict) -> MacroStep:
    return MacroStep(
        kind=str(data.get("kind", "wait")),
        target=str(data.get("target", "")),
        value=float(data.get("value", 1.0)),
        duration=float(data.get("duration", 0.2)),
        repeat=int(data.get("repeat", 1)),
        note=str(data.get("note", "")),
    ).normalized()


def load_cooking_config(path: Path = CONFIG_PATH) -> CookingConfig:
    if not path.exists():
        return default_cooking_config()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        base = default_cooking_config()

        cfg = CookingConfig(
            osc_host=str(data.get("osc_host", base.osc_host)),
            osc_port=int(data.get("osc_port", base.osc_port)),
            click_mode=str(data.get("click_mode", base.click_mode)),
            osc_dx_per_unit=float(data.get("osc_dx_per_unit", base.osc_dx_per_unit)),
            osc_dy_per_unit=float(data.get("osc_dy_per_unit", base.osc_dy_per_unit)),
            osc_calibrated=bool(data.get("osc_calibrated", base.osc_calibrated)),
            crosshair_x=float(data.get("crosshair_x", base.crosshair_x)),
            crosshair_y=float(data.get("crosshair_y", base.crosshair_y)),
            poll_interval_sec=float(data.get("poll_interval_sec", base.poll_interval_sec)),
            click_gap_sec=float(data.get("click_gap_sec", base.click_gap_sec)),
            tab_switch_wait_sec=float(data.get("tab_switch_wait_sec", base.tab_switch_wait_sec)),
            post_take_wait_sec=float(data.get("post_take_wait_sec", base.post_take_wait_sec)),
            post_cook_wait_sec=float(data.get("post_cook_wait_sec", base.post_cook_wait_sec)),
            enable_tab_scan=bool(data.get("enable_tab_scan", base.enable_tab_scan)),
            enable_errands=bool(data.get("enable_errands", base.enable_errands)),
            errands_interval_min=float(data.get("errands_interval_min", base.errands_interval_min)),
            errands_check_interval_sec=float(data.get("errands_check_interval_sec", base.errands_check_interval_sec)),
            errands_max_slots=int(data.get("errands_max_slots", base.errands_max_slots)),
        )

        if "campfire_slots" in data:
            cfg.campfire_slots = [
                CampfireSlotConfig(
                    index=int(s["index"]),
                    rect=RectNorm(**s["rect"]),
                    take_point=PointNorm(**s["take_point"]),
                )
                for s in data["campfire_slots"]
            ]
        else:
            cfg.campfire_slots = base.campfire_slots

        if "cook_points" in data:
            cfg.cook_points = [PointNorm(**p) for p in data["cook_points"]]
        else:
            cfg.cook_points = base.cook_points

        if "appliance_tabs" in data:
            cfg.appliance_tabs = [
                ApplianceTabConfig(
                    name=str(t["name"]),
                    rect=RectNorm(**t["rect"]),
                    click_point=PointNorm(**t["click_point"]),
                    enabled=bool(t.get("enabled", False)),
                )
                for t in data["appliance_tabs"]
            ]
        else:
            cfg.appliance_tabs = base.appliance_tabs

        if "cook_rules" in data:
            cfg.cook_rules = [CookRule(**r) for r in data["cook_rules"]]
        else:
            cfg.cook_rules = base.cook_rules

        raw_dish_ocr = data.get("dish_ocr_rules")
        if isinstance(raw_dish_ocr, list):
            cfg.dish_ocr_rules = [
                DishOcrRule(
                    tab=str(r.get("tab", "Oven")),
                    dish_name=str(r.get("dish_name", "")).strip(),
                    target_count=max(1, min(8, int(r.get("target_count", 1)))),
                    enabled=bool(r.get("enabled", False)),
                )
                for r in raw_dish_ocr
                if isinstance(r, dict)
            ]
        else:
            cfg.dish_ocr_rules = []

        if "tab_rows" in data and isinstance(data["tab_rows"], dict):
            cfg.tab_rows = {
                str(k): [int(x) for x in v if int(x) in (1, 2, 3)]
                for k, v in data["tab_rows"].items()
                if isinstance(v, list)
            }
        else:
            cfg.tab_rows = base.tab_rows

        cfg.tab_row_counts = {name: {"1": 1, "2": 1, "3": 1} for name in APPLIANCE_NAMES}
        raw_counts = data.get("tab_row_counts")
        if isinstance(raw_counts, dict):
            for k, v in raw_counts.items():
                if not isinstance(v, dict):
                    continue
                norm_map = cfg.tab_row_counts.setdefault(str(k), {"1": 1, "2": 1, "3": 1})
                for rk, rv in v.items():
                    if str(rk) in ("1", "2", "3"):
                        norm_map[str(rk)] = max(1, min(15, int(rv)))

        raw_presets = data.get("slot_presets")
        if isinstance(raw_presets, list) and len(raw_presets) > 0:
            loaded_presets: list[CookingSlotPreset] = []
            for idx, item in enumerate(raw_presets[:8], 1):
                if not isinstance(item, dict):
                    continue
                tab_name = str(item.get("tab", "Oven"))
                if tab_name not in APPLIANCE_NAMES:
                    tab_name = "Oven"
                row_num = int(item.get("row", 1))
                if row_num not in (1, 2, 3):
                    row_num = 1
                loaded_presets.append(
                    CookingSlotPreset(
                        slot=idx,
                        enabled=bool(item.get("enabled", False)),
                        tab=tab_name,
                        row=row_num,
                    )
                )
            while len(loaded_presets) < 8:
                loaded_presets.append(
                    CookingSlotPreset(slot=len(loaded_presets) + 1, enabled=False, tab="Oven", row=1)
                )
            cfg.slot_presets = loaded_presets
        else:
            cfg.slot_presets = migrate_slot_presets(cfg.appliance_tabs, cfg.tab_rows, cfg.tab_row_counts)

        if "errands_slot_rects" in data:
            cfg.errands_slot_rects = [RectNorm(**r) for r in data["errands_slot_rects"]]
        else:
            cfg.errands_slot_rects = base.errands_slot_rects

        if "errands_order_points" in data:
            cfg.errands_order_points = [PointNorm(**p) for p in data["errands_order_points"]]
        else:
            cfg.errands_order_points = base.errands_order_points

        if "errands_rules" in data:
            cfg.errands_rules = [ErrandsRowRule(**r) for r in data["errands_rules"]]
        else:
            cfg.errands_rules = base.errands_rules

        cfg.walk_to_errands_steps = [_step_from_dict(s) for s in data.get("walk_to_errands_steps", [])]
        cfg.walk_to_cooking_steps = [_step_from_dict(s) for s in data.get("walk_to_cooking_steps", [])]

        cfg.enable_respawn = bool(data.get("enable_respawn", base.enable_respawn))
        cfg.respawn_btn_x = max(0.0, min(1.0, float(data.get("respawn_btn_x", base.respawn_btn_x))))
        cfg.respawn_btn_y = max(0.0, min(1.0, float(data.get("respawn_btn_y", base.respawn_btn_y))))
        cfg.respawn_btn_calibrated = bool(data.get("respawn_btn_calibrated", base.respawn_btn_calibrated))
        cfg.respawn_menu_wait_sec = max(0.25, min(3.0, float(data.get("respawn_menu_wait_sec", base.respawn_menu_wait_sec))))
        cfg.respawn_post_wait_sec = max(0.20, min(10.0, float(data.get("respawn_post_wait_sec", base.respawn_post_wait_sec))))
        cfg.reset_pitch_before_errands = bool(data.get("reset_pitch_before_errands", base.reset_pitch_before_errands))
        cfg.retry_on_panel_fail = bool(data.get("retry_on_panel_fail", base.retry_on_panel_fail))
        cfg.max_move_retries = max(0, min(10, int(data.get("max_move_retries", base.max_move_retries))))
        cfg.reset_pitch_macro_name = str(data.get("reset_pitch_macro_name", base.reset_pitch_macro_name))
        cfg.walk_to_errands_macro_name = str(data.get("walk_to_errands_macro_name", base.walk_to_errands_macro_name))
        cfg.walk_to_cooking_macro_name = str(data.get("walk_to_cooking_macro_name", base.walk_to_cooking_macro_name))
        return cfg
    except Exception:  # noqa: BLE001
        return default_cooking_config()


def save_cooking_config(cfg: CookingConfig, path: Path = CONFIG_PATH) -> None:
    path.write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding="utf-8")
