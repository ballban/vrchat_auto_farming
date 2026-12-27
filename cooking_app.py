"""Auto-Cooking & 15-Minute Errands GUI for VRChat Pokopoko Farm (PyQt6).

Hybrid low-interruption design:
- 99% of the time (monitoring & waiting) runs completely in the background via
  PrintWindow capture + dynamic vision_panel.py detection (zero calibration boxes!).
- Only when an actionable button appears (Take / bright-green Cook / Tab switch /
  Errands Order), it briefly focuses VRChat (~0.35s), holds Tab to move the cursor
  without turning the camera, clicks the exact dynamically detected button, restores
  both the original mouse cursor position and previous foreground window, and verifies
  the state change visually.
- Walking between the Cooking and Errands boards reuses pure-OSC macro_app presets.
"""

from __future__ import annotations

import sys
import threading
import time

import numpy as np
from PyQt6.QtCore import QPoint, QRect, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPaintEvent, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cooking_config import APPLIANCE_NAMES, CookingConfig, load_cooking_config, save_cooking_config
from macro_engine import MacroPreset, MacroRunner, list_presets
from osc_client import VRChatOSCClient
from panel_clicker import PanelClicker, capture_cursor_normalized
from timer_ocr import read_cooking_timers
from vision_panel import (
    BoxNorm,
    CookingDetection,
    DetectedTarget,
    ErrandsDetection,
    detect_cooking_panel,
    detect_errands_panel,
)
from window_capture import WindowInfo, capture_window_rgb, list_capturable_windows

COOKING_MIN_SLOTS = 1
COOKING_MAX_SLOTS = 8
COOKING_CALIBRATION_INTERVAL_SEC = 30.0
COOKING_TIMER_BUFFER_SEC = 2.0
COOKING_FOCUS_WAIT_SEC = 0.32


class DynamicPreviewWidget(QWidget):
    """Renders the live VRChat frame with dynamically detected UI overlays only."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(640, 380)
        self._image: QImage | None = None
        self._draw_rect = QRect()
        self._placeholder = "画面未取得：VRChat ウィンドウを選択してください（最小化不可）"
        self._mode = "cooking"  # "cooking" | "errands"
        self._cook_det = CookingDetection()
        self._err_det = ErrandsDetection()
        self._enabled_tabs: set[str] = set()
        self._slot_timers: dict[int, int] = {}

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        self.update()

    def set_placeholder(self, text: str) -> None:
        self._image = None
        self._placeholder = text
        self.update()

    def update_frame(
        self,
        rgb: np.ndarray,
        cook_det: CookingDetection,
        err_det: ErrandsDetection,
        enabled_tabs: set[str] | None = None,
        slot_timers: dict[int, int] | None = None,
    ) -> None:
        h, w, ch = rgb.shape
        self._image = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        self._cook_det = cook_det
        self._err_det = err_det
        if enabled_tabs is not None:
            self._enabled_tabs = enabled_tabs
        if slot_timers is not None:
            self._slot_timers = slot_timers
        self.update()

    def _compute_image_rect(self) -> QRect:
        if self._image is None or self._image.isNull():
            return QRect()
        scaled = self._image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        return QRect(x, y, scaled.width(), scaled.height())

    def _to_rect(self, b: BoxNorm) -> QRect:
        r = self._draw_rect
        return QRect(
            int(r.x() + b.x1 * r.width()),
            int(r.y() + b.y1 * r.height()),
            max(4, int(b.w * r.width())),
            max(4, int(b.h * r.height())),
        )

    def _to_px(self, nx: float, ny: float) -> QPoint:
        r = self._draw_rect
        return QPoint(int(r.x() + nx * r.width()), int(r.y() + ny * r.height()))

    def _draw_target(self, p: QPainter, target: DetectedTarget, color: QColor, text: str) -> None:
        rect = self._to_rect(target.box)
        p.setPen(QPen(color, 2))
        p.drawRect(rect)
        p.drawText(rect.x() + 2, max(self._draw_rect.y() + 14, rect.y() - 4), text)
        pt = self._to_px(target.click_x, target.click_y)
        p.setBrush(color)
        p.drawEllipse(pt, 5, 5)
        p.setBrush(Qt.BrushStyle.NoBrush)

    def paintEvent(self, _event: QPaintEvent) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(24, 26, 32))

        if self._image is None or self._image.isNull():
            p.setPen(QColor(180, 185, 195))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._placeholder)
            return

        self._draw_rect = self._compute_image_rect()
        p.drawImage(self._draw_rect, self._image)

        if self._mode == "cooking":
            d = self._cook_det
            if d.panel is not None:
                p.setPen(QPen(QColor(0, 220, 255, 140), 1, Qt.PenStyle.DashLine))
                p.drawRect(self._to_rect(d.panel))
            # Show small cyan target dots for enabled tabs so users can confirm tab alignment.
            for name in self._enabled_tabs:
                tt = d.tab_targets.get(name)
                if tt is not None:
                    pt = self._to_px(tt.click_x, tt.click_y)
                    p.setPen(QPen(QColor(0, 230, 255), 1))
                    p.setBrush(QColor(0, 230, 255))
                    p.drawEllipse(pt, 4, 4)
                    p.setBrush(Qt.BrushStyle.NoBrush)
            for tab in d.active_tabs:
                self._draw_target(p, tab, QColor(90, 240, 145), f"TAB: {tab.label}")
            for i, tb in enumerate(d.take_buttons, 1):
                self._draw_target(p, tb, QColor(40, 235, 120), f"TAKE #{i}")
            if d.slots:
                for i, (sbox, state) in enumerate(d.slots, 1):
                    if state == "ready":
                        continue
                    rect = self._to_rect(sbox)
                    if state == "cooking":
                        p.setPen(QPen(QColor(250, 170, 65), 2))
                        p.drawRect(rect)
                        sec = self._slot_timers.get(i)
                        if sec is not None:
                            mm, ss = divmod(max(0, sec), 60)
                            label = f"C{i} {mm}:{ss:02d}"
                        else:
                            label = f"C{i} 調理中"
                        p.drawText(rect.x() + 2, rect.y() + 12, label)
                    elif state == "locked":
                        p.setPen(QPen(QColor(245, 200, 70), 2))
                        p.drawRect(rect)
                        p.drawText(rect.x() + 2, rect.y() + 12, f"C{i} 錠")
                    else:
                        p.setPen(QPen(QColor(110, 220, 170, 180), 1, Qt.PenStyle.DashLine))
                        p.drawRect(rect)
                        p.drawText(rect.x() + 2, rect.y() + 12, f"C{i} 空")
            else:
                for i, bar in enumerate(d.cooking_bars, 1):
                    p.setPen(QPen(QColor(250, 170, 65), 2))
                    rect = self._to_rect(bar.box)
                    p.drawRect(rect)
                    p.drawText(rect.x(), rect.y() - 4, f"COOKING #{i}")
            for row_idx, (target, craftable) in d.cook_row_targets.items():
                color = QColor(90, 185, 255) if craftable else QColor(150, 155, 165, 140)
                rect = self._to_rect(target.box)
                p.setPen(QPen(color, 2 if craftable else 1, Qt.PenStyle.SolidLine if craftable else Qt.PenStyle.DashLine))
                p.drawRect(rect)
                p.drawText(rect.x() + 2, rect.y() - 3, f"R{row_idx}" + ("✓" if craftable else ""))
        else:
            e = self._err_det
            if e.panel is not None:
                p.setPen(QPen(QColor(0, 220, 255, 140), 1, Qt.PenStyle.DashLine))
                p.drawRect(self._to_rect(e.panel))
            for i, (box, occ) in enumerate(e.slots, 1):
                state = e.slot_states[i - 1] if i - 1 < len(e.slot_states) else ("occupied" if occ else "empty")
                if state == "occupied":
                    color = QColor(255, 120, 110)
                    txt = f"O{i} 済"
                elif state == "locked":
                    color = QColor(245, 200, 70)
                    txt = f"O{i} 錠"
                else:
                    color = QColor(64, 235, 130)
                    txt = f"O{i} 空"
                rect = self._to_rect(box)
                p.setPen(QPen(color, 2))
                p.drawRect(rect)
                p.drawText(rect.x() + 2, max(self._draw_rect.y() + 12, rect.y() - 3), txt)
            for btn in e.order_buttons:
                color = QColor(64, 235, 130) if btn.enabled else QColor(255, 215, 70)
                rect = self._to_rect(btn.box)
                p.setPen(QPen(color, 2))
                p.drawRect(rect)
                pt = self._to_px(btn.click_x, btn.click_y)
                p.setBrush(color)
                p.drawEllipse(pt, 4, 4)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawText(rect.x() + 4, rect.y() + 14, btn.label)


class AutoCookingWindow(QMainWindow):
    logSignal = pyqtSignal(str)
    statsSignal = pyqtSignal()
    workerDoneSignal = pyqtSignal(str)
    macroDoneSignal = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("VRChat ぽこぽこファーム 自動料理 & 定期発注")
        self.resize(1300, 860)

        self.cfg: CookingConfig = load_cooking_config()
        self.osc = VRChatOSCClient(self.cfg.osc_host, self.cfg.osc_port)
        self.presets: list[MacroPreset] = list_presets()

        self.windows: list[WindowInfo] = []
        self.selected_hwnd = 0
        self.running = False
        self.run_mode = "cooking"  # "cooking" | "errands_only"
        self.busy = False
        self.stop_event = threading.Event()
        self.worker_thread: threading.Thread | None = None
        self.runner: MacroRunner | None = None

        self.phase = "cooking"  # "cooking" | "walk_to_errands" | "ordering" | "walk_to_cooking"
        self.last_action_at = 0.0
        self.next_cook_check_at = time.monotonic()
        self.next_errands_at = time.monotonic() + self.cfg.errands_interval_min * 60.0
        self.next_errands_check_at = time.monotonic()
        self.tab_cycle_idx = 0
        self._cook_quota_left: dict[tuple[str, int], int] = {}
        self._cook_skipped_tabs: set[str] = set()
        self._cook_retry_counts: dict[tuple[str, int], int] = {}
        self._cook_failed_rows: set[tuple[str, int]] = set()
        self._pending_cook_attempt: tuple[str, list[int], int, int, int] | None = None
        self._tab_switch_retries: dict[str, int] = {}
        self._slot_timer_deadlines: dict[int, float] = {}
        self._errands_quota_left: dict[int, int] = {}
        self._errands_no_panel_logged = False
        self._errands_move_retries = 0
        self._errands_in_place_retries = 0
        self._cook_move_retries = 0
        self._cook_no_panel_count = 0
        self._nav_test_active = False
        self._nav_test_use_pitch_reset = False
        self._pending_errands_pitch_reset = False
        self._ui_loading = True
        self.last_error: str | None = None
        self.last_cook_det = CookingDetection()
        self.last_err_det = ErrandsDetection()
        self._preview_mode = "cooking"

        self.take_count = 0
        self.cook_count = 0
        self.order_count = 0

        self.tab_checkboxes: dict[str, QCheckBox] = {}
        self.tab_row_checks: dict[str, dict[int, QCheckBox]] = {}
        self.tab_row_spins: dict[str, dict[int, QSpinBox]] = {}
        self._cooking_ui_loading = False
        self._errands_table_loading = False
        self._errands_qty_spins: dict[int, QSpinBox] = {}

        self.logSignal.connect(self._log)
        self.statsSignal.connect(self._update_stats)
        self.workerDoneSignal.connect(self._on_worker_done)
        self.macroDoneSignal.connect(self._on_walk_done)

        self._build_ui()
        self._refresh_windows()
        self._refresh_macro_combos()
        self._populate_errands_rules_table()
        self._reset_cook_quota()
        self._reset_errands_quota()
        self._ui_loading = False

        self.timer = QTimer(self)
        self.timer.setInterval(400)
        self.timer.timeout.connect(self._tick)
        self.timer.start()

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)

        # Top global bar
        top = QHBoxLayout()
        top.addWidget(QLabel("対象ウィンドウ:"))
        self.win_combo = QComboBox()
        self.win_combo.currentIndexChanged.connect(self._on_window_selected)
        top.addWidget(self.win_combo, stretch=1)

        refresh_btn = QPushButton("ウィンドウ更新")
        refresh_btn.clicked.connect(self._refresh_windows)
        top.addWidget(refresh_btn)

        self.restore_focus_chk = QCheckBox("クリック後に元のウィンドウとカーソル位置へ戻す")
        self.restore_focus_chk.setChecked(True)
        top.addWidget(self.restore_focus_chk)
        outer.addLayout(top)

        # Middle split
        mid = QHBoxLayout()
        outer.addLayout(mid, stretch=1)

        left_col = QVBoxLayout()
        mid.addLayout(left_col, stretch=3)

        self.preview = DynamicPreviewWidget()
        left_col.addWidget(self.preview, stretch=1)

        action_bar = QHBoxLayout()
        self.test_btn = QPushButton("検出中のボタンをテストクリック")
        self.test_btn.clicked.connect(self._test_click_first_detected)
        action_bar.addWidget(self.test_btn)

        self.detect_summary_label = QLabel("パネル未検出")
        self.detect_summary_label.setStyleSheet("color: #aab;")
        action_bar.addWidget(self.detect_summary_label, stretch=1)
        left_col.addLayout(action_bar)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(500)
        scroll.setWidget(self._build_right_panel())
        mid.addWidget(scroll, stretch=2)

        # Bottom run bar + log
        run_bar = QHBoxLayout()
        self.toggle_btn = QPushButton("自動料理 && 発注を開始")
        self.toggle_btn.setMinimumHeight(40)
        self.toggle_btn.setStyleSheet("font-weight: bold; font-size: 14px;")
        self.toggle_btn.clicked.connect(self._toggle_running)
        run_bar.addWidget(self.toggle_btn)

        self.errands_toggle_btn = QPushButton("自動購入のみ開始（放置）")
        self.errands_toggle_btn.setMinimumHeight(40)
        self.errands_toggle_btn.setStyleSheet("font-weight: bold; font-size: 14px;")
        self.errands_toggle_btn.clicked.connect(self._toggle_errands_only)
        run_bar.addWidget(self.errands_toggle_btn)

        self.errands_now_btn = QPushButton("今すぐ発注を実行")
        self.errands_now_btn.clicked.connect(self._trigger_errands_now)
        run_bar.addWidget(self.errands_now_btn)

        self.status_label = QLabel("待機")
        self.status_label.setStyleSheet("font-weight: bold; color: #5ce0a8; padding-left: 8px;")
        run_bar.addWidget(self.status_label, stretch=1)

        self.stats_label = QLabel("Take: 0 | Cook: 0 | Order: 0 | 次回発注: 12:00")
        run_bar.addWidget(self.stats_label)
        outer.addLayout(run_bar)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(120)
        outer.addWidget(self.log_box)

        self._log("動的認識＋瞬間 Tab 左クリック：固定枠・視点調整不要。普段はバックグラウンド監視し、クリック時のみ VRChat を操作してすぐ戻ります。")
        self._log("ヒント：調理器具タグと 1/2/3 行、発注物品にチェックを入れて「自動料理 & 発注を開始」を押してください。")

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 6, 0)
        layout.setSpacing(8)

        tabs_box = QGroupBox("自動料理：調理器具・料理行・数量（自動保存）")
        grid = QGridLayout(tabs_box)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(3)
        hdr_app = QLabel("調理器具")
        hdr_app.setStyleSheet("color: #aab; font-size: 11px;")
        grid.addWidget(hdr_app, 0, 0)
        for slot_num in (1, 2, 3):
            hdr = QLabel(f"{slot_num}行目（数量）")
            hdr.setStyleSheet("color: #aab; font-size: 11px;")
            grid.addWidget(hdr, 0, slot_num)

        self._cooking_ui_loading = True
        enabled_map = {t.name: t.enabled for t in self.cfg.appliance_tabs}
        for row_i, name in enumerate(APPLIANCE_NAMES, start=1):
            chk = QCheckBox(name)
            chk.setChecked(enabled_map.get(name, name in ("Juicer", "Oven")))
            chk.toggled.connect(self._sync_enabled_tabs)
            self.tab_checkboxes[name] = chk
            grid.addWidget(chk, row_i, 0)

            selected_rows = set(self.cfg.tab_rows.get(name, [1]))
            counts_map = self.cfg.tab_row_counts.get(name, {})
            self.tab_row_checks[name] = {}
            self.tab_row_spins[name] = {}
            for slot_num in (1, 2, 3):
                cell = QWidget()
                cl = QHBoxLayout(cell)
                cl.setContentsMargins(0, 0, 0, 0)
                cl.setSpacing(3)

                rchk = QCheckBox()
                rchk.setChecked(slot_num in selected_rows)
                rchk.setToolTip(f"{name} {slot_num}行目を有効化")
                rchk.toggled.connect(self._sync_enabled_tabs)
                self.tab_row_checks[name][slot_num] = rchk
                cl.addWidget(rchk)

                spin = QSpinBox()
                spin.setRange(1, 15)
                spin.setValue(max(1, min(15, int(counts_map.get(str(slot_num), 1)))))
                spin.setMinimumWidth(44)
                spin.setMaximumWidth(56)
                spin.setEnabled(rchk.isChecked())
                spin.setToolTip(f"{name} {slot_num}行目の1巡あたりの作成数")
                spin.valueChanged.connect(self._sync_enabled_tabs)
                self.tab_row_spins[name][slot_num] = spin
                cl.addWidget(spin)

                cl.addStretch(1)
                grid.addWidget(cell, row_i, slot_num)
        self._cooking_ui_loading = False
        layout.addWidget(tabs_box)

        rules_box = QGroupBox("自動購入（Errands）：5 物品（自動保存）")
        rl = QVBoxLayout(rules_box)
        self.errands_table = QTableWidget(0, 4)
        self.errands_table.setHorizontalHeaderLabels(["有効", "位置", "物品名（メモ）", "数量"])
        self.errands_table.setMinimumHeight(180)
        vh = self.errands_table.verticalHeader()
        if vh is not None:
            vh.setVisible(False)
            vh.setDefaultSectionSize(28)
        self.errands_table.itemChanged.connect(self._on_errands_table_changed)
        eh = self.errands_table.horizontalHeader()
        if eh is not None:
            eh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            eh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            eh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
            eh.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        rl.addWidget(self.errands_table)

        hint = QLabel(
            "空き枠を検出するとチェック済みの行を上から設定数量ぶん注文し、1巡ごとにリセットします。"
            "左のプレビューは動作状態／画面上のパネルに合わせて自動で料理⇔発注に切り替わります。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #aab; font-size: 11px;")
        rl.addWidget(hint)
        layout.addWidget(rules_box)

        e_box = QGroupBox("発注連携・移動設定（Respawn／マクロ）")
        ef = QFormLayout(e_box)
        ef.setVerticalSpacing(5)

        self.errands_check_spin = QDoubleSpinBox()
        self.errands_check_spin.setRange(10.0, 1800.0)
        self.errands_check_spin.setSingleStep(10.0)
        self.errands_check_spin.setDecimals(0)
        self.errands_check_spin.setSuffix(" s")
        self.errands_check_spin.setValue(self.cfg.errands_check_interval_sec)
        self.errands_check_spin.valueChanged.connect(self._sync_settings)
        ef.addRow("単独放置のチェック間隔:", self.errands_check_spin)

        self.enable_errands_chk = QCheckBox("自動料理と定期発注（Errands）を一緒に実行する")
        self.enable_errands_chk.setChecked(self.cfg.enable_errands)
        self.enable_errands_chk.toggled.connect(self._sync_settings)
        ef.addRow(self.enable_errands_chk)

        self.errands_interval_spin = QDoubleSpinBox()
        self.errands_interval_spin.setRange(1.0, 120.0)
        self.errands_interval_spin.setSingleStep(1.0)
        self.errands_interval_spin.setSuffix(" min")
        self.errands_interval_spin.setValue(self.cfg.errands_interval_min)
        self.errands_interval_spin.valueChanged.connect(self._sync_settings)
        ef.addRow("連携時の発注間隔:", self.errands_interval_spin)

        self.enable_respawn_chk = QCheckBox("移動前に Esc → Respawn を自動実行する")
        self.enable_respawn_chk.setChecked(self.cfg.enable_respawn)
        self.enable_respawn_chk.toggled.connect(self._sync_settings)
        ef.addRow(self.enable_respawn_chk)

        resp_row = QHBoxLayout()
        self.respawn_x_spin = QDoubleSpinBox()
        self.respawn_x_spin.setRange(0.0, 1.0)
        self.respawn_x_spin.setDecimals(4)
        self.respawn_x_spin.setSingleStep(0.01)
        self.respawn_x_spin.setValue(self.cfg.respawn_btn_x)
        self.respawn_x_spin.valueChanged.connect(self._on_respawn_coord_changed)
        resp_row.addWidget(QLabel("X:"))
        resp_row.addWidget(self.respawn_x_spin)

        self.respawn_y_spin = QDoubleSpinBox()
        self.respawn_y_spin.setRange(0.0, 1.0)
        self.respawn_y_spin.setDecimals(4)
        self.respawn_y_spin.setSingleStep(0.01)
        self.respawn_y_spin.setValue(self.cfg.respawn_btn_y)
        self.respawn_y_spin.valueChanged.connect(self._on_respawn_coord_changed)
        resp_row.addWidget(QLabel("Y:"))
        resp_row.addWidget(self.respawn_y_spin)
        resp_row.addStretch(1)
        ef.addRow("Respawn 位置:", resp_row)

        resp_btn_row = QHBoxLayout()
        self.pick_respawn_btn = QPushButton("3秒後に座標取得")
        self.pick_respawn_btn.clicked.connect(self._pick_respawn_coords)
        resp_btn_row.addWidget(self.pick_respawn_btn)

        self.test_respawn_btn = QPushButton("Respawn テスト")
        self.test_respawn_btn.clicked.connect(self._test_respawn)
        resp_btn_row.addWidget(self.test_respawn_btn)
        resp_btn_row.addStretch(1)
        ef.addRow(resp_btn_row)

        self.respawn_status_label = QLabel()
        self.respawn_status_label.setWordWrap(True)
        self._update_respawn_status_label()
        ef.addRow(self.respawn_status_label)

        self.respawn_wait_spin = QDoubleSpinBox()
        self.respawn_wait_spin.setRange(0.2, 10.0)
        self.respawn_wait_spin.setSingleStep(0.1)
        self.respawn_wait_spin.setSuffix(" s")
        self.respawn_wait_spin.setValue(self.cfg.respawn_post_wait_sec)
        self.respawn_wait_spin.valueChanged.connect(self._sync_settings)
        ef.addRow("Respawn 後待機:", self.respawn_wait_spin)

        self.reset_pitch_before_errands_chk = QCheckBox("買い物移動前にも視点リセット（再試行時は常に実行）")
        self.reset_pitch_before_errands_chk.setChecked(self.cfg.reset_pitch_before_errands)
        self.reset_pitch_before_errands_chk.toggled.connect(self._sync_settings)
        ef.addRow(self.reset_pitch_before_errands_chk)

        retry_row = QHBoxLayout()
        self.retry_on_fail_chk = QCheckBox("認識失敗時に Respawn 再試行")
        self.retry_on_fail_chk.setChecked(self.cfg.retry_on_panel_fail)
        self.retry_on_fail_chk.toggled.connect(self._sync_settings)
        retry_row.addWidget(self.retry_on_fail_chk)
        retry_row.addWidget(QLabel("上限:"))
        self.max_retries_spin = QSpinBox()
        self.max_retries_spin.setRange(0, 10)
        self.max_retries_spin.setValue(self.cfg.max_move_retries)
        self.max_retries_spin.valueChanged.connect(self._sync_settings)
        retry_row.addWidget(self.max_retries_spin)
        retry_row.addStretch(1)
        ef.addRow(retry_row)

        self.reset_pitch_combo = QComboBox()
        self.walk_to_combo = QComboBox()
        self.walk_back_combo = QComboBox()
        self.reset_pitch_combo.currentIndexChanged.connect(self._sync_macro_selections)
        self.walk_to_combo.currentIndexChanged.connect(self._sync_macro_selections)
        self.walk_back_combo.currentIndexChanged.connect(self._sync_macro_selections)
        ef.addRow("視点リセットマクロ:", self.reset_pitch_combo)
        ef.addRow("原点 → 買い物板:", self.walk_to_combo)
        ef.addRow("原点 → 料理板:", self.walk_back_combo)

        reload_btn = QPushButton("macro_app プリセット一覧を更新")
        reload_btn.clicked.connect(self._refresh_macro_combos)
        ef.addRow(reload_btn)

        move_btn_row = QHBoxLayout()
        self.test_go_errands_btn = QPushButton("テスト: 買い物板へ移動")
        self.test_go_errands_btn.clicked.connect(lambda: self._run_move_sequence_test("to_errands"))
        move_btn_row.addWidget(self.test_go_errands_btn)
        self.test_go_cooking_btn = QPushButton("テスト: 料理板へ戻る")
        self.test_go_cooking_btn.clicked.connect(lambda: self._run_move_sequence_test("to_cooking"))
        move_btn_row.addWidget(self.test_go_cooking_btn)
        ef.addRow(move_btn_row)
        layout.addWidget(e_box)

        layout.addStretch(1)
        return panel

    def _sync_enabled_tabs(self) -> None:
        if self._cooking_ui_loading:
            return
        for tab in self.cfg.appliance_tabs:
            if tab.name in self.tab_checkboxes:
                tab.enabled = self.tab_checkboxes[tab.name].isChecked()
        for name, row_map in self.tab_row_checks.items():
            self.cfg.tab_rows[name] = [n for n in (1, 2, 3) if row_map[n].isChecked()]
            spin_map = self.tab_row_spins.get(name, {})
            count_entry = self.cfg.tab_row_counts.setdefault(name, {"1": 1, "2": 1, "3": 1})
            for n in (1, 2, 3):
                spin = spin_map.get(n)
                if spin is not None:
                    spin.setEnabled(row_map[n].isChecked())
                    count_entry[str(n)] = max(1, min(15, int(spin.value())))
        save_cooking_config(self.cfg)
        self._reset_cook_quota()
        self._cook_skipped_tabs.clear()
        self._cook_failed_rows.clear()
        self._cook_retry_counts.clear()

    def _enabled_tab_names(self) -> list[str]:
        return [name for name, chk in self.tab_checkboxes.items() if chk.isChecked()]

    def _row_target_qty(self, tab_name: str, row_num: int) -> int:
        spin = self.tab_row_spins.get(tab_name, {}).get(row_num)
        if spin is not None:
            return max(1, min(15, int(spin.value())))
        return max(1, min(15, int(self.cfg.tab_row_counts.get(tab_name, {}).get(str(row_num), 1))))

    def _selected_rows_for_tab(self, tab_name: str) -> list[int]:
        row_map = self.tab_row_checks.get(tab_name)
        if not row_map:
            return [1]
        return [n for n in (1, 2, 3) if row_map[n].isChecked()]

    def _selected_cook_targets(self) -> list[tuple[str, int, int]]:
        targets: list[tuple[str, int, int]] = []
        for name in self._enabled_tab_names():
            for row_num in self._selected_rows_for_tab(name):
                targets.append((name, row_num, self._row_target_qty(name, row_num)))
        return targets

    def _target_dish_count(self) -> int:
        return sum(qty for _, _, qty in self._selected_cook_targets())

    def _detected_unlocked_slots(self, det: CookingDetection | None = None) -> int:
        d = det if det is not None else self.last_cook_det
        if d.panel is not None and d.unlocked_count > 0:
            return max(COOKING_MIN_SLOTS, min(COOKING_MAX_SLOTS, d.unlocked_count))
        return COOKING_MAX_SLOTS

    def _cook_slot_cap(self, det: CookingDetection | None = None) -> int:
        total = self._target_dish_count()
        if total <= 0:
            return 0
        return min(self._detected_unlocked_slots(det), total)

    def _reset_cook_quota(self) -> None:
        self._cook_quota_left = {
            (name, row_num): qty
            for name, row_num, qty in self._selected_cook_targets()
        }

    def _ensure_cook_quota(self) -> None:
        targets = self._selected_cook_targets()
        if targets and not any(self._cook_quota_left.get((name, row_num), 0) > 0 for name, row_num, _ in targets):
            self._reset_cook_quota()

    def _pending_rows_for_tab(self, tab_name: str, include_failed: bool = False) -> list[int]:
        return [
            r
            for r in self._selected_rows_for_tab(tab_name)
            if self._cook_quota_left.get((tab_name, r), 0) > 0
            and (include_failed or (tab_name, r) not in self._cook_failed_rows)
        ]

    def _live_slot_timers(self, now: float | None = None) -> dict[int, int]:
        ts = time.monotonic() if now is None else now
        return {
            idx: max(0, int(round(dl - ts)))
            for idx, dl in self._slot_timer_deadlines.items()
            if dl > ts - 2.0
        }

    def _earliest_remaining_sec(self, now: float | None = None) -> int | None:
        ts = time.monotonic() if now is None else now
        future = [dl - ts for dl in self._slot_timer_deadlines.values() if dl > ts]
        if not future:
            return None
        return max(0, int(round(min(future))))

    def _schedule_next_cook_check(self, now: float) -> float:
        earliest = self._earliest_remaining_sec(now)
        calib_wait = COOKING_CALIBRATION_INTERVAL_SEC
        if earliest is not None:
            wait_sec = min(calib_wait, max(3.0, earliest + COOKING_TIMER_BUFFER_SEC))
        else:
            wait_sec = calib_wait
        self.next_cook_check_at = now + wait_sec
        return wait_sec

    def _refresh_slot_timers(self, frame: np.ndarray, det: CookingDetection) -> dict[int, int]:
        if not det.cooking_bars:
            self._slot_timer_deadlines.clear()
            return {}
        timers = read_cooking_timers(frame, det.slots)
        now = time.monotonic()
        if timers:
            self._slot_timer_deadlines = {idx: now + sec for idx, sec in timers.items()}
        else:
            # Drop stale entries for slots that are no longer cooking.
            active_idxs = {i for i, (_b, st) in enumerate(det.slots, 1) if st == "cooking"}
            self._slot_timer_deadlines = {
                idx: dl for idx, dl in self._slot_timer_deadlines.items() if idx in active_idxs
            }
        return timers

    def _sync_settings(self) -> None:
        if self._ui_loading:
            return
        self.cfg.enable_errands = self.enable_errands_chk.isChecked()
        self.cfg.errands_interval_min = self.errands_interval_spin.value()
        self.cfg.errands_check_interval_sec = self.errands_check_spin.value()
        self.cfg.enable_respawn = self.enable_respawn_chk.isChecked()
        self.cfg.respawn_post_wait_sec = self.respawn_wait_spin.value()
        self.cfg.reset_pitch_before_errands = self.reset_pitch_before_errands_chk.isChecked()
        self.cfg.retry_on_panel_fail = self.retry_on_fail_chk.isChecked()
        self.cfg.max_move_retries = self.max_retries_spin.value()
        save_cooking_config(self.cfg)

    def _on_respawn_coord_changed(self) -> None:
        if self._ui_loading:
            return
        self.cfg.respawn_btn_x = self.respawn_x_spin.value()
        self.cfg.respawn_btn_y = self.respawn_y_spin.value()
        self.cfg.respawn_btn_calibrated = (self.cfg.respawn_btn_x > 0.0 or self.cfg.respawn_btn_y > 0.0)
        self._update_respawn_status_label()
        save_cooking_config(self.cfg)

    def _update_respawn_status_label(self) -> None:
        if self.cfg.respawn_btn_calibrated:
            self.respawn_status_label.setText(
                f"設定済: ({self.cfg.respawn_btn_x:.4f}, {self.cfg.respawn_btn_y:.4f})"
            )
            self.respawn_status_label.setStyleSheet("color: #5ce0a8; font-size: 11px;")
        else:
            self.respawn_status_label.setText(
                "未設定：VRChat で Esc を開いて Respawn ボタンにマウスを合わせ「3秒後に座標取得」を押してください"
            )
            self.respawn_status_label.setStyleSheet("color: #f5c846; font-size: 11px;")

    def _pick_respawn_coords(self) -> None:
        if not self.selected_hwnd:
            self._log("先に VRChat ウィンドウを選択してください。")
            return
        self._log("3 秒後にマウス位置を Respawn ボタン座標として記録します。VRChat の Esc メニューで Respawn 上にカーソルを合わせてください...")
        self.pick_respawn_btn.setEnabled(False)

        def _capture() -> None:
            pos = capture_cursor_normalized(self.selected_hwnd)
            self.pick_respawn_btn.setEnabled(True)
            if pos is None:
                self._log("カーソル座標の取得に失敗しました。")
                return
            nx, ny = pos
            self._ui_loading = True
            self.respawn_x_spin.setValue(nx)
            self.respawn_y_spin.setValue(ny)
            self._ui_loading = False
            self.cfg.respawn_btn_x = nx
            self.cfg.respawn_btn_y = ny
            self.cfg.respawn_btn_calibrated = True
            self._update_respawn_status_label()
            save_cooking_config(self.cfg)
            self._log(f"Respawn ボタン座標を保存しました: ({nx:.4f}, {ny:.4f})")

        QTimer.singleShot(3000, _capture)

    def _test_respawn(self) -> None:
        if not self.selected_hwnd:
            self._log("先に VRChat ウィンドウを選択してください。")
            return
        if not self.cfg.respawn_btn_calibrated:
            self._log("先に Respawn ボタン座標を設定してください。")
            return
        if self.busy or self.running:
            self._log("実行中はテストできません。")
            return

        def _job() -> str:
            clicker = self._make_clicker()
            clicker.trigger_respawn(
                self.selected_hwnd,
                self.cfg.respawn_btn_x,
                self.cfg.respawn_btn_y,
                menu_wait_sec=self.cfg.respawn_menu_wait_sec,
                post_respawn_wait_sec=self.cfg.respawn_post_wait_sec,
            )
            self.logSignal.emit(f"Respawn テスト完了 | {clicker.last_diag}")
            return "respawn_test_ok"

        self._run_in_worker("Respawn テスト中...", _job)

    def _sync_macro_selections(self) -> None:
        if self._ui_loading:
            return
        self.cfg.reset_pitch_macro_name = self._combo_preset_name(self.reset_pitch_combo)
        self.cfg.walk_to_errands_macro_name = self._combo_preset_name(self.walk_to_combo)
        self.cfg.walk_to_cooking_macro_name = self._combo_preset_name(self.walk_back_combo)
        save_cooking_config(self.cfg)

    def _reset_errands_quota(self) -> None:
        self._errands_quota_left = {
            rule.row_index: max(1, int(rule.max_orders_per_cycle))
            for rule in self.cfg.errands_rules
            if rule.enabled
        }

    def _is_valid_cooking_panel(self, det: CookingDetection) -> bool:
        if det.panel is None or det.panel.w > 0.72:
            return False
        return len(det.active_tabs) >= 1 or (len(det.slots) == 8 and len(det.cook_row_targets) >= 2)

    def _is_valid_errands_panel(self, det: ErrandsDetection) -> bool:
        return det.panel is not None and det.panel.w >= 0.30 and len(det.order_buttons) >= 4

    def _set_preview_mode(self, mode: str) -> None:
        if mode != self._preview_mode:
            self._preview_mode = mode
        self.preview.set_mode(self._preview_mode)

    def _resolve_preview_mode(
        self,
        cook_det: CookingDetection,
        err_det: ErrandsDetection,
    ) -> str:
        if self.running:
            if self.run_mode == "errands_only":
                return "errands"
            if self.phase in (
                "respawn_for_errands",
                "pitch_reset_for_errands",
                "walk_to_errands",
                "ordering",
            ):
                return "errands"
            return "cooking"
        if self._nav_test_active:
            if self.phase in ("respawn_for_errands", "pitch_reset_for_errands", "walk_to_errands"):
                return "errands"
            if self.phase in ("respawn_for_cooking", "pitch_reset_for_cooking", "walk_to_cooking"):
                return "cooking"
        if self.busy:
            return self._preview_mode
        cook_valid = self._is_valid_cooking_panel(cook_det)
        err_valid = self._is_valid_errands_panel(err_det)
        if err_valid and not cook_valid:
            return "errands"
        if cook_valid and not err_valid:
            return "cooking"
        if err_valid and cook_valid:
            if len(err_det.order_buttons) >= 4 and len(cook_det.active_tabs) == 0:
                return "errands"
            return "cooking"
        return self._preview_mode

    def _can_use_respawn(self) -> bool:
        return self.cfg.enable_respawn and self.cfg.respawn_btn_calibrated and bool(self.selected_hwnd)

    def _has_combo_macro(self, combo: QComboBox) -> bool:
        idx = combo.currentData()
        return idx is not None and 0 <= int(idx) < len(self.presets)

    def _start_respawn_step(self, next_phase: str) -> None:
        self.phase = next_phase
        self._log("Esc → Respawn を実行します...")

        def _job() -> str:
            clicker = self._make_clicker()
            clicker.trigger_respawn(
                self.selected_hwnd,
                self.cfg.respawn_btn_x,
                self.cfg.respawn_btn_y,
                menu_wait_sec=self.cfg.respawn_menu_wait_sec,
                post_respawn_wait_sec=self.cfg.respawn_post_wait_sec,
            )
            self.logSignal.emit(f"Respawn 完了 | {clicker.last_diag}")
            return "respawn_done"

        self._run_in_worker("Respawn 実行中...", _job)

    def _start_go_to_errands(self, use_pitch_reset: bool | None = None) -> None:
        if use_pitch_reset is None:
            use_pitch_reset = self.cfg.reset_pitch_before_errands
        self._pending_errands_pitch_reset = bool(use_pitch_reset)
        self._errands_in_place_retries = 0
        if self._can_use_respawn():
            self._start_respawn_step("respawn_for_errands")
            return
        if self._pending_errands_pitch_reset and self._start_walk_macro(self.reset_pitch_combo, "pitch_reset_for_errands"):
            return
        if self._start_walk_macro(self.walk_to_combo, "walk_to_errands"):
            return
        if self._nav_test_active:
            self._nav_test_active = False
            self.status_label.setText("移動テスト完了（マクロ未選択）")
            return
        self.phase = "ordering"

    def _start_return_to_cooking(self) -> None:
        if self._can_use_respawn():
            self._start_respawn_step("respawn_for_cooking")
            return
        if self._start_walk_macro(self.reset_pitch_combo, "pitch_reset_for_cooking"):
            return
        if self._start_walk_macro(self.walk_back_combo, "walk_to_cooking"):
            return
        if self._nav_test_active:
            self._nav_test_active = False
            self.status_label.setText("移動テスト完了（マクロ未選択）")
            return
        self.phase = "cooking"
        self.status_label.setText("実行中（バックグラウンド監視）")

    def _run_move_sequence_test(self, direction: str) -> None:
        if not self.selected_hwnd:
            self._log("先に VRChat ウィンドウを選択してください。")
            return
        if self.running or self.busy or (self.runner and self.runner.is_running):
            self._log("実行中は移動テストを開始できません。")
            return
        self._nav_test_active = True
        if direction == "to_errands":
            self._log("=== テスト開始: Respawn → 原点 → Errands ===")
            self._start_go_to_errands(use_pitch_reset=self.cfg.reset_pitch_before_errands)
        else:
            self._log("=== テスト開始: Respawn → 視点リセット → 原点 → 料理板 ===")
            self._start_return_to_cooking()

    def _combo_preset_name(self, combo: QComboBox) -> str:
        idx = combo.currentData()
        if idx is None or int(idx) < 0 or int(idx) >= len(self.presets):
            return ""
        return self.presets[int(idx)].name

    def _refresh_macro_combos(self) -> None:
        self.presets = list_presets()
        specs = (
            (self.reset_pitch_combo, self.cfg.reset_pitch_macro_name, "（視点リセットなし）"),
            (self.walk_to_combo, self.cfg.walk_to_errands_macro_name, "（移動マクロなし）"),
            (self.walk_back_combo, self.cfg.walk_to_cooking_macro_name, "（移動マクロなし）"),
        )
        for combo, saved_name, empty_label in specs:
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(empty_label, -1)
            for idx, preset in enumerate(self.presets):
                combo.addItem(preset.name, idx)
            p_idx = combo.findText(saved_name) if saved_name else -1
            combo.setCurrentIndex(p_idx if p_idx >= 0 else 0)
            combo.blockSignals(False)

    def _populate_errands_rules_table(self) -> None:
        self._errands_table_loading = True
        self._errands_qty_spins.clear()
        self.errands_table.setRowCount(len(self.cfg.errands_rules))
        for row, rule in enumerate(self.cfg.errands_rules):
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            chk.setCheckState(Qt.CheckState.Checked if rule.enabled else Qt.CheckState.Unchecked)
            self.errands_table.setItem(row, 0, chk)

            pos_item = QTableWidgetItem(f"{rule.row_index + 1}行目")
            pos_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.errands_table.setItem(row, 1, pos_item)

            name_item = QTableWidgetItem(rule.item_name)
            self.errands_table.setItem(row, 2, name_item)

            spin = QSpinBox()
            spin.setRange(1, 15)
            spin.setValue(max(1, min(15, int(rule.max_orders_per_cycle))))
            spin.setMinimumWidth(64)
            spin.valueChanged.connect(lambda val, r=row: self._on_errands_qty_changed(r, val))
            self._errands_qty_spins[row] = spin
            self.errands_table.setCellWidget(row, 3, spin)
        self._errands_table_loading = False

    def _on_errands_table_changed(self, item: QTableWidgetItem) -> None:
        if self._errands_table_loading:
            return
        row = item.row()
        if not (0 <= row < len(self.cfg.errands_rules)):
            return
        rule = self.cfg.errands_rules[row]
        if item.column() == 0:
            rule.enabled = item.checkState() == Qt.CheckState.Checked
        elif item.column() == 2:
            rule.item_name = item.text().strip()
        else:
            return
        save_cooking_config(self.cfg)
        self._reset_errands_quota()

    def _on_errands_qty_changed(self, row: int, val: int) -> None:
        if self._errands_table_loading:
            return
        if 0 <= row < len(self.cfg.errands_rules):
            self.cfg.errands_rules[row].max_orders_per_cycle = max(1, min(15, int(val)))
            save_cooking_config(self.cfg)
            self._reset_errands_quota()

    def _apply_errands_table(self) -> None:
        for row, rule in enumerate(self.cfg.errands_rules):
            chk = self.errands_table.item(row, 0)
            name_item = self.errands_table.item(row, 2)
            spin = self._errands_qty_spins.get(row)
            if chk is not None:
                rule.enabled = chk.checkState() == Qt.CheckState.Checked
            if name_item is not None:
                rule.item_name = name_item.text().strip()
            if spin is not None:
                rule.max_orders_per_cycle = max(1, min(15, int(spin.value())))
        save_cooking_config(self.cfg)
        self._reset_errands_quota()
        self._log("発注設定を保存しました。")

    def _make_clicker(self) -> PanelClicker:
        return PanelClicker(
            self.osc,
            click_mode="tab_mouse",
            restore_focus=self.restore_focus_chk.isChecked(),
            focus_wait_sec=COOKING_FOCUS_WAIT_SEC,
        )

    def _capture_latest(self) -> np.ndarray | None:
        if not self.selected_hwnd:
            return None
        frame, err = capture_window_rgb(self.selected_hwnd)
        if err or frame is None:
            return None
        return frame

    def _log(self, msg: str) -> None:
        self.log_box.appendPlainText(f"[{time.strftime('%H:%M:%S')}] {msg}")

    def _refresh_windows(self) -> None:
        self.windows = list_capturable_windows()
        self.win_combo.blockSignals(True)
        self.win_combo.clear()
        for info in self.windows:
            self.win_combo.addItem(info.label(), info.hwnd)
        self.win_combo.blockSignals(False)
        if self.windows:
            self.selected_hwnd = self.windows[0].hwnd
            self._log(f"ウィンドウを選択しました: {self.windows[0].label()}")
        else:
            self.selected_hwnd = 0

    def _on_window_selected(self, idx: int) -> None:
        if 0 <= idx < len(self.windows):
            self.selected_hwnd = self.windows[idx].hwnd
            self.last_error = None

    def _run_in_worker(self, label: str, fn) -> None:
        if self.busy:
            return
        self.busy = True
        self.stop_event.clear()
        self.status_label.setText(label)

        def _entry() -> None:
            msg = ""
            try:
                msg = fn() or ""
            except Exception as exc:  # noqa: BLE001
                msg = f"実行エラー: {exc}"
                self.logSignal.emit(msg)
            finally:
                self.osc.reset_all()
                self.workerDoneSignal.emit(msg)

        self.worker_thread = threading.Thread(target=_entry, daemon=True)
        self.worker_thread.start()

    def _on_worker_done(self, msg: str) -> None:
        self.busy = False
        self.last_action_at = time.monotonic()
        if msg == "respawn_test_ok":
            self.status_label.setText("Respawn テスト完了")
            return
        if msg == "respawn_done":
            if not self.running and not self._nav_test_active:
                self.status_label.setText("待機")
                return
            if self.phase == "respawn_for_errands":
                if self._pending_errands_pitch_reset and self._start_walk_macro(self.reset_pitch_combo, "pitch_reset_for_errands"):
                    return
                if self._start_walk_macro(self.walk_to_combo, "walk_to_errands"):
                    return
                if self._nav_test_active:
                    self._nav_test_active = False
                    self.status_label.setText("テスト完了: 買い物板移動（マクロ未選択）")
                    return
                self.phase = "ordering"
                return
            if self.phase == "respawn_for_cooking":
                if self._start_walk_macro(self.reset_pitch_combo, "pitch_reset_for_cooking"):
                    return
                if self._start_walk_macro(self.walk_back_combo, "walk_to_cooking"):
                    return
                if self._nav_test_active:
                    self._nav_test_active = False
                    self.status_label.setText("テスト完了: 料理板復帰（マクロ未選択）")
                    return
                self.phase = "cooking"
                return
        if self.running and self.run_mode == "errands_only":
            interval = self.cfg.errands_check_interval_sec
            # If we just placed orders and slots are still open (partial retry), re-check quickly.
            if msg == "発注リトライ":
                self.next_errands_check_at = self.last_action_at + min(10.0, interval)
            else:
                self.next_errands_check_at = self.last_action_at + interval
            self.status_label.setText(f"自動購入 実行中（次回チェック {int(self.next_errands_check_at - self.last_action_at)}s 後）")
            return
        if self.running and self.phase == "ordering":
            if msg == "errands_no_panel":
                can_retry = (
                    self.cfg.retry_on_panel_fail
                    and self._errands_move_retries < self.cfg.max_move_retries
                    and (self._can_use_respawn() or self._has_combo_macro(self.walk_to_combo))
                )
                if can_retry:
                    self._errands_move_retries += 1
                    self.logSignal.emit(
                        f"Errands パネル認識失敗のため Respawn してやり直します ({self._errands_move_retries}/{self.cfg.max_move_retries})"
                    )
                    self._start_go_to_errands(use_pitch_reset=True)
                    return
                self.logSignal.emit("Errands パネルを確認できなかったため、料理板へ戻ります。")
                self._errands_move_retries = 0
                self.next_errands_at = self.last_action_at + self.cfg.errands_interval_min * 60.0
                self._start_return_to_cooking()
                return
            if msg == "発注リトライ" and self._errands_in_place_retries < 2:
                self._errands_in_place_retries += 1
                self.status_label.setText("発注リトライ待機中...")
                return
            if msg in ("発注完了", "発注リトライ", "発注確認完了", "キャプチャ失敗"):
                self._errands_move_retries = 0
                self._errands_in_place_retries = 0
                self.next_errands_at = self.last_action_at + self.cfg.errands_interval_min * 60.0
                self._start_return_to_cooking()
                return
        elif self.running and self.phase == "cooking":
            if msg == "no_panel":
                self._cook_no_panel_count += 1
                can_retry = (
                    self._cook_no_panel_count >= 2
                    and self.cfg.retry_on_panel_fail
                    and self._cook_move_retries < self.cfg.max_move_retries
                    and (self._can_use_respawn() or self._has_combo_macro(self.walk_back_combo))
                )
                if can_retry:
                    self._cook_no_panel_count = 0
                    self._cook_move_retries += 1
                    self.logSignal.emit(
                        f"料理パネル認識失敗のため Respawn して戻り直します ({self._cook_move_retries}/{self.cfg.max_move_retries})"
                    )
                    self._start_return_to_cooking()
                    return
            elif msg != "キャプチャ失敗":
                self._cook_no_panel_count = 0
                self._cook_move_retries = 0
            if msg in ("take", "cook", "tab"):
                self.next_cook_check_at = self.last_action_at + 0.8
                self.status_label.setText("調理操作を続行中...")
            elif msg == "retry":
                self.next_cook_check_at = self.last_action_at + 1.2
                self.status_label.setText("調理操作を再試行中...")
            else:
                wait_sec = self._schedule_next_cook_check(self.last_action_at)
                earliest = self._earliest_remaining_sec(self.last_action_at)
                if earliest is not None:
                    mm, ss = divmod(earliest, 60)
                    self.status_label.setText(
                        f"調理待機（最短完了 {mm}:{ss:02d}／次回確認 {int(round(wait_sec))}s 後）"
                    )
                else:
                    self.status_label.setText(
                        f"自動料理 実行中（次回校正スキャン {int(round(wait_sec))}s 後）"
                    )
        elif not self.running:
            self.status_label.setText("待機")

    def _test_click_first_detected(self) -> None:
        if not self.selected_hwnd:
            self._log("先に VRChat ウィンドウを選択してください。")
            return
        target: DetectedTarget | None = None
        if self._preview_mode == "errands":
            e = self.last_err_det
            for btn in e.order_buttons:
                if btn.enabled:
                    target = btn
                    break
            if target is None:
                self._log("現在の画面に購入可能な Order ボタンがありません（全て Full またはパネル未検出）。")
                return
        else:
            d = self.last_cook_det
            if d.take_buttons:
                target = d.take_buttons[0]
            elif d.cook_buttons:
                target = d.cook_buttons[0]
            if target is None:
                self._log("現在の画面に緑色の TAKE / COOK ボタンが見つかりません。")
                return

        def _job() -> str:
            clicker = self._make_clicker()
            clicker.click_point(self.selected_hwnd, target.click_x, target.click_y)
            self.logSignal.emit(
                f"テストクリック完了 {target.label} ({target.click_x:.3f}, {target.click_y:.3f}) | {clicker.last_diag}"
            )
            return "test_ok"

        self._run_in_worker(f"テストクリック中: {target.label}...", _job)

    def _toggle_running(self) -> None:
        if self.running and self.run_mode == "cooking":
            self.running = False
            self._nav_test_active = False
            self.stop_event.set()
            if self.runner and self.runner.is_running:
                self.runner.stop()
            self.osc.reset_all()
            self.phase = "cooking"
            self._errands_move_retries = 0
            self._cook_move_retries = 0
            self._cook_no_panel_count = 0
            self._cook_skipped_tabs.clear()
            self._cook_failed_rows.clear()
            self._cook_retry_counts.clear()
            self._pending_cook_attempt = None
            self._tab_switch_retries.clear()
            self._slot_timer_deadlines.clear()
            self.toggle_btn.setText("自動料理 && 発注を開始")
            self.errands_toggle_btn.setEnabled(True)
            self.status_label.setText("停止しました")
            self._log("自動料理 & 発注を停止しました。")
            return
        if self.running:
            return
        if not self.selected_hwnd:
            self._log("先に VRChat ウィンドウを選択してください。")
            return
        if self.busy:
            self._log("別の処理を実行中のため開始できません。")
            return
        self.running = True
        self.run_mode = "cooking"
        self.stop_event.clear()
        self.phase = "cooking"
        self._set_preview_mode("cooking")
        self._cook_skipped_tabs.clear()
        self._cook_failed_rows.clear()
        self._cook_retry_counts.clear()
        self._pending_cook_attempt = None
        self._tab_switch_retries.clear()
        self._slot_timer_deadlines.clear()
        self._errands_move_retries = 0
        self._errands_in_place_retries = 0
        self._cook_move_retries = 0
        self._cook_no_panel_count = 0
        self._nav_test_active = False
        self._reset_cook_quota()
        self._reset_errands_quota()
        self.next_cook_check_at = time.monotonic()
        self.next_errands_at = time.monotonic() + self.cfg.errands_interval_min * 60.0
        self.toggle_btn.setText("自動料理 && 発注を停止")
        self.errands_toggle_btn.setEnabled(False)
        if (
            self._can_use_respawn()
            or self._has_combo_macro(self.walk_back_combo)
            or self._has_combo_macro(self.reset_pitch_combo)
        ):
            self.status_label.setText("料理台へ移動中...")
            self._log("自動料理 & 発注を開始します。まず Respawn → 料理台へ移動します。")
            self._start_return_to_cooking()
        else:
            self.status_label.setText("自動料理 & 発注 実行中（初回チェック中...）")
            self._log("自動料理 & 発注の監視を開始しました（Respawn/移動マクロ未設定のため現在位置から開始）。")

    def _toggle_errands_only(self) -> None:
        if self.running and self.run_mode == "errands_only":
            self.running = False
            self.stop_event.set()
            self.osc.reset_all()
            self.errands_toggle_btn.setText("自動購入のみ開始（放置）")
            self.toggle_btn.setEnabled(True)
            self.status_label.setText("停止しました")
            self._log("自動購入（単独放置）を停止しました。")
            return
        if self.running:
            return
        if not self.selected_hwnd:
            self._log("先に VRChat ウィンドウを選択してください。")
            return
        if not any(rule.enabled for rule in self.cfg.errands_rules):
            self._log("購入する物品に1つ以上チェックを入れてください。")
            return
        self._set_preview_mode("errands")
        self.running = True
        self.run_mode = "errands_only"
        self.stop_event.clear()
        self._errands_no_panel_logged = False
        self._reset_errands_quota()
        self.next_errands_check_at = time.monotonic()
        self.errands_toggle_btn.setText("自動購入を停止")
        self.toggle_btn.setEnabled(False)
        self.status_label.setText("自動購入 実行中（初回チェック中...）")
        self._log(f"自動購入（単独放置）を開始しました。チェック間隔: {int(self.cfg.errands_check_interval_sec)}s")

    def _trigger_errands_now(self) -> None:
        if not self.selected_hwnd:
            self._log("先に VRChat ウィンドウを選択してください。")
            return
        self.next_errands_at = time.monotonic()
        self.next_errands_check_at = time.monotonic()
        if not self.running:
            self._set_preview_mode("errands")
            self._run_in_worker("発注を1回実行中...", self._execute_errands_job)
        else:
            self._log("発注チェックを即時実行予約しました。")

    def _start_walk_macro(self, combo: QComboBox, target_phase: str) -> bool:
        idx = combo.currentData()
        if idx is None or int(idx) < 0 or int(idx) >= len(self.presets):
            return False
        preset = self.presets[int(idx)]
        self.phase = target_phase
        self.runner = MacroRunner(
            self.cfg.osc_host,
            self.cfg.osc_port,
            on_log=lambda m: self.logSignal.emit(m),
            on_finished=lambda r: self.macroDoneSignal.emit(r),
        )
        self.runner.start(preset, start_delay_sec=0.2)
        self._log(f"OSC 移動マクロを実行: {preset.name}")
        return True

    def _on_walk_done(self, reason: str) -> None:
        if not self.running and not self._nav_test_active:
            return
        self._log(f"マクロ完了 ({self.phase}): {reason}")
        if reason in ("停止しました", "キャンセルされました"):
            self._nav_test_active = False
            self.status_label.setText(reason)
            return
        if self.phase == "pitch_reset_for_errands":
            if self._start_walk_macro(self.walk_to_combo, "walk_to_errands"):
                return
            if self._nav_test_active:
                self._nav_test_active = False
                self.status_label.setText("テスト完了: 視点リセット")
                return
            self.phase = "ordering"
            return
        if self.phase == "walk_to_errands":
            if self._nav_test_active:
                self._nav_test_active = False
                self.status_label.setText("テスト完了: 買い物板前に到着")
                return
            self.phase = "ordering"
            self.status_label.setText("Errands 前に到着、発注を確認します...")
            return
        if self.phase == "pitch_reset_for_cooking":
            if self._start_walk_macro(self.walk_back_combo, "walk_to_cooking"):
                return
            if self._nav_test_active:
                self._nav_test_active = False
                self.status_label.setText("テスト完了: 視点リセット")
                return
            self.phase = "verify_cooking"
            return
        if self.phase == "walk_to_cooking":
            if self._nav_test_active:
                self._nav_test_active = False
                self.status_label.setText("テスト完了: 料理板前に到着")
                return
            self.phase = "verify_cooking"
            self.status_label.setText("料理パネルを確認中...")

    def _update_stats(self) -> None:
        now = time.monotonic()
        if self.running and self.run_mode == "errands_only":
            remain = max(0, int(self.next_errands_check_at - now))
            mm, ss = divmod(remain, 60)
            self.stats_label.setText(f"Order: {self.order_count} | 次回チェック: {mm:02d}:{ss:02d}")
            return
        err_remain = max(0, int(self.next_errands_at - now))
        emm, ess = divmod(err_remain, 60)
        if self.running and self.run_mode == "cooking":
            cook_remain = max(0, int(self.next_cook_check_at - now))
            cmm, css = divmod(cook_remain, 60)
            earliest = self._earliest_remaining_sec(now)
            eta_part = ""
            if earliest is not None:
                tmm, tss = divmod(earliest, 60)
                eta_part = f" | 最短完了: {tmm:02d}:{tss:02d}"
            if self.cfg.enable_errands:
                self.stats_label.setText(
                    f"Take: {self.take_count} | Cook: {self.cook_count} | Order: {self.order_count}{eta_part} | 次回確認: {cmm:02d}:{css:02d} | 次回発注: {emm:02d}:{ess:02d}"
                )
            else:
                self.stats_label.setText(
                    f"Take: {self.take_count} | Cook: {self.cook_count} | Order: {self.order_count}{eta_part} | 次回確認: {cmm:02d}:{css:02d}"
                )
            return
        self.stats_label.setText(
            f"Take: {self.take_count} | Cook: {self.cook_count} | Order: {self.order_count} | 次回発注: {emm:02d}:{ess:02d}"
        )

    def _execute_errands_job(self) -> str:
        frame = self._capture_latest()
        if frame is None:
            return "キャプチャ失敗"
        det = detect_errands_panel(frame)
        if not self._is_valid_errands_panel(det):
            if not self._errands_no_panel_logged:
                self._errands_no_panel_logged = True
                self.logSignal.emit("現在の画面に Errands 発注パネルが見つかりません。")
            return "errands_no_panel"
        self._errands_no_panel_logged = False

        empty_before = det.empty_count
        occ_before = det.occupied_count
        orderable = det.orderable_count

        if empty_before <= 0 and orderable <= 0:
            self.logSignal.emit(
                f"発注確認: 満枠（配達中 {occ_before} / ロック {det.locked_count} / 空き 0）のため待機"
            )
            return "発注確認完了"

        # If grid reported 0 empty but Order buttons are visually active, probe safely with 1 click.
        available = empty_before if empty_before > 0 else 1
        enabled_rules = [r for r in self.cfg.errands_rules if r.enabled]
        if not enabled_rules:
            self.logSignal.emit("購入対象がチェックされていません。")
            return "発注確認完了"

        # Refill cyclic quota whenever all enabled items have been ordered in the previous round.
        if not any(self._errands_quota_left.get(r.row_index, 0) > 0 for r in enabled_rules):
            self._reset_errands_quota()

        points: list[tuple[float, float]] = []
        plan_rows: list[int] = []
        plan_desc: list[str] = []
        remaining = available
        for rule in enabled_rules:
            if remaining <= 0:
                break
            left_qty = self._errands_quota_left.get(rule.row_index, 0)
            if left_qty <= 0:
                continue
            if 0 <= rule.row_index < len(det.order_buttons):
                btn = det.order_buttons[rule.row_index]
                if not btn.enabled:
                    continue
                qty = min(remaining, left_qty)
                points.extend([(btn.click_x, btn.click_y)] * qty)
                plan_rows.extend([rule.row_index] * qty)
                remaining -= qty
                label = rule.item_name or f"{rule.row_index + 1}行目"
                plan_desc.append(f"{label} x{qty}")

        if not points:
            self.logSignal.emit(
                f"発注確認: 空き枠 {empty_before} ありますが、対象ボタンがすべて Full / 無効です。"
            )
            return "発注確認完了"

        self.logSignal.emit(
            f"発注開始: 空き枠 {empty_before} (配達中 {occ_before} / 購入可 {orderable}) | 予定: {', '.join(plan_desc)}"
        )
        clicker = self._make_clicker()
        click_gap = max(0.35, self.cfg.click_gap_sec)
        clicker.click_points(self.selected_hwnd, points, gap_sec=click_gap)
        if self.stop_event.wait(0.60):
            return "発注完了"

        after = self._capture_latest()
        if after is not None:
            ad = detect_errands_panel(after)
            if ad.panel is not None:
                occ_delta = max(0, ad.occupied_count - occ_before)
                empty_delta = max(0, empty_before - ad.empty_count)
                delta = max(occ_delta, empty_delta)
                self.order_count += delta
                self.statsSignal.emit()
                for row_idx in plan_rows[:delta]:
                    if row_idx in self._errands_quota_left:
                        self._errands_quota_left[row_idx] = max(0, self._errands_quota_left[row_idx] - 1)
                self.logSignal.emit(
                    f"発注検証: 実際に増えた注文数 {delta}/{len(points)}（残り空き {ad.empty_count}）| {clicker.last_diag}"
                )
                if delta < len(points) and ad.empty_count > 0 and ad.orderable_count > 0:
                    return "発注リトライ"
                if delta == 0:
                    self.logSignal.emit("警告: クリック後に注文数が増えませんでした（コイン不足または判定ずれの可能性）")
        return "発注完了"

    def _log_timer_summary(self, timers: dict[int, int]) -> None:
        if not timers:
            return
        min_sec = min(timers.values())
        mm, ss = divmod(min_sec, 60)
        detail = ", ".join(f"C{i}:{s // 60}:{s % 60:02d}" for i, s in sorted(timers.items()))
        self.logSignal.emit(f"残り時間認識: 最短 {mm}:{ss:02d} ({detail})")

    def _poll_batch_cook_verified(
        self,
        expected_delta: int,
        before_cook_bars: int,
        before_empty: int,
        before_ready: int,
        timeout_sec: float = 3.0,
    ) -> tuple[int, np.ndarray | None, CookingDetection | None]:
        deadline = time.monotonic() + timeout_sec
        best_delta = 0
        last_frame: np.ndarray | None = None
        last_det: CookingDetection | None = None
        while not self.stop_event.is_set():
            if self.stop_event.wait(0.35):
                break
            after = self._capture_latest()
            if after is not None:
                ad = detect_cooking_panel(after)
                if ad.panel is not None:
                    last_frame = after
                    last_det = ad
                    cook_delta = max(0, len(ad.cooking_bars) - before_cook_bars)
                    empty_delta = max(0, before_empty - ad.empty_count)
                    ready_delta = max(0, len(ad.take_buttons) - before_ready)
                    delta = max(cook_delta, empty_delta, ready_delta)
                    if delta > best_delta:
                        best_delta = delta
                    if best_delta >= expected_delta:
                        return min(best_delta, expected_delta), after, ad
            if time.monotonic() >= deadline:
                break
        return min(best_delta, expected_delta), last_frame, last_det

    def _execute_cooking_step_job(self) -> str:
        frame = self._capture_latest()
        if frame is None:
            return "キャプチャ失敗"
        det = detect_cooking_panel(frame)
        if not self._is_valid_cooking_panel(det):
            self.logSignal.emit("料理パネルが見つかりません。パネルの方を向いてください。")
            return "no_panel"

        clicker = self._make_clicker()

        # 0. Reconcile any delayed cooking start from the previous attempt BEFORE clicking again (prevents double-cook!).
        if self._pending_cook_attempt is not None:
            p_tab, p_rows, b_bars, b_empty, b_ready = self._pending_cook_attempt
            self._pending_cook_attempt = None
            cook_delta = max(0, len(det.cooking_bars) - b_bars)
            empty_delta = max(0, b_empty - det.empty_count)
            ready_delta = max(0, len(det.take_buttons) - b_ready)
            late_delta = min(len(p_rows), max(cook_delta, empty_delta, ready_delta))
            if late_delta > 0:
                self.cook_count += late_delta
                for r in p_rows[:late_delta]:
                    key = (p_tab, r)
                    if key in self._cook_quota_left:
                        self._cook_quota_left[key] = max(0, self._cook_quota_left[key] - 1)
                    self._cook_retry_counts.pop(key, None)
                self._cook_skipped_tabs.clear()
                self.statsSignal.emit()
                self.logSignal.emit(
                    f"遅延反映を検出 ({p_tab}): {late_delta}/{len(p_rows)} を計上し、二重調理を防止しました。"
                )
                return "cook"

        # 1. Batch-click all visible green Take cards in one quick burst, then poll to verify.
        if det.take_buttons:
            before_cnt = len(det.take_buttons)
            pts = [(tb.click_x, tb.click_y) for tb in det.take_buttons]
            clicker.click_points(self.selected_hwnd, pts, gap_sec=0.45)
            deadline = time.monotonic() + max(1.8, self.cfg.post_take_wait_sec)
            last_remaining = before_cnt
            saw_panel = False
            while not self.stop_event.is_set():
                if self.stop_event.wait(0.35):
                    return "停止しました"
                after = self._capture_latest()
                if after is not None:
                    ad = detect_cooking_panel(after)
                    if ad.panel is not None:
                        saw_panel = True
                        last_remaining = len(ad.take_buttons)
                        if last_remaining < before_cnt:
                            delta = before_cnt - last_remaining
                            self.take_count += delta
                            self._cook_skipped_tabs.clear()
                            self._cook_failed_rows.clear()
                            self._cook_retry_counts.clear()
                            self.statsSignal.emit()
                            self.logSignal.emit(f"Take 回収確認 x{delta}（残り {last_remaining}）")
                            return "take"
                if time.monotonic() >= deadline:
                    break
            if saw_panel:
                self.logSignal.emit(f"警告: Take クリック後も緑カードが残っています | {clicker.last_diag}")
                return "no_change"
            return "take"

        # 2. If active cooking dishes already satisfy the target/unlocked slot cap, refresh timers & sleep.
        slot_cap = self._cook_slot_cap(det)
        if slot_cap <= 0 or len(det.cooking_bars) >= slot_cap:
            self._cook_skipped_tabs.clear()
            self._cook_failed_rows.clear()
            self._cook_retry_counts.clear()
            if det.cooking_bars:
                timers = self._refresh_slot_timers(frame, det)
                self._log_timer_summary(timers)
            else:
                self._slot_timer_deadlines.clear()
            return "full"

        # Refill cyclic quota once all configured dish quantities have been cooked.
        self._ensure_cook_quota()

        # 3. Batch-cook all craftable pending rows on the active tab in a single focus burst.
        cur_tab_name = det.active_tabs[0].label if det.active_tabs else ""
        enabled_tabs_set = set(self._enabled_tab_names())
        needed = max(0, min(det.empty_count, slot_cap - len(det.cooking_bars)))
        if cur_tab_name and needed > 0:
            pending_rows = self._pending_rows_for_tab(cur_tab_name)
            if cur_tab_name in enabled_tabs_set and pending_rows:
                points: list[tuple[float, float]] = []
                plan_rows: list[int] = []
                plan_desc: list[str] = []
                remaining = needed
                for row_num in pending_rows:
                    if remaining <= 0:
                        break
                    entry = det.cook_row_targets.get(row_num)
                    if entry is None:
                        continue
                    target, craftable = entry
                    if not craftable:
                        continue
                    left_qty = self._cook_quota_left.get((cur_tab_name, row_num), 0)
                    if left_qty <= 0:
                        continue
                    qty = min(remaining, left_qty)
                    points.extend([(target.click_x, target.click_y)] * qty)
                    plan_rows.extend([row_num] * qty)
                    plan_desc.append(f"{row_num}行目x{qty}")
                    remaining -= qty

                if points:
                    before_cook_bars = len(det.cooking_bars)
                    before_empty = det.empty_count
                    before_ready = len(det.take_buttons)
                    self.logSignal.emit(
                        f"まとめて調理開始 ({cur_tab_name}): {', '.join(plan_desc)}（空き枠 {det.empty_count}）"
                    )
                    clicker.click_points(self.selected_hwnd, points, gap_sec=0.45)
                    timeout_sec = min(5.0, 2.6 + 0.35 * len(points))
                    delta, after_frame, after_det = self._poll_batch_cook_verified(
                        len(points),
                        before_cook_bars,
                        before_empty,
                        before_ready,
                        timeout_sec=timeout_sec,
                    )
                    if self.stop_event.is_set():
                        return "停止しました"
                    if delta > 0:
                        self._pending_cook_attempt = None
                        self.cook_count += delta
                        for r in plan_rows[:delta]:
                            key = (cur_tab_name, r)
                            if key in self._cook_quota_left:
                                self._cook_quota_left[key] = max(0, self._cook_quota_left[key] - 1)
                            self._cook_retry_counts.pop(key, None)
                        self._cook_skipped_tabs.clear()
                        self.statsSignal.emit()
                        rem_list = ", ".join(
                            f"{t}#{r}x{q}" for (t, r), q in self._cook_quota_left.items() if q > 0
                        ) or "1巡完了"
                        self.logSignal.emit(
                            f"調理開始確認 ({cur_tab_name}): {delta}/{len(points)}（残り予定: {rem_list}）| {clicker.last_diag}"
                        )
                        if after_frame is not None and after_det is not None:
                            new_cap = self._cook_slot_cap(after_det)
                            if new_cap > 0 and len(after_det.cooking_bars) >= new_cap:
                                timers = self._refresh_slot_timers(after_frame, after_det)
                                self._log_timer_summary(timers)
                                return "full"
                        return "cook"

                    if after_det is not None:
                        tab_key = (cur_tab_name, plan_rows[0])
                        retries = self._cook_retry_counts.get(tab_key, 0) + 1
                        self._cook_retry_counts[tab_key] = retries
                        if retries < 2:
                            self._pending_cook_attempt = (
                                cur_tab_name,
                                list(plan_rows),
                                before_cook_bars,
                                before_empty,
                                before_ready,
                            )
                            self.logSignal.emit(
                                f"警告: {cur_tab_name} の反応がないため再試行前に再確認します（{retries}/1）| {clicker.last_diag}"
                            )
                            return "retry"
                        self._pending_cook_attempt = None
                        for r in set(plan_rows):
                            self._cook_failed_rows.add((cur_tab_name, r))
                        self.logSignal.emit(
                            f"警告: {cur_tab_name} は再試行後も変化なし、今回はスキップして続行します | {clicker.last_diag}"
                        )
                        return "cook"
                    return "cook"
            if cur_tab_name in enabled_tabs_set:
                row_diag = {
                    k: (round(v[0].box.x1, 3), round(v[0].box.y1, 3), v[1])
                    for k, v in det.cook_row_targets.items()
                }
                if pending_rows and not det.cook_row_targets:
                    self.logSignal.emit(
                        f"デバッグ ({cur_tab_name}): 料理行未検出 rows={row_diag} btns={len(det.cook_buttons)} "
                        f"panel=({det.panel.x1:.3f},{det.panel.y1:.3f},{det.panel.x2:.3f},{det.panel.y2:.3f}) "
                        f"frame={frame.shape[1]}x{frame.shape[0]}"
                    )
                self._cook_skipped_tabs.add(cur_tab_name)

        # 4. Rotate only to enabled tabs that still have remaining quota and haven't been checked this pass.
        enabled_tabs = self._enabled_tab_names()
        if enabled_tabs:
            pending_tabs = [
                name
                for name in enabled_tabs
                if self._pending_rows_for_tab(name) and name not in self._cook_skipped_tabs
            ]
            if not pending_tabs:
                self._cook_skipped_tabs.clear()
                self._cook_failed_rows.clear()
                self._cook_retry_counts.clear()
                if det.cooking_bars:
                    timers = self._refresh_slot_timers(frame, det)
                    self._log_timer_summary(timers)
                else:
                    self._slot_timer_deadlines.clear()
                self.logSignal.emit("料理確認: 対象タブに現在作成可能な料理がないため待機します。")
                return "idle"
            for offset in range(len(pending_tabs)):
                idx = (self.tab_cycle_idx + offset) % len(pending_tabs)
                target_name = pending_tabs[idx]
                if target_name == cur_tab_name:
                    continue
                if target_name not in det.tab_targets:
                    self._cook_skipped_tabs.add(target_name)
                    continue
                self.tab_cycle_idx = (idx + 1) % max(1, len(pending_tabs))
                tt = det.tab_targets[target_name]
                clicker.click_point(self.selected_hwnd, tt.click_x, tt.click_y)
                deadline = time.monotonic() + max(1.8, self.cfg.tab_switch_wait_sec + 1.0)
                switched_ok = False
                seen_tab = cur_tab_name
                while not self.stop_event.is_set():
                    if self.stop_event.wait(0.30):
                        return "停止しました"
                    after = self._capture_latest()
                    if after is not None:
                        ad = detect_cooking_panel(after)
                        if ad.panel is not None and ad.active_tabs:
                            seen_tab = ad.active_tabs[0].label
                            if seen_tab == target_name:
                                switched_ok = True
                                break
                    if time.monotonic() >= deadline:
                        break
                if switched_ok:
                    self._tab_switch_retries.pop(target_name, None)
                    self.logSignal.emit(f"調理器具タブを切替確認 -> {target_name}")
                    return "tab"
                t_retries = self._tab_switch_retries.get(target_name, 0) + 1
                self._tab_switch_retries[target_name] = t_retries
                if t_retries < 2:
                    self.tab_cycle_idx = idx
                    self.logSignal.emit(
                        f"警告: タブ切替未確認 ({seen_tab} -> {target_name}) のため再試行します ({t_retries}/1) | {clicker.last_diag}"
                    )
                    return "retry"
                self._tab_switch_retries.pop(target_name, None)
                self._cook_skipped_tabs.add(target_name)
                self.logSignal.emit(
                    f"警告: タブ {target_name} への切替に失敗したためスキップします | {clicker.last_diag}"
                )
                return "tab"
        self._cook_skipped_tabs.clear()
        self._cook_failed_rows.clear()
        self._cook_retry_counts.clear()
        if det.cooking_bars:
            timers = self._refresh_slot_timers(frame, det)
            self._log_timer_summary(timers)
        else:
            self._slot_timer_deadlines.clear()
        return "idle"

    def _tick(self) -> None:
        if not self.selected_hwnd:
            return
        frame, err = capture_window_rgb(self.selected_hwnd)
        if err or frame is None:
            if err != self.last_error:
                self.last_error = err
                self.preview.set_placeholder(err or "キャプチャ失敗")
            return
        self.last_error = None

        self.last_cook_det = detect_cooking_panel(frame)
        self.last_err_det = detect_errands_panel(frame)
        self._set_preview_mode(self._resolve_preview_mode(self.last_cook_det, self.last_err_det))
        self.preview.update_frame(
            frame,
            self.last_cook_det,
            self.last_err_det,
            enabled_tabs=set(self._enabled_tab_names()),
            slot_timers=self._live_slot_timers(),
        )
        self._update_stats()

        d = self.last_cook_det
        target_count = self._target_dish_count()
        unlocked = self._detected_unlocked_slots(d)
        slot_cap = self._cook_slot_cap(d)
        if self._preview_mode == "cooking":
            if d.panel is None:
                self.detect_summary_label.setText("[料理] パネル未検出")
            else:
                tabs_str = ",".join(t.label for t in d.active_tabs) or "-"
                cap_str = f"{slot_cap}（1巡合計 {target_count}）" if target_count > unlocked else f"{slot_cap}"
                self.detect_summary_label.setText(
                    f"[料理] タブ: {tabs_str} | 解放枠: {d.unlocked_count}/8 | 回収TAKE: {len(d.take_buttons)} | 調理中: {len(d.cooking_bars)}/{cap_str} | 空き: {d.empty_count} | 錠: {d.locked_count}"
                )
        else:
            e = self.last_err_det
            if e.panel is None:
                self.detect_summary_label.setText("[発注] Errands パネル未検出")
            else:
                self.detect_summary_label.setText(
                    f"[発注] 空き枠: {e.empty_count} | 配達中: {e.occupied_count} | ロック: {e.locked_count} | 購入可ボタン: {e.orderable_count}/{len(e.order_buttons)}"
                )

        if not self.running or self.busy:
            return

        now = time.monotonic()
        if self.run_mode == "errands_only":
            if now < self.next_errands_check_at:
                return
            e = self.last_err_det
            if e.panel is None:
                self.next_errands_check_at = now + self.cfg.errands_check_interval_sec
                if not self._errands_no_panel_logged:
                    self._errands_no_panel_logged = True
                    self._log("Errands 発注パネル未検出のため待機します。")
                self.status_label.setText("パネル未検出（待機中）")
                return
            self._errands_no_panel_logged = False
            if e.empty_count <= 0 and e.orderable_count <= 0:
                self.next_errands_check_at = now + self.cfg.errands_check_interval_sec
                self.status_label.setText(
                    f"満枠待機中（配達中 {e.occupied_count} / 空き 0、次回確認 {int(self.cfg.errands_check_interval_sec)}s 後）"
                )
                return
            self._run_in_worker("空き枠を検出、自動購入中...", self._execute_errands_job)
            return

        if self.phase in (
            "respawn_for_errands",
            "pitch_reset_for_errands",
            "walk_to_errands",
            "respawn_for_cooking",
            "pitch_reset_for_cooking",
            "walk_to_cooking",
        ):
            return

        if self.phase == "verify_cooking":
            if self._is_valid_cooking_panel(d):
                self._cook_move_retries = 0
                self._cook_no_panel_count = 0
                self.phase = "cooking"
                self.next_cook_check_at = now + 0.5
                self._log("料理パネルの認識に成功しました。自動料理を再開します。")
                self.status_label.setText("料理パネル復帰確認、監視を再開")
                return
            can_retry = (
                self.cfg.retry_on_panel_fail
                and self._cook_move_retries < self.cfg.max_move_retries
                and (self._can_use_respawn() or self._has_combo_macro(self.walk_back_combo))
            )
            if can_retry:
                self._cook_move_retries += 1
                self._log(
                    f"料理パネル認識失敗のため Respawn してやり直します ({self._cook_move_retries}/{self.cfg.max_move_retries})"
                )
                self._start_return_to_cooking()
                return
            self._log("警告: リトライ後も料理パネルを認識できませんでした。30s 後に再確認します。")
            self._cook_move_retries = 0
            self.phase = "cooking"
            self.next_cook_check_at = now + COOKING_CALIBRATION_INTERVAL_SEC
            self.status_label.setText("料理パネル未検出（待機中）")
            return

        if self.phase == "ordering":
            self._run_in_worker("発注を実行中...", self._execute_errands_job)
            return

        if self.cfg.enable_errands and now >= self.next_errands_at:
            self.status_label.setText("発注サイクルへ移動中...")
            self._errands_move_retries = 0
            self._start_go_to_errands(use_pitch_reset=self.cfg.reset_pitch_before_errands)
            return

        if now < self.next_cook_check_at:
            return

        if d.panel is not None and not d.take_buttons and slot_cap <= 0:
            self.last_action_at = now
            self.next_cook_check_at = now + COOKING_CALIBRATION_INTERVAL_SEC
            self.status_label.setText("作成する料理行が未選択です（30秒ごとに校正スキャン）")
            return

        self._run_in_worker("料理状態・残り時間を確認中...", self._execute_cooking_step_job)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.running = False
        self.stop_event.set()
        self.timer.stop()
        if self.runner and self.runner.is_running:
            self.runner.stop()
            self.runner.wait(timeout=1.5)
        self.osc.close()
        save_cooking_config(self.cfg)
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    win = AutoCookingWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
