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
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cooking_config import APPLIANCE_NAMES, CookingConfig, load_cooking_config, save_cooking_config
from macro_engine import MacroPreset, MacroRunner, list_presets
from osc_client import VRChatOSCClient
from panel_clicker import PanelClicker
from vision_panel import (
    BoxNorm,
    CookingDetection,
    DetectedTarget,
    ErrandsDetection,
    detect_cooking_panel,
    detect_errands_panel,
)
from window_capture import WindowInfo, capture_window_rgb, list_capturable_windows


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
    ) -> None:
        h, w, ch = rgb.shape
        self._image = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        self._cook_det = cook_det
        self._err_det = err_det
        if enabled_tabs is not None:
            self._enabled_tabs = enabled_tabs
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
            for i, (box, occupied) in enumerate(e.slots, 1):
                color = QColor(255, 120, 110) if occupied else QColor(64, 235, 130)
                rect = self._to_rect(box)
                p.setPen(QPen(color, 2))
                p.drawRect(rect)
                p.drawText(rect.x() + 2, rect.y() - 4, f"O{i} {'済' if occupied else '空'}")
            for btn in e.order_buttons:
                pt = self._to_px(btn.click_x, btn.click_y)
                p.setPen(QPen(QColor(255, 215, 70), 2))
                p.setBrush(QColor(255, 215, 70))
                p.drawEllipse(pt, 4, 4)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawText(pt.x() + 6, pt.y() + 4, btn.label)


class AutoCookingWindow(QMainWindow):
    logSignal = pyqtSignal(str)
    statsSignal = pyqtSignal()
    workerDoneSignal = pyqtSignal(str)
    macroDoneSignal = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("VRChat ぽこぽこファーム 自動料理 & 15分定期発注")
        self.resize(1160, 740)

        self.cfg: CookingConfig = load_cooking_config()
        self.osc = VRChatOSCClient(self.cfg.osc_host, self.cfg.osc_port)
        self.presets: list[MacroPreset] = list_presets()

        self.windows: list[WindowInfo] = []
        self.selected_hwnd = 0
        self.running = False
        self.busy = False
        self.stop_event = threading.Event()
        self.worker_thread: threading.Thread | None = None
        self.runner: MacroRunner | None = None

        self.phase = "cooking"  # "cooking" | "walk_to_errands" | "ordering" | "walk_to_cooking"
        self.last_action_at = 0.0
        self.next_errands_at = time.monotonic() + self.cfg.errands_interval_min * 60.0
        self.tab_cycle_idx = 0
        self._dispatched: list[tuple[str, int]] = []
        self.last_error: str | None = None
        self.last_cook_det = CookingDetection()
        self.last_err_det = ErrandsDetection()

        self.take_count = 0
        self.cook_count = 0
        self.order_count = 0

        self.tab_checkboxes: dict[str, QCheckBox] = {}
        self.tab_row_checks: dict[str, dict[int, QCheckBox]] = {}

        self.logSignal.connect(self._log)
        self.statsSignal.connect(self._update_stats)
        self.workerDoneSignal.connect(self._on_worker_done)
        self.macroDoneSignal.connect(self._on_walk_done)

        self._build_ui()
        self._refresh_windows()
        self._refresh_macro_combos()
        self._populate_errands_rules_table()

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

        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(lambda i: self.preview.set_mode("cooking" if i == 0 else "errands"))
        mid.addWidget(self.tabs, stretch=2)

        self.tabs.addTab(self._build_cooking_tab(), "自動料理")
        self.tabs.addTab(self._build_errands_tab(), "15分定期発注")

        # Bottom run bar + log
        run_bar = QHBoxLayout()
        self.toggle_btn = QPushButton("自動料理を開始")
        self.toggle_btn.setMinimumHeight(40)
        self.toggle_btn.setStyleSheet("font-weight: bold; font-size: 14px;")
        self.toggle_btn.clicked.connect(self._toggle_running)
        run_bar.addWidget(self.toggle_btn)

        self.errands_now_btn = QPushButton("今すぐ発注を実行")
        self.errands_now_btn.clicked.connect(self._trigger_errands_now)
        run_bar.addWidget(self.errands_now_btn)

        self.status_label = QLabel("待機")
        self.status_label.setStyleSheet("font-weight: bold; color: #5ce0a8; padding-left: 8px;")
        run_bar.addWidget(self.status_label, stretch=1)

        self.stats_label = QLabel("Take: 0 | Cook: 0 | Order: 0 | 次回発注: 15:00")
        run_bar.addWidget(self.stats_label)
        outer.addLayout(run_bar)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(120)
        outer.addWidget(self.log_box)

        self._log("動的認識＋瞬間 Tab 左クリック：固定枠・視点調整不要。普段はバックグラウンド監視し、クリック時のみ VRChat を操作してすぐ戻ります。")
        self._log("ヒント：調理器具タグと 1/2/3 行にチェックを入れて「自動料理を開始」を押してください。")

    def _build_cooking_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        opts_box = QGroupBox("動作間隔・切り替え設定")
        opts = QFormLayout(opts_box)

        self.poll_spin = QDoubleSpinBox()
        self.poll_spin.setRange(0.5, 30.0)
        self.poll_spin.setSingleStep(0.5)
        self.poll_spin.setSuffix(" s")
        self.poll_spin.setValue(self.cfg.poll_interval_sec)
        self.poll_spin.valueChanged.connect(self._sync_settings)
        opts.addRow("スキャン間隔:", self.poll_spin)

        self.focus_wait_spin = QDoubleSpinBox()
        self.focus_wait_spin.setRange(0.05, 1.50)
        self.focus_wait_spin.setSingleStep(0.04)
        self.focus_wait_spin.setSuffix(" s")
        self.focus_wait_spin.setValue(0.32)
        opts.addRow("フォーカス切替待ち:", self.focus_wait_spin)

        self.tab_scan_chk = QCheckBox("現在のページに操作対象がないとき、チェックしたタブを自動巡回する")
        self.tab_scan_chk.setChecked(self.cfg.enable_tab_scan)
        self.tab_scan_chk.toggled.connect(self._sync_settings)
        opts.addRow("", self.tab_scan_chk)
        layout.addWidget(opts_box)

        tabs_box = QGroupBox("調理器具タグと作成する料理行（1 / 2 / 3、各1回ずつ）")
        grid = QGridLayout(tabs_box)
        enabled_map = {t.name: t.enabled for t in self.cfg.appliance_tabs}
        for row_i, name in enumerate(APPLIANCE_NAMES):
            chk = QCheckBox(name)
            chk.setChecked(enabled_map.get(name, name in ("Juicer", "Oven")))
            chk.toggled.connect(self._sync_enabled_tabs)
            self.tab_checkboxes[name] = chk
            grid.addWidget(chk, row_i, 0)

            selected_rows = set(self.cfg.tab_rows.get(name, [1]))
            self.tab_row_checks[name] = {}
            for slot_num in (1, 2, 3):
                rchk = QCheckBox(str(slot_num))
                rchk.setChecked(slot_num in selected_rows)
                rchk.toggled.connect(self._sync_enabled_tabs)
                self.tab_row_checks[name][slot_num] = rchk
                grid.addWidget(rchk, row_i, slot_num)
        layout.addWidget(tabs_box)

        note = QLabel("動作順序：\n1. 緑色の TAKE カードがある → 一括回収して検証\n2. 調理中数 >= チェックした料理合計数 → 静黙待機（ウィンドウ／タブ切替なし）\n3. 未満なら現在タブで未投入の 1/2/3 料理を1回ずつ作成し、なければ次のタブへ巡回")
        note.setWordWrap(True)
        note.setStyleSheet("color: #aab; font-size: 12px;")
        layout.addWidget(note)
        layout.addStretch(1)
        return page

    def _build_errands_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        e_box = QGroupBox("15分定期発注スケジュール")
        ef = QFormLayout(e_box)

        self.enable_errands_chk = QCheckBox("定期自動発注（Errands）を有効にする")
        self.enable_errands_chk.setChecked(self.cfg.enable_errands)
        self.enable_errands_chk.toggled.connect(self._sync_settings)
        ef.addRow("", self.enable_errands_chk)

        self.errands_interval_spin = QDoubleSpinBox()
        self.errands_interval_spin.setRange(1.0, 120.0)
        self.errands_interval_spin.setSingleStep(1.0)
        self.errands_interval_spin.setSuffix(" min")
        self.errands_interval_spin.setValue(self.cfg.errands_interval_min)
        self.errands_interval_spin.valueChanged.connect(self._sync_settings)
        ef.addRow("発注間隔:", self.errands_interval_spin)

        self.walk_to_combo = QComboBox()
        self.walk_back_combo = QComboBox()
        reload_btn = QPushButton("macro_app プリセット一覧を更新")
        reload_btn.clicked.connect(self._refresh_macro_combos)
        ef.addRow("発注パネルへ移動マクロ:", self.walk_to_combo)
        ef.addRow("料理パネルへ戻るマクロ:", self.walk_back_combo)
        ef.addRow("", reload_btn)
        layout.addWidget(e_box)

        rules_box = QGroupBox("お気に入り材料の発注数（上部5行）")
        rl = QVBoxLayout(rules_box)
        self.errands_table = QTableWidget(0, 4)
        self.errands_table.setHorizontalHeaderLabels(["有効", "行", "材料名", "1回の発注数"])
        eh = self.errands_table.horizontalHeader()
        if eh is not None:
            eh.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        rl.addWidget(self.errands_table, stretch=1)

        save_btn = QPushButton("表の変更を適用して保存")
        save_btn.clicked.connect(self._apply_errands_table)
        rl.addWidget(save_btn)
        layout.addWidget(rules_box, stretch=1)
        return page

    def _sync_enabled_tabs(self) -> None:
        for tab in self.cfg.appliance_tabs:
            if tab.name in self.tab_checkboxes:
                tab.enabled = self.tab_checkboxes[tab.name].isChecked()
        for name, row_map in self.tab_row_checks.items():
            self.cfg.tab_rows[name] = [n for n in (1, 2, 3) if row_map[n].isChecked()]
        save_cooking_config(self.cfg)

    def _enabled_tab_names(self) -> list[str]:
        return [name for name, chk in self.tab_checkboxes.items() if chk.isChecked()]

    def _target_dish_count(self) -> int:
        return sum(len(self._selected_rows_for_tab(name)) for name in self._enabled_tab_names())

    def _selected_rows_for_tab(self, tab_name: str) -> list[int]:
        row_map = self.tab_row_checks.get(tab_name)
        if not row_map:
            return [1]
        return [n for n in (1, 2, 3) if row_map[n].isChecked()]

    def _pending_rows_for_tab(self, tab_name: str) -> list[int]:
        dispatched_set = set(self._dispatched)
        return [r for r in self._selected_rows_for_tab(tab_name) if (tab_name, r) not in dispatched_set]

    def _trim_dispatched(self, active_cooking_count: int) -> None:
        # Remove oldest dispatched entries whenever fewer dishes are actively cooking.
        while len(self._dispatched) > max(0, active_cooking_count):
            self._dispatched.pop(0)

    def _sync_settings(self) -> None:
        self.cfg.poll_interval_sec = self.poll_spin.value()
        self.cfg.enable_tab_scan = self.tab_scan_chk.isChecked()
        self.cfg.enable_errands = self.enable_errands_chk.isChecked()
        self.cfg.errands_interval_min = self.errands_interval_spin.value()
        save_cooking_config(self.cfg)

    def _refresh_macro_combos(self) -> None:
        self.presets = list_presets()
        for combo in (self.walk_to_combo, self.walk_back_combo):
            prev = combo.currentText()
            combo.clear()
            combo.addItem("（移動マクロなし／現在このパネルの前）", -1)
            for idx, preset in enumerate(self.presets):
                combo.addItem(preset.name, idx)
            p_idx = combo.findText(prev)
            if p_idx >= 0:
                combo.setCurrentIndex(p_idx)

    def _populate_errands_rules_table(self) -> None:
        self.errands_table.setRowCount(len(self.cfg.errands_rules))
        for row, rule in enumerate(self.cfg.errands_rules):
            chk = QTableWidgetItem()
            chk.setCheckState(Qt.CheckState.Checked if rule.enabled else Qt.CheckState.Unchecked)
            self.errands_table.setItem(row, 0, chk)
            self.errands_table.setItem(row, 1, QTableWidgetItem(f"行 {rule.row_index + 1}"))
            self.errands_table.setItem(row, 2, QTableWidgetItem(rule.item_name))
            self.errands_table.setItem(row, 3, QTableWidgetItem(str(rule.max_orders_per_cycle)))

    def _apply_errands_table(self) -> None:
        for row, rule in enumerate(self.cfg.errands_rules):
            chk = self.errands_table.item(row, 0)
            name_item = self.errands_table.item(row, 2)
            cnt_item = self.errands_table.item(row, 3)
            if chk is not None:
                rule.enabled = chk.checkState() == Qt.CheckState.Checked
            if name_item is not None:
                rule.item_name = name_item.text().strip()
            if cnt_item is not None:
                try:
                    rule.max_orders_per_cycle = max(1, min(15, int(cnt_item.text().strip())))
                except ValueError:
                    pass
        save_cooking_config(self.cfg)
        self._log("発注設定を保存しました。")

    def _make_clicker(self) -> PanelClicker:
        return PanelClicker(
            self.osc,
            click_mode="tab_mouse",
            restore_focus=self.restore_focus_chk.isChecked(),
            focus_wait_sec=self.focus_wait_spin.value(),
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
        if self.running and self.phase == "ordering" and msg in ("発注完了", "発注確認完了", "キャプチャ失敗"):
            if not self._start_walk_macro(self.walk_back_combo, "walk_to_cooking"):
                self.phase = "cooking"
                self.status_label.setText("実行中（バックグラウンド監視）")
        elif self.running and self.phase == "cooking":
            self.status_label.setText("実行中（バックグラウンド監視）")
        elif not self.running:
            self.status_label.setText("待機")

    def _test_click_first_detected(self) -> None:
        if not self.selected_hwnd:
            self._log("先に VRChat ウィンドウを選択してください。")
            return
        d = self.last_cook_det
        target: DetectedTarget | None = None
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
        if self.running:
            self.running = False
            self.stop_event.set()
            if self.runner and self.runner.is_running:
                self.runner.stop()
            self.osc.reset_all()
            self.phase = "cooking"
            self._dispatched.clear()
            self.toggle_btn.setText("自動料理を開始")
            self.status_label.setText("停止しました")
            self._log("自動料理を停止しました。")
            return
        if not self.selected_hwnd:
            self._log("先に VRChat ウィンドウを選択してください。")
            return
        self.running = True
        self.stop_event.clear()
        self.phase = "cooking"
        self._dispatched.clear()
        self.next_errands_at = time.monotonic() + self.cfg.errands_interval_min * 60.0
        self.toggle_btn.setText("自動料理を停止")
        self.status_label.setText("実行中（バックグラウンド監視）")
        self._log("自動料理の監視を開始しました。")

    def _trigger_errands_now(self) -> None:
        if not self.selected_hwnd:
            self._log("先に VRChat ウィンドウを選択してください。")
            return
        self.next_errands_at = time.monotonic()
        if not self.running:
            self._run_in_worker("発注を1回実行中...", self._execute_errands_job)
        else:
            self._log("発注サイクルを即時実行予約しました。")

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
        if not self.running:
            return
        self._log(f"移動マクロ完了: {reason}")
        if self.phase == "walk_to_errands":
            self.phase = "ordering"
        elif self.phase == "walk_to_cooking":
            self.phase = "cooking"
            self.status_label.setText("実行中（バックグラウンド監視）")

    def _update_stats(self) -> None:
        remain = max(0, int(self.next_errands_at - time.monotonic()))
        mm, ss = divmod(remain, 60)
        self.stats_label.setText(f"Take: {self.take_count} | Cook: {self.cook_count} | Order: {self.order_count} | 次回発注: {mm:02d}:{ss:02d}")

    def _execute_errands_job(self) -> str:
        frame = self._capture_latest()
        if frame is None:
            return "キャプチャ失敗"
        det = detect_errands_panel(frame)
        if det.panel is None:
            self.logSignal.emit("現在の画面に Errands 発注パネルが見つかりません。")
            return "発注確認完了"
        empty_before = det.empty_count
        self.logSignal.emit(f"発注確認: 空き枠 {empty_before}/{len(det.slots)}")
        if empty_before <= 0:
            return "発注確認完了"

        points: list[tuple[float, float]] = []
        remaining = empty_before
        for rule in self.cfg.errands_rules:
            if not rule.enabled or remaining <= 0:
                continue
            if 0 <= rule.row_index < len(det.order_buttons):
                btn = det.order_buttons[rule.row_index]
                qty = min(remaining, rule.max_orders_per_cycle)
                points.extend([(btn.click_x, btn.click_y)] * qty)
                remaining -= qty
                self.logSignal.emit(f"発注予定: {rule.item_name} x{qty}")

        if points:
            self._make_clicker().click_points(self.selected_hwnd, points, gap_sec=self.cfg.click_gap_sec)
            if self.stop_event.wait(0.45):
                return "発注完了"
            after = self._capture_latest()
            if after is not None:
                ad = detect_errands_panel(after)
                if ad.panel is not None:
                    delta = max(0, empty_before - ad.empty_count)
                    self.order_count += delta
                    self.statsSignal.emit()
                    self.logSignal.emit(f"発注検証: 実際に増えた注文数 {delta}/{len(points)}")
        return "発注完了"

    def _execute_cooking_step_job(self) -> str:
        frame = self._capture_latest()
        if frame is None:
            return "キャプチャ失敗"
        det = detect_cooking_panel(frame)
        if det.panel is None:
            self.logSignal.emit("料理パネルが見つかりません。パネルの方を向いてください。")
            return "no_panel"

        clicker = self._make_clicker()

        # 1. Batch-click all visible green Take cards in one quick burst, then verify.
        if det.take_buttons:
            before_cnt = len(det.take_buttons)
            pts = [(tb.click_x, tb.click_y) for tb in det.take_buttons]
            clicker.click_points(self.selected_hwnd, pts, gap_sec=0.45)
            if self.stop_event.wait(self.cfg.post_take_wait_sec):
                return "停止しました"
            after = self._capture_latest()
            if after is not None:
                ad = detect_cooking_panel(after)
                if ad.panel is not None:
                    delta = max(0, before_cnt - len(ad.take_buttons))
                    if delta > 0:
                        self.take_count += delta
                        # Release oldest dispatched slots so finished dishes can be re-cooked.
                        for _ in range(delta):
                            if self._dispatched:
                                self._dispatched.pop(0)
                        self._trim_dispatched(len(ad.cooking_bars))
                        self.statsSignal.emit()
                        self.logSignal.emit(f"Take 回収確認 x{delta}（残り {len(ad.take_buttons)}）")
                    else:
                        self.logSignal.emit(f"警告: Take クリック後も緑カードが残っています | {clicker.last_diag}")
            return "take"

        # Keep dispatched list synced with how many dishes are actually cooking right now.
        self._trim_dispatched(len(det.cooking_bars))

        # 2. If active cooking dishes already satisfy the configured count, stay silent.
        target_count = self._target_dish_count()
        if target_count <= 0 or len(det.cooking_bars) >= target_count:
            return "full"

        # 3. Check pending (not yet dispatched this round) rows (1, 2, 3) on the active tab.
        cur_tab_name = det.active_tabs[0].label if det.active_tabs else ""
        if cur_tab_name:
            pending_rows = self._pending_rows_for_tab(cur_tab_name)
            enabled_tabs_set = set(self._enabled_tab_names())
            if cur_tab_name in enabled_tabs_set and pending_rows:
                for row_num in pending_rows:
                    entry = det.cook_row_targets.get(row_num)
                    if entry is None:
                        continue
                    target, craftable = entry
                    if not craftable:
                        continue
                    before_cook_bars = len(det.cooking_bars)
                    clicker.click_point(self.selected_hwnd, target.click_x, target.click_y)
                    if self.stop_event.wait(self.cfg.post_cook_wait_sec):
                        return "停止しました"
                    after = self._capture_latest()
                    if after is not None:
                        ad = detect_cooking_panel(after)
                        if ad.panel is not None:
                            after_entry = ad.cook_row_targets.get(row_num)
                            after_craftable = after_entry[1] if after_entry is not None else craftable
                            if len(ad.cooking_bars) > before_cook_bars or not after_craftable:
                                self.cook_count += 1
                                self._dispatched.append((cur_tab_name, row_num))
                                self.statsSignal.emit()
                                queued = ", ".join(f"{t}#{r}" for t, r in self._dispatched)
                                self.logSignal.emit(
                                    f"調理開始を確認: {cur_tab_name} {row_num}行目（投入済み: {queued}）| {clicker.last_diag}"
                                )
                            else:
                                self.logSignal.emit(f"警告: {cur_tab_name} {row_num}行目をクリック後も変化がありません | {clicker.last_diag}")
                    return "cook"

        # 4. Rotate only to enabled tabs that still have pending (un-dispatched) dishes.
        enabled_tabs = self._enabled_tab_names()
        if self.cfg.enable_tab_scan and enabled_tabs:
            cur_names = {t.label for t in det.active_tabs}
            pending_tabs = [name for name in enabled_tabs if self._pending_rows_for_tab(name)]
            if not pending_tabs:
                return "full"
            target_name = pending_tabs[self.tab_cycle_idx % len(pending_tabs)]
            self.tab_cycle_idx = (self.tab_cycle_idx + 1) % len(pending_tabs)
            if target_name not in cur_names and target_name in det.tab_targets:
                tt = det.tab_targets[target_name]
                clicker.click_point(self.selected_hwnd, tt.click_x, tt.click_y)
                if self.stop_event.wait(self.cfg.tab_switch_wait_sec):
                    return "停止しました"
                self.logSignal.emit(f"調理器具タブを切替 -> {target_name}")
                return "tab"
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
        self.preview.update_frame(
            frame,
            self.last_cook_det,
            self.last_err_det,
            enabled_tabs=set(self._enabled_tab_names()),
        )
        self._update_stats()

        d = self.last_cook_det
        target_count = self._target_dish_count()
        if self.tabs.currentIndex() == 0:
            if d.panel is None:
                self.detect_summary_label.setText("料理パネル未検出")
            else:
                tabs_str = ",".join(t.label for t in d.active_tabs) or "-"
                self.detect_summary_label.setText(
                    f"現在のタブ: {tabs_str} | 回収TAKE: {len(d.take_buttons)} | 調理中: {len(d.cooking_bars)}/{target_count} | 作成可COOK: {len(d.cook_buttons)}"
                )
        else:
            e = self.last_err_det
            if e.panel is None:
                self.detect_summary_label.setText("Errands 発注パネル未検出")
            else:
                self.detect_summary_label.setText(f"空き注文枠: {e.empty_count}/{len(e.slots)}")

        if not self.running or self.busy:
            return
        if self.phase in ("walk_to_errands", "walk_to_cooking"):
            return

        now = time.monotonic()
        if self.phase == "ordering":
            self.next_errands_at = now + self.cfg.errands_interval_min * 60.0
            self._run_in_worker("発注を実行中...", self._execute_errands_job)
            return

        if self.cfg.enable_errands and now >= self.next_errands_at:
            self.status_label.setText("発注サイクルを実行中...")
            if self._start_walk_macro(self.walk_to_combo, "walk_to_errands"):
                return
            self.phase = "ordering"
            return

        if now - self.last_action_at < self.cfg.poll_interval_sec:
            return

        # Stay completely in the background when nothing is ready and all target dishes are already cooking.
        if d.panel is not None and not d.take_buttons and (target_count <= 0 or len(d.cooking_bars) >= target_count):
            self.last_action_at = now
            if target_count > 0:
                self.status_label.setText(f"満枠調理中 ({len(d.cooking_bars)}/{target_count})、静黙監視中")
            else:
                self.status_label.setText("作成する料理行が未選択です（静黙監視中）")
            return

        self._run_in_worker("クリック操作中...", self._execute_cooking_step_job)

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
