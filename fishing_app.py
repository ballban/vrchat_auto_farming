"""Step 2: Background Auto-Fishing MVP for VRChat Pokopoko Farm (PyQt6).

Features:
- Captures the VRChat window in the background via PrintWindow (PW_RENDERFULLCONTENT).
- Drag directly on the preview image to select the bobber/water ROI.
- Real-time EMA-diff score waveform + threshold slider for effortless calibration.
- Dry-run mode (detect only, do not send OSC) for safe tuning.
- State machine: IDLE -> CASTING -> SETTLING -> WAITING_BITE -> REELING -> COOLDOWN.
- Sends /input/UseRight via VRChatOSCClient (verified working in Step 1).
- Auto-saves ROI and timing settings to fishing_config.json.
"""

from __future__ import annotations

import json
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QPoint, QRect, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPaintEvent, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from detector import BiteDetector, crop_roi_normalized
from osc_client import VRChatOSCClient
from window_capture import (
    WindowInfo,
    capture_window_rgb,
    is_frame_mostly_black,
    list_capturable_windows,
)

CONFIG_PATH = Path(__file__).with_name("fishing_config.json")


class FishingState(str, Enum):
    IDLE = "待機"
    CASTING = "キャスト中"
    SETTLING = "水面安定待ち"
    WAITING_BITE = "アタリ待機中"
    REELING = "巻き上げ中"
    COOLDOWN = "クールダウン"


@dataclass
class FishingConfig:
    osc_host: str = "127.0.0.1"
    osc_port: int = 9000
    osc_action: str = "UseRight"
    hold_sec: float = 0.15
    settle_sec: float = 2.0
    cooldown_sec: float = 2.5
    timeout_sec: float = 45.0
    threshold: float = 18.0
    confirm_frames: int = 2
    capture_fps: int = 12
    roi_norm: list[float] | None = None

    def get_roi_tuple(self) -> tuple[float, float, float, float]:
        if self.roi_norm and len(self.roi_norm) == 4:
            x, y, w, h = (float(v) for v in self.roi_norm)
            if w > 0.01 and h > 0.01:
                return (
                    max(0.0, min(0.99, x)),
                    max(0.0, min(0.99, y)),
                    max(0.01, min(1.0, w)),
                    max(0.01, min(1.0, h)),
                )
        return (0.35, 0.35, 0.30, 0.30)


def load_config() -> FishingConfig:
    if not CONFIG_PATH.exists():
        return FishingConfig()
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        valid_fields = FishingConfig.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return FishingConfig(**filtered)
    except Exception:  # noqa: BLE001
        return FishingConfig()


def save_config(cfg: FishingConfig) -> None:
    try:
        CONFIG_PATH.write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


class ROIPreviewWidget(QWidget):
    """Displays the captured window and lets the user drag-select a normalized ROI box."""

    roiChanged = pyqtSignal(tuple)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(640, 360)
        self.setMouseTracking(False)
        self._image: QImage | None = None
        self._draw_rect = QRect()
        self._roi_norm: tuple[float, float, float, float] = (0.35, 0.35, 0.30, 0.30)
        self._dragging = False
        self._drag_start = QPoint()
        self._drag_end = QPoint()
        self._is_spike = False
        self._placeholder = "画面未取得：VRChat ウィンドウを選択してください（最小化不可）"

    def set_roi(self, roi_norm: tuple[float, float, float, float]) -> None:
        self._roi_norm = roi_norm
        self.update()

    def set_placeholder(self, text: str) -> None:
        self._image = None
        self._placeholder = text
        self.update()

    def set_frame(self, rgb: np.ndarray, is_spike: bool = False) -> None:
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        # Keep a copy so QImage never reads freed NumPy memory.
        self._image = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
        self._is_spike = is_spike
        self.update()

    def _compute_image_rect(self) -> QRect:
        if self._image is None or self._image.isNull():
            return QRect()
        scaled = self._image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        return QRect(x, y, scaled.width(), scaled.height())

    def _point_to_norm(self, pt: QPoint) -> tuple[float, float]:
        r = self._draw_rect
        if r.width() <= 0 or r.height() <= 0:
            return (0.0, 0.0)
        nx = (pt.x() - r.x()) / r.width()
        ny = (pt.y() - r.y()) / r.height()
        return (max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny)))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self._draw_rect.isEmpty():
            self._dragging = True
            self._drag_start = event.position().toPoint()
            self._drag_end = self._drag_start
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            self._drag_end = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self._drag_end = event.position().toPoint()
            x1, y1 = self._point_to_norm(self._drag_start)
            x2, y2 = self._point_to_norm(self._drag_end)
            left, right = min(x1, x2), max(x1, x2)
            top, bottom = min(y1, y2), max(y1, y2)
            if right - left >= 0.015 and bottom - top >= 0.015:
                self._roi_norm = (left, top, right - left, bottom - top)
                self.roiChanged.emit(self._roi_norm)
            self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(24, 26, 32))

        if self._image is None or self._image.isNull():
            painter.setPen(QColor(180, 185, 195))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._placeholder)
            return

        self._draw_rect = self._compute_image_rect()
        painter.drawImage(self._draw_rect, self._image)

        if self._dragging:
            sel = QRect(self._drag_start, self._drag_end).normalized()
            painter.setPen(QPen(QColor(255, 220, 80), 2, Qt.PenStyle.DashLine))
            painter.drawRect(sel)
        else:
            nx, ny, nw, nh = self._roi_norm
            rx = int(self._draw_rect.x() + nx * self._draw_rect.width())
            ry = int(self._draw_rect.y() + ny * self._draw_rect.height())
            rw = max(2, int(nw * self._draw_rect.width()))
            rh = max(2, int(nh * self._draw_rect.height()))
            color = QColor(255, 80, 80) if self._is_spike else QColor(64, 224, 140)
            painter.setPen(QPen(color, 2))
            painter.drawRect(rx, ry, rw, rh)
            painter.fillRect(rx, ry, rw, rh, QColor(color.red(), color.green(), color.blue(), 32))


class ScoreChartWidget(QWidget):
    """Live sparkline showing recent bite-detection scores vs. current threshold."""

    def __init__(self, max_points: int = 180, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(96)
        self.setMaximumHeight(120)
        self._scores: deque[float] = deque(maxlen=max_points)
        self._threshold = 18.0

    def push(self, score: float, threshold: float) -> None:
        self._scores.append(score)
        self._threshold = threshold
        self.update()

    def clear(self) -> None:
        self._scores.clear()
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(20, 22, 27))
        w, h = self.width(), self.height()
        pad = 6

        peak = max(self._threshold * 1.6, max(self._scores, default=0.0) * 1.15, 10.0)

        def y_of(val: float) -> int:
            ratio = max(0.0, min(1.0, val / peak))
            return int(h - pad - ratio * (h - 2 * pad))

        # Threshold line
        ty = y_of(self._threshold)
        p.setPen(QPen(QColor(255, 120, 80), 1, Qt.PenStyle.DashLine))
        p.drawLine(0, ty, w, ty)

        # Waveform bars/line
        if len(self._scores) >= 2:
            n = self._scores.maxlen or len(self._scores)
            step_x = (w - 2 * pad) / max(1, n - 1)
            start_idx = n - len(self._scores)
            prev_pt = None
            for i, val in enumerate(self._scores):
                x = int(pad + (start_idx + i) * step_x)
                y = y_of(val)
                if prev_pt is not None:
                    color = QColor(255, 80, 80) if val >= self._threshold else QColor(80, 205, 145)
                    p.setPen(QPen(color, 2))
                    p.drawLine(prev_pt[0], prev_pt[1], x, y)
                prev_pt = (x, y)

        p.setPen(QColor(200, 205, 215))
        latest = self._scores[-1] if self._scores else 0.0
        p.drawText(8, 16, f"現在の変動: {latest:.1f}   しきい値: {self._threshold:.1f}   上限: {peak:.0f}")


class AutoFishingWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("VRChat ぽこぽこファーム バックグラウンド自動釣り")
        self.resize(1060, 680)

        self.cfg = load_config()
        self.osc = VRChatOSCClient(self.cfg.osc_host, self.cfg.osc_port)
        self.detector = BiteDetector(
            threshold=self.cfg.threshold,
            confirm_frames=self.cfg.confirm_frames,
        )

        self.windows: list[WindowInfo] = []
        self.selected_hwnd: int = 0
        self.running = False
        self.state = FishingState.IDLE
        self.state_entered_at = time.monotonic()
        self.catch_count = 0
        self.timeout_count = 0
        self._black_frame_warned = False
        self._last_error: str | None = None

        self._build_ui()
        self._refresh_windows()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self._apply_fps()
        self.timer.start()

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QHBoxLayout(root)

        # Left panel: preview + waveform + log
        left_col = QVBoxLayout()
        main_layout.addLayout(left_col, stretch=3)

        top_bar = QHBoxLayout()
        top_bar.addWidget(QLabel("対象ウィンドウ:"))
        self.win_combo = QComboBox()
        self.win_combo.currentIndexChanged.connect(self._on_window_selected)
        top_bar.addWidget(self.win_combo, stretch=1)

        self.refresh_btn = QPushButton("ウィンドウ更新")
        self.refresh_btn.clicked.connect(self._refresh_windows)
        top_bar.addWidget(self.refresh_btn)
        left_col.addLayout(top_bar)

        tip = QLabel("ヒント：下の画面上で左ドラッグして「ウキ / 水しぶき / ヒット表示」の領域を囲みます（他の裏に隠してOK、最小化不可）")
        tip.setStyleSheet("color: #aab; font-size: 12px;")
        left_col.addWidget(tip)

        self.preview = ROIPreviewWidget()
        self.preview.set_roi(self.cfg.get_roi_tuple())
        self.preview.roiChanged.connect(self._on_roi_changed)
        left_col.addWidget(self.preview, stretch=1)

        self.chart = ScoreChartWidget()
        left_col.addWidget(self.chart)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(125)
        left_col.addWidget(self.log_box)

        # Right panel: controls & settings
        right_col = QVBoxLayout()
        main_layout.addLayout(right_col, stretch=1)

        status_box = QGroupBox("動作状態")
        status_layout = QFormLayout(status_box)
        self.state_label = QLabel(self.state.value)
        self.state_label.setStyleSheet("font-weight: bold; font-size: 15px; color: #5ce0a8;")
        self.stats_label = QLabel("巻き上げ: 0 回 | タイムアウト: 0 回")
        status_layout.addRow("現在の状態:", self.state_label)
        status_layout.addRow("統計:", self.stats_label)
        right_col.addWidget(status_box)

        detect_box = QGroupBox("検知パラメータ")
        detect_form = QFormLayout(detect_box)

        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(1.0, 255.0)
        self.threshold_spin.setSingleStep(1.0)
        self.threshold_spin.setValue(self.cfg.threshold)
        self.threshold_spin.valueChanged.connect(self._sync_config)
        detect_form.addRow("しきい値:", self.threshold_spin)

        self.confirm_spin = QSpinBox()
        self.confirm_spin.setRange(1, 10)
        self.confirm_spin.setValue(self.cfg.confirm_frames)
        self.confirm_spin.valueChanged.connect(self._sync_config)
        detect_form.addRow("連続確認フレーム:", self.confirm_spin)

        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(2, 30)
        self.fps_spin.setValue(self.cfg.capture_fps)
        self.fps_spin.valueChanged.connect(self._sync_config)
        detect_form.addRow("検知 FPS:", self.fps_spin)

        self.dry_run_chk = QCheckBox("検出のみ（巻き上げなし・調整モード）")
        self.dry_run_chk.setChecked(True)
        detect_form.addRow("", self.dry_run_chk)

        self.reset_base_btn = QPushButton("水面ベースラインをリセット")
        self.reset_base_btn.clicked.connect(self._reset_baseline)
        detect_form.addRow("", self.reset_base_btn)
        right_col.addWidget(detect_box)

        timing_box = QGroupBox("OSC とタイミング")
        timing_form = QFormLayout(timing_box)

        self.hold_spin = QDoubleSpinBox()
        self.hold_spin.setRange(0.05, 1.0)
        self.hold_spin.setSingleStep(0.05)
        self.hold_spin.setSuffix(" s")
        self.hold_spin.setValue(self.cfg.hold_sec)
        self.hold_spin.valueChanged.connect(self._sync_config)
        timing_form.addRow("UseRight 押し時間:", self.hold_spin)

        self.settle_spin = QDoubleSpinBox()
        self.settle_spin.setRange(0.5, 10.0)
        self.settle_spin.setSingleStep(0.5)
        self.settle_spin.setSuffix(" s")
        self.settle_spin.setValue(self.cfg.settle_sec)
        self.settle_spin.valueChanged.connect(self._sync_config)
        timing_form.addRow("キャスト後安定待ち:", self.settle_spin)

        self.cooldown_spin = QDoubleSpinBox()
        self.cooldown_spin.setRange(0.5, 15.0)
        self.cooldown_spin.setSingleStep(0.5)
        self.cooldown_spin.setSuffix(" s")
        self.cooldown_spin.setValue(self.cfg.cooldown_sec)
        self.cooldown_spin.valueChanged.connect(self._sync_config)
        timing_form.addRow("巻き上げ後待機:", self.cooldown_spin)

        self.timeout_spin = QDoubleSpinBox()
        self.timeout_spin.setRange(5.0, 180.0)
        self.timeout_spin.setSingleStep(5.0)
        self.timeout_spin.setSuffix(" s")
        self.timeout_spin.setValue(self.cfg.timeout_sec)
        self.timeout_spin.valueChanged.connect(self._sync_config)
        timing_form.addRow("タイムアウト再キャスト:", self.timeout_spin)

        right_col.addWidget(timing_box)

        self.auto_cast_chk = QCheckBox("開始時に自動で1回キャストする")
        self.auto_cast_chk.setChecked(True)
        right_col.addWidget(self.auto_cast_chk)

        self.toggle_btn = QPushButton("自動釣りを開始")
        self.toggle_btn.setMinimumHeight(42)
        self.toggle_btn.setStyleSheet("font-weight: bold; font-size: 14px;")
        self.toggle_btn.clicked.connect(self._toggle_running)
        right_col.addWidget(self.toggle_btn)

        self.test_osc_btn = QPushButton("UseRight を手動送信")
        self.test_osc_btn.clicked.connect(self._manual_use_right)
        right_col.addWidget(self.test_osc_btn)

        right_col.addStretch(1)

        self._log(f"OSC 送信先: {self.cfg.osc_host}:{self.cfg.osc_port} /input/{self.cfg.osc_action}")
        self._log("既定で「検出のみ」が有効です。まずウキを囲んでヒット時のピーク値を確認し、しきい値を合わせてからチェックを外してください。")

    def _log(self, msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.log_box.appendPlainText(f"[{stamp}] {msg}")

    def _refresh_windows(self) -> None:
        prev_hwnd = self.selected_hwnd
        self.windows = list_capturable_windows()
        self.win_combo.blockSignals(True)
        self.win_combo.clear()
        select_idx = 0
        for idx, info in enumerate(self.windows):
            self.win_combo.addItem(info.label(), info.hwnd)
            if info.hwnd == prev_hwnd:
                select_idx = idx
        self.win_combo.blockSignals(False)

        if self.windows:
            self.win_combo.setCurrentIndex(select_idx)
            self.selected_hwnd = self.windows[select_idx].hwnd
            self._black_frame_warned = False
            self._last_error = None
            self._log(f"ウィンドウを選択しました: {self.windows[select_idx].label()}")
        else:
            self.selected_hwnd = 0
            self.preview.set_placeholder("利用可能なウィンドウがありません。VRChat 起動後に「ウィンドウ更新」を押してください")

    def _on_window_selected(self, idx: int) -> None:
        if 0 <= idx < len(self.windows):
            self.selected_hwnd = self.windows[idx].hwnd
            self._black_frame_warned = False
            self._last_error = None
            self.detector.reset()
            self.chart.clear()

    def _on_roi_changed(self, roi_norm: tuple[float, float, float, float]) -> None:
        self.cfg.roi_norm = [round(v, 4) for v in roi_norm]
        self.detector.reset()
        self.chart.clear()
        save_config(self.cfg)
        self._log(f"ROI を更新しました: x={roi_norm[0]:.2f}, y={roi_norm[1]:.2f}, w={roi_norm[2]:.2f}, h={roi_norm[3]:.2f}")

    def _sync_config(self) -> None:
        self.cfg.threshold = self.threshold_spin.value()
        self.cfg.confirm_frames = self.confirm_spin.value()
        self.cfg.capture_fps = self.fps_spin.value()
        self.cfg.hold_sec = self.hold_spin.value()
        self.cfg.settle_sec = self.settle_spin.value()
        self.cfg.cooldown_sec = self.cooldown_spin.value()
        self.cfg.timeout_sec = self.timeout_spin.value()

        self.detector.threshold = self.cfg.threshold
        self.detector.confirm_frames = self.cfg.confirm_frames
        self._apply_fps()
        save_config(self.cfg)

    def _apply_fps(self) -> None:
        interval_ms = max(33, int(round(1000 / max(1, self.cfg.capture_fps))))
        self.timer.setInterval(interval_ms)

    def _reset_baseline(self) -> None:
        self.detector.reset()
        self.chart.clear()
        self._log("水面ベースラインをリセットしました。")

    def _manual_use_right(self) -> None:
        self._send_use_right()
        self._log(f"/input/{self.cfg.osc_action} を手動送信しました (押し時間 {self.cfg.hold_sec:.2f}s)")

    def _send_use_right(self) -> None:
        self.osc.tap_button(self.cfg.osc_action, hold_sec=self.cfg.hold_sec)

    def _set_state(self, new_state: FishingState) -> None:
        self.state = new_state
        self.state_entered_at = time.monotonic()
        self.state_label.setText(new_state.value)
        if new_state == FishingState.IDLE:
            self.state_label.setStyleSheet("font-weight: bold; font-size: 15px; color: #aab;")
        elif new_state == FishingState.WAITING_BITE:
            self.state_label.setStyleSheet("font-weight: bold; font-size: 15px; color: #5ce0a8;")
        else:
            self.state_label.setStyleSheet("font-weight: bold; font-size: 15px; color: #f5b951;")

    def _toggle_running(self) -> None:
        if self.running:
            self.running = False
            self.osc.reset_all()
            self._set_state(FishingState.IDLE)
            self.toggle_btn.setText("自動釣りを開始")
            self._log("停止しました。")
            return

        if not self.selected_hwnd:
            self._log("先に VRChat ウィンドウを選択してください。")
            return

        self.running = True
        self.detector.reset()
        self.toggle_btn.setText("自動釣りを停止")
        if self.dry_run_chk.isChecked():
            self._set_state(FishingState.WAITING_BITE)
            self._log("【検出のみ】モードを開始しました。ROI 変動を監視しています。")
        elif self.auto_cast_chk.isChecked():
            self._set_state(FishingState.CASTING)
            self._log("自動釣りを開始しました：キャスト準備中。")
        else:
            self._set_state(FishingState.WAITING_BITE)
            self._log("自動釣りを開始しました：現在のアタリを待機します。")

    def _update_stats(self) -> None:
        self.stats_label.setText(f"巻き上げ: {self.catch_count} 回 | タイムアウト: {self.timeout_count} 回")

    def _tick(self) -> None:
        if not self.selected_hwnd:
            return

        frame, err = capture_window_rgb(self.selected_hwnd)
        if err is not None or frame is None:
            if err != self._last_error:
                self._last_error = err
                self.preview.set_placeholder(err or "キャプチャ失敗")
                self._log(err or "キャプチャ失敗")
            return

        self._last_error = None
        if not self._black_frame_warned and is_frame_mostly_black(frame):
            self._black_frame_warned = True
            self._log("警告：真っ黒な画面を取得しました。VRChat が排他フルスクリーンの場合はボーダレスウィンドウモードに変更してください。")

        roi_norm = self.cfg.get_roi_tuple()
        roi_rgb = crop_roi_normalized(frame, roi_norm)

        now = time.monotonic()
        elapsed = now - self.state_entered_at
        warmup = self.running and self.state in (FishingState.CASTING, FishingState.SETTLING, FishingState.REELING, FishingState.COOLDOWN)
        sample = self.detector.update(roi_rgb, warmup_only=warmup)

        self.preview.set_frame(frame, is_spike=sample.is_spike)
        self.chart.push(sample.score, self.cfg.threshold)

        if not self.running:
            return

        dry_run = self.dry_run_chk.isChecked()
        if dry_run:
            if sample.triggered:
                self._log(f"[調整検出] ヒット検知！変動={sample.score:.1f} (mean={sample.mean_diff:.1f}, p95={sample.p95_diff:.1f})")
                # Brief cooldown before logging again during the same splash.
                self.detector.reset()
                self._set_state(FishingState.SETTLING)
            elif self.state == FishingState.SETTLING and elapsed >= 1.5:
                self._set_state(FishingState.WAITING_BITE)
            return

        # Full automatic state machine
        if self.state == FishingState.CASTING:
            self._send_use_right()
            self.detector.reset()
            self._set_state(FishingState.SETTLING)
            self._log("キャストしました。水面の安定を待っています...")
        elif self.state == FishingState.SETTLING:
            if elapsed >= self.cfg.settle_sec:
                self._set_state(FishingState.WAITING_BITE)
                self._log("アタリの監視を開始します...")
        elif self.state == FishingState.WAITING_BITE:
            if sample.triggered:
                self._set_state(FishingState.REELING)
                self._send_use_right()
                self.catch_count += 1
                self._update_stats()
                self.detector.reset()
                self._log(f"ヒット検知（変動 {sample.score:.1f}）！巻き上げました #{self.catch_count}")
                self._set_state(FishingState.COOLDOWN)
            elif elapsed >= self.cfg.timeout_sec:
                self._send_use_right()
                self.timeout_count += 1
                self._update_stats()
                self.detector.reset()
                self._log(f"{self.cfg.timeout_sec:.0f}s 以上アタリがなかったため、巻き上げて再キャストします。")
                self._set_state(FishingState.COOLDOWN)
        elif self.state == FishingState.COOLDOWN:
            if elapsed >= self.cfg.cooldown_sec:
                self._set_state(FishingState.CASTING)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.running = False
        self.timer.stop()
        self.osc.close()
        save_config(self.cfg)
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    win = AutoFishingWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
