"""PyQt6 GUI for building, testing, and looping VRChat OSC action sequences.

Reusable for both stationary Pokopoko Farm routines (planting/watering/harvesting
within camera reach) and repetitive cooking interactions. Runs completely in the
background via VRChat's official OSC input interface.
"""

from __future__ import annotations

import sys
import time

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from macro_engine import (
    AXIS_TARGETS,
    BUTTON_TARGETS,
    MacroPreset,
    MacroRunner,
    MacroStep,
    delete_preset_file,
    list_presets,
    save_preset,
)

KIND_LABELS = {
    "button": "按键 (button)",
    "axis": "轴 (axis)",
    "wait": "等待 (wait)",
}


class MacroWindow(QMainWindow):
    progressSignal = pyqtSignal(int, int, str)
    logSignal = pyqtSignal(str)
    finishedSignal = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("VRChat ぽこぽこファーム OSC 动作序列器（种田 / 料理）")
        self.resize(1020, 680)

        self.presets: list[MacroPreset] = list_presets()
        self.current_preset: MacroPreset = self.presets[0]
        self.runner: MacroRunner | None = None

        self.progressSignal.connect(self._on_progress)
        self.logSignal.connect(self._log)
        self.finishedSignal.connect(self._on_finished)

        self._build_ui()
        self._populate_preset_combo()
        self._load_preset_into_ui(self.current_preset)
        self._log("提示：点击某一步后再点「单步测试」，可在站位处精确微调转向时长。")

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)

        # Top preset bar
        preset_bar = QHBoxLayout()
        preset_bar.addWidget(QLabel("预设:"))
        self.preset_combo = QComboBox()
        self.preset_combo.currentIndexChanged.connect(self._on_preset_selected)
        preset_bar.addWidget(self.preset_combo, stretch=1)

        self.new_preset_btn = QPushButton("新建")
        self.new_preset_btn.clicked.connect(self._new_preset)
        preset_bar.addWidget(self.new_preset_btn)

        self.save_preset_btn = QPushButton("保存预设")
        self.save_preset_btn.clicked.connect(self._save_current_preset)
        preset_bar.addWidget(self.save_preset_btn)

        self.save_as_btn = QPushButton("另存为")
        self.save_as_btn.clicked.connect(self._save_preset_as)
        preset_bar.addWidget(self.save_as_btn)

        self.del_preset_btn = QPushButton("删除")
        self.del_preset_btn.clicked.connect(self._delete_current_preset)
        preset_bar.addWidget(self.del_preset_btn)
        outer.addLayout(preset_bar)

        # Middle split: step table + editor/controls
        mid = QHBoxLayout()
        outer.addLayout(mid, stretch=1)

        left_col = QVBoxLayout()
        mid.addLayout(left_col, stretch=3)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["类型", "目标/按键", "数值", "时长(s)", "重复", "备注"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        if header is not None:
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._sync_editor_from_selection)
        left_col.addWidget(self.table, stretch=1)

        # Quick-insert row
        quick_bar = QHBoxLayout()
        quick_bar.addWidget(QLabel("快速添加:"))
        for label, step_factory in (
            ("+ UseRight", lambda: MacroStep("button", "UseRight", 1.0, 0.15, 1, "互动/使用")),
            ("+ GrabRight", lambda: MacroStep("button", "GrabRight", 1.0, 0.15, 1, "抓取/放下")),
            ("+ 左转", lambda: MacroStep("axis", "LookHorizontal", -0.35, 0.25, 1, "左转")),
            ("+ 右转", lambda: MacroStep("axis", "LookHorizontal", 0.35, 0.25, 1, "右转")),
            ("+ 低头", lambda: MacroStep("axis", "LookVertical", -0.35, 0.20, 1, "低头")),
            ("+ 抬头", lambda: MacroStep("axis", "LookVertical", 0.35, 0.20, 1, "抬头")),
            ("+ 等待", lambda: MacroStep("wait", "", 0.0, 0.50, 1, "")),
        ):
            btn = QPushButton(label)
            btn.clicked.connect(lambda _checked=False, f=step_factory: self._append_step(f()))
            quick_bar.addWidget(btn)
        quick_bar.addStretch(1)
        left_col.addLayout(quick_bar)

        # Step ordering buttons
        order_bar = QHBoxLayout()
        self.up_btn = QPushButton("上移")
        self.up_btn.clicked.connect(lambda: self._move_step(-1))
        self.down_btn = QPushButton("下移")
        self.down_btn.clicked.connect(lambda: self._move_step(1))
        self.dup_btn = QPushButton("复制")
        self.dup_btn.clicked.connect(self._duplicate_step)
        self.del_step_btn = QPushButton("删除步骤")
        self.del_step_btn.clicked.connect(self._delete_step)
        self.test_step_btn = QPushButton("单步测试选中项")
        self.test_step_btn.clicked.connect(self._test_selected_step)
        for btn in (self.up_btn, self.down_btn, self.dup_btn, self.del_step_btn, self.test_step_btn):
            order_bar.addWidget(btn)
        order_bar.addStretch(1)
        left_col.addLayout(order_bar)

        # Right panel: step editor + loop settings + run controls
        right_col = QVBoxLayout()
        mid.addLayout(right_col, stretch=1)

        editor_box = QGroupBox("步骤编辑")
        editor_form = QFormLayout(editor_box)

        self.kind_combo = QComboBox()
        for key, label in KIND_LABELS.items():
            self.kind_combo.addItem(label, key)
        self.kind_combo.currentIndexChanged.connect(self._on_kind_changed)
        editor_form.addRow("动作类型:", self.kind_combo)

        self.target_combo = QComboBox()
        editor_form.addRow("目标/按键:", self.target_combo)

        self.value_spin = QDoubleSpinBox()
        self.value_spin.setRange(-1.0, 1.0)
        self.value_spin.setSingleStep(0.05)
        self.value_spin.setDecimals(2)
        self.value_spin.setValue(1.0)
        editor_form.addRow("轴数值(-1~1):", self.value_spin)

        self.duration_spin = QDoubleSpinBox()
        self.duration_spin.setRange(0.02, 600.0)
        self.duration_spin.setSingleStep(0.05)
        self.duration_spin.setDecimals(2)
        self.duration_spin.setSuffix(" s")
        self.duration_spin.setValue(0.15)
        editor_form.addRow("按住/等待:", self.duration_spin)

        self.repeat_spin = QSpinBox()
        self.repeat_spin.setRange(1, 100)
        self.repeat_spin.setValue(1)
        editor_form.addRow("重复次数:", self.repeat_spin)

        self.note_edit = QLineEdit()
        editor_form.addRow("备注:", self.note_edit)

        self.apply_step_btn = QPushButton("更新当前选中步骤")
        self.apply_step_btn.clicked.connect(self._apply_editor_to_selection)
        editor_form.addRow("", self.apply_step_btn)
        right_col.addWidget(editor_box)

        loop_box = QGroupBox("循环与 OSC 设置")
        loop_form = QFormLayout(loop_box)

        self.loop_count_spin = QSpinBox()
        self.loop_count_spin.setRange(0, 9999)
        self.loop_count_spin.setSpecialValueText("无限")
        loop_form.addRow("循环轮数:", self.loop_count_spin)

        self.loop_interval_spin = QDoubleSpinBox()
        self.loop_interval_spin.setRange(0.0, 3600.0)
        self.loop_interval_spin.setSingleStep(0.5)
        self.loop_interval_spin.setSuffix(" s")
        self.loop_interval_spin.setValue(2.0)
        loop_form.addRow("每轮间隔:", self.loop_interval_spin)

        self.start_delay_spin = QDoubleSpinBox()
        self.start_delay_spin.setRange(0.0, 30.0)
        self.start_delay_spin.setSingleStep(0.5)
        self.start_delay_spin.setSuffix(" s")
        self.start_delay_spin.setValue(1.5)
        loop_form.addRow("启动延迟:", self.start_delay_spin)

        self.host_edit = QLineEdit("127.0.0.1")
        loop_form.addRow("OSC Host:", self.host_edit)

        self.port_spin = QSpinBox()
        self.port_spin.setRange(1, 65535)
        self.port_spin.setValue(9000)
        loop_form.addRow("OSC Port:", self.port_spin)
        right_col.addWidget(loop_box)

        self.status_label = QLabel("待机")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("font-weight: bold; color: #5ce0a8; padding: 4px;")
        right_col.addWidget(self.status_label)

        self.toggle_btn = QPushButton("开始执行序列")
        self.toggle_btn.setMinimumHeight(42)
        self.toggle_btn.setStyleSheet("font-weight: bold; font-size: 14px;")
        self.toggle_btn.clicked.connect(self._toggle_run)
        right_col.addWidget(self.toggle_btn)

        self.reset_btn = QPushButton("紧急复位 OSC 输入")
        self.reset_btn.clicked.connect(self._emergency_reset)
        right_col.addWidget(self.reset_btn)

        right_col.addStretch(1)

        # Log panel
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(120)
        outer.addWidget(self.log_box)

        self._on_kind_changed()

    def _log(self, msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.log_box.appendPlainText(f"[{stamp}] {msg}")

    def _populate_preset_combo(self, select_name: str | None = None) -> None:
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        select_idx = 0
        for idx, preset in enumerate(self.presets):
            self.preset_combo.addItem(preset.name, idx)
            if select_name and preset.name == select_name:
                select_idx = idx
        self.preset_combo.setCurrentIndex(select_idx)
        self.preset_combo.blockSignals(False)

    def _load_preset_into_ui(self, preset: MacroPreset) -> None:
        self.current_preset = preset
        self.loop_count_spin.setValue(preset.loop_count)
        self.loop_interval_spin.setValue(preset.loop_interval_sec)
        self._refresh_table()
        if preset.steps:
            self.table.selectRow(0)

    def _refresh_table(self, select_row: int | None = None) -> None:
        steps = self.current_preset.steps
        self.table.setRowCount(len(steps))
        for row, step in enumerate(steps):
            val_text = f"{step.value:+.2f}" if step.kind == "axis" else "-"
            target_text = step.target if step.kind != "wait" else "-"
            items = (
                KIND_LABELS.get(step.kind, step.kind),
                target_text,
                val_text,
                f"{step.duration:.2f}",
                str(step.repeat),
                step.note,
            )
            for col, text in enumerate(items):
                self.table.setItem(row, col, QTableWidgetItem(text))
        if select_row is not None and 0 <= select_row < len(steps):
            self.table.selectRow(select_row)

    def _on_preset_selected(self, idx: int) -> None:
        if 0 <= idx < len(self.presets):
            self._load_preset_into_ui(self.presets[idx])
            self._log(f"已切换预设：{self.presets[idx].name}")

    def _on_kind_changed(self) -> None:
        kind = self.kind_combo.currentData()
        self.target_combo.clear()
        if kind == "button":
            self.target_combo.addItems(BUTTON_TARGETS)
            self.target_combo.setEnabled(True)
            self.value_spin.setEnabled(False)
            self.value_spin.setValue(1.0)
        elif kind == "axis":
            self.target_combo.addItems(AXIS_TARGETS)
            self.target_combo.setEnabled(True)
            self.value_spin.setEnabled(True)
        else:
            self.target_combo.setEnabled(False)
            self.value_spin.setEnabled(False)
            self.value_spin.setValue(0.0)

    def _sync_editor_from_selection(self) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self.current_preset.steps):
            return
        step = self.current_preset.steps[row]
        kind_idx = self.kind_combo.findData(step.kind)
        if kind_idx >= 0:
            self.kind_combo.setCurrentIndex(kind_idx)
        self._on_kind_changed()
        if step.kind != "wait":
            t_idx = self.target_combo.findText(step.target)
            if t_idx >= 0:
                self.target_combo.setCurrentIndex(t_idx)
        self.value_spin.setValue(step.value)
        self.duration_spin.setValue(step.duration)
        self.repeat_spin.setValue(step.repeat)
        self.note_edit.setText(step.note)

    def _read_editor_step(self) -> MacroStep:
        kind = str(self.kind_combo.currentData())
        target = self.target_combo.currentText() if kind != "wait" else ""
        return MacroStep(
            kind=kind,
            target=target,
            value=self.value_spin.value(),
            duration=self.duration_spin.value(),
            repeat=self.repeat_spin.value(),
            note=self.note_edit.text(),
        ).normalized()

    def _sync_loop_fields(self) -> None:
        self.current_preset.loop_count = self.loop_count_spin.value()
        self.current_preset.loop_interval_sec = self.loop_interval_spin.value()

    def _append_step(self, step: MacroStep) -> None:
        self.current_preset.steps.append(step.normalized())
        self._refresh_table(select_row=len(self.current_preset.steps) - 1)

    def _apply_editor_to_selection(self) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self.current_preset.steps):
            self._append_step(self._read_editor_step())
            return
        self.current_preset.steps[row] = self._read_editor_step()
        self._refresh_table(select_row=row)

    def _move_step(self, delta: int) -> None:
        row = self.table.currentRow()
        steps = self.current_preset.steps
        new_row = row + delta
        if row < 0 or not (0 <= new_row < len(steps)):
            return
        steps[row], steps[new_row] = steps[new_row], steps[row]
        self._refresh_table(select_row=new_row)

    def _duplicate_step(self) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self.current_preset.steps):
            return
        src = self.current_preset.steps[row]
        copy_step = MacroStep(src.kind, src.target, src.value, src.duration, src.repeat, src.note)
        self.current_preset.steps.insert(row + 1, copy_step)
        self._refresh_table(select_row=row + 1)

    def _delete_step(self) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self.current_preset.steps):
            return
        del self.current_preset.steps[row]
        next_row = min(row, len(self.current_preset.steps) - 1)
        self._refresh_table(select_row=next_row if next_row >= 0 else None)

    def _new_preset(self) -> None:
        name, ok = QInputDialog.getText(self, "新建预设", "请输入预设名称:")
        if not ok or not name.strip():
            return
        preset = MacroPreset(name=name.strip(), loop_interval_sec=2.0, loop_count=0, steps=[])
        self.presets.append(preset)
        self._populate_preset_combo(select_name=preset.name)
        self._load_preset_into_ui(preset)
        self._log(f"已创建新预设：{preset.name}")

    def _save_current_preset(self) -> None:
        self._sync_loop_fields()
        path = save_preset(self.current_preset)
        self._log(f"已保存预设至 {path.name}")

    def _save_preset_as(self) -> None:
        name, ok = QInputDialog.getText(self, "另存为预设", "新预设名称:", text=self.current_preset.name)
        if not ok or not name.strip():
            return
        self._sync_loop_fields()
        clone = MacroPreset(
            name=name.strip(),
            loop_interval_sec=self.current_preset.loop_interval_sec,
            loop_count=self.current_preset.loop_count,
            steps=[step.normalized() for step in self.current_preset.steps],
        )
        path = save_preset(clone)
        self.presets.append(clone)
        self._populate_preset_combo(select_name=clone.name)
        self._load_preset_into_ui(clone)
        self._log(f"已另存为 {path.name}")

    def _delete_current_preset(self) -> None:
        if len(self.presets) <= 1:
            QMessageBox.information(self, "提示", "至少保留一个预设。")
            return
        name = self.current_preset.name
        delete_preset_file(name)
        self.presets = [p for p in self.presets if p is not self.current_preset]
        self._populate_preset_combo()
        self._load_preset_into_ui(self.presets[0])
        self._log(f"已删除预设：{name}")

    def _make_runner(self) -> MacroRunner:
        return MacroRunner(
            osc_host=self.host_edit.text().strip() or "127.0.0.1",
            osc_port=self.port_spin.value(),
            on_progress=lambda c, idx, text: self.progressSignal.emit(c, idx, text),
            on_log=lambda msg: self.logSignal.emit(msg),
            on_finished=lambda reason: self.finishedSignal.emit(reason),
        )

    def _set_running_ui(self, running: bool) -> None:
        self.toggle_btn.setText("停止执行" if running else "开始执行序列")
        self.test_step_btn.setEnabled(not running)
        self.preset_combo.setEnabled(not running)

    def _test_selected_step(self) -> None:
        if self.runner and self.runner.is_running:
            return
        row = self.table.currentRow()
        if row < 0 or row >= len(self.current_preset.steps):
            self._log("请先在表格中选择要测试的步骤。")
            return
        step = self.current_preset.steps[row]
        self.runner = self._make_runner()
        self._set_running_ui(True)
        self._log(f"单步测试：{step.describe()}")
        self.runner.run_single_step(step, start_delay_sec=0.0)

    def _toggle_run(self) -> None:
        if self.runner and self.runner.is_running:
            self.runner.stop()
            self._log("正在停止并复位 OSC 输入...")
            return
        self._sync_loop_fields()
        if not self.current_preset.steps:
            self._log("当前预设没有任何步骤，请先添加步骤。")
            return
        self.runner = self._make_runner()
        self._set_running_ui(True)
        self.runner.start(self.current_preset, start_delay_sec=self.start_delay_spin.value())

    def _emergency_reset(self) -> None:
        runner = self.runner or self._make_runner()
        runner.emergency_reset()
        self._set_running_ui(False)
        self.status_label.setText("已紧急复位所有常用 OSC 输入")
        self._log("已发送所有常用 OSC 输入的 0 / 0.0 复位信号。")

    def _on_progress(self, _cycle: int, step_idx: int, text: str) -> None:
        self.status_label.setText(text)
        if 0 <= step_idx < self.table.rowCount():
            self.table.selectRow(step_idx)

    def _on_finished(self, reason: str) -> None:
        self._set_running_ui(False)
        self.status_label.setText(reason)
        self._log(f"序列结束：{reason}")

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.runner and self.runner.is_running:
            self.runner.stop()
            self.runner.wait(timeout=1.5)
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    win = MacroWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
