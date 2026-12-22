"""Unified PyQt6 launcher hub for the VRChat Pokopoko Farm automation suite.

Opens the existing tool windows (Auto-Fishing, Auto-Cooking & Errands, OSC Macro
Sequencer) in-process while preventing duplicate instances of the same page, and
can launch the CLI OSC connectivity tester in a separate console window.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Callable

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

ROOT_DIR = Path(__file__).resolve().parent


class ToolCard(QFrame):
    """Compact card describing one tool page with a launch button."""

    def __init__(
        self,
        title: str,
        badge: str,
        badge_color: str,
        description: str,
        button_text: str,
        on_launch: Callable[[], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(
            "ToolCard { border: 1px solid #444; border-radius: 8px; padding: 10px; background: #23262e; }"
        )

        outer = QHBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(14)

        text_col = QVBoxLayout()
        header = QHBoxLayout()
        title_lbl = QLabel(title)
        title_lbl.setStyleSheet("font-size: 15px; font-weight: bold; color: #f0f2f5;")
        header.addWidget(title_lbl)

        badge_lbl = QLabel(badge)
        badge_lbl.setStyleSheet(
            f"font-size: 11px; font-weight: bold; color: {badge_color}; "
            f"border: 1px solid {badge_color}; border-radius: 4px; padding: 1px 6px;"
        )
        header.addWidget(badge_lbl)
        header.addStretch(1)
        text_col.addLayout(header)

        desc_lbl = QLabel(description)
        desc_lbl.setWordWrap(True)
        desc_lbl.setStyleSheet("font-size: 12px; color: #b6bcc8;")
        text_col.addWidget(desc_lbl)
        outer.addLayout(text_col, stretch=1)

        btn = QPushButton(button_text)
        btn.setMinimumSize(116, 40)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet("font-size: 13px; font-weight: bold;")
        btn.clicked.connect(on_launch)
        outer.addWidget(btn)


class MainLauncherWindow(QMainWindow):
    """Main hub window that launches and tracks individual tool windows."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("VRChat ぽこぽこファーム 自动化辅助工具")
        self.setMinimumSize(640, 470)
        self.resize(680, 500)

        self._windows: dict[str, QMainWindow] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)

        heading = QLabel("VRChat ぽこぽこファーム 自动化工具箱")
        heading.setStyleSheet("font-size: 19px; font-weight: bold;")
        layout.addWidget(heading)

        subtitle = QLabel("请选择要打开的功能页面（可同时打开多个工具窗口）：")
        subtitle.setStyleSheet("font-size: 12px; color: #aab;")
        layout.addWidget(subtitle)

        layout.addWidget(
            ToolCard(
                title="自动钓鱼",
                badge="已可用",
                badge_color="#5ce0a8",
                description="后台画面捕获 + ROI 波动检测 + OSC UseRight 自动抛竿收杆，带波形阈值调试和超时重抛。",
                button_text="打开钓鱼",
                on_launch=self._open_fishing,
            )
        )

        layout.addWidget(
            ToolCard(
                title="自动料理 & 15分钟订货",
                badge="料理可用 / 订货待实测",
                badge_color="#f5b951",
                description="动态识别面板与 Take/Cook 按钮，支持每个厨具勾选 1/2/3 料理行、满灶静默等待，以及 Errands 定期订货调度。",
                button_text="打开料理",
                on_launch=self._open_cooking,
            )
        )

        layout.addWidget(
            ToolCard(
                title="OSC 动作序列器（Macro）",
                badge="已可用",
                badge_color="#5ce0a8",
                description="可编辑按键/视角/等待循环宏与单步测试，适用于定点种田尝试及录制「料理面板 ⇔ 订货面板」走位宏。",
                button_text="打开宏工具",
                on_launch=self._open_macro,
            )
        )

        layout.addWidget(
            ToolCard(
                title="OSC 连通性测试（命令行）",
                badge="调试工具",
                badge_color="#7ab8ff",
                description="在新终端窗口启动 test_osc.py，快速验证 VRChat 是否正常接收 Jump / LookHorizontal / UseRight。",
                button_text="启动测试",
                on_launch=self._open_osc_test,
            )
        )

        layout.addStretch(1)

        footer = QLabel("提示：请先在 VRChat 内开启 Action Menu → Options → OSC → Enabled；VRChat 窗口可被遮挡但请不要最小化。")
        footer.setWordWrap(True)
        footer.setStyleSheet("font-size: 11px; color: #9097a5;")
        layout.addWidget(footer)

    def _open_window(self, key: str, factory: Callable[[], QMainWindow]) -> None:
        existing = self._windows.get(key)
        if existing is not None and existing.isVisible():
            existing.showNormal()
            existing.raise_()
            existing.activateWindow()
            return
        win = factory()
        self._windows[key] = win
        win.show()
        win.raise_()
        win.activateWindow()

    def _open_fishing(self) -> None:
        from fishing_app import AutoFishingWindow

        self._open_window("fishing", AutoFishingWindow)

    def _open_cooking(self) -> None:
        from cooking_app import AutoCookingWindow

        self._open_window("cooking", AutoCookingWindow)

    def _open_macro(self) -> None:
        from macro_app import MacroWindow

        self._open_window("macro", MacroWindow)

    def _open_osc_test(self) -> None:
        script = ROOT_DIR / "test_osc.py"
        creation_flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        subprocess.Popen(
            [sys.executable, str(script)],
            cwd=str(ROOT_DIR),
            creationflags=creation_flags,
        )

    def closeEvent(self, event) -> None:  # noqa: N802
        for win in list(self._windows.values()):
            try:
                if win.isVisible():
                    win.close()
            except Exception:  # noqa: BLE001
                pass
        self._windows.clear()
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    win = MainLauncherWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
