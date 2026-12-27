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
        self.setWindowTitle("VRChat ぽこぽこファーム 自動化補助ツール")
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

        heading = QLabel("VRChat ぽこぽこファーム 自動化ツールボックス")
        heading.setStyleSheet("font-size: 19px; font-weight: bold;")
        layout.addWidget(heading)

        subtitle = QLabel("開きたい機能ページを選択してください（複数ウィンドウを同時に開けます）：")
        subtitle.setStyleSheet("font-size: 12px; color: #aab;")
        layout.addWidget(subtitle)

        layout.addWidget(
            ToolCard(
                title="自動釣り",
                badge="利用可能",
                badge_color="#5ce0a8",
                description="バックグラウンド画面キャプチャ＋ROI 変動検知＋OSC UseRight による自動キャスト・巻き上げ。波形によるしきい値調整とタイムアウト再キャスト対応。",
                button_text="釣りを起動",
                on_launch=self._open_fishing,
            )
        )

        layout.addWidget(
            ToolCard(
                title="自動料理 & 定期発注（自動購入）",
                badge="料理OK / 購入単独対応",
                badge_color="#5ce0a8",
                description="パネルと Take/Cook ボタンを動的に認識。調理器具ごとの 1/2/3 料理行選択、満枠時の静黙待機、および Errands 自動購入（単独放置／連携）に対応。",
                button_text="料理を起動",
                on_launch=self._open_cooking,
            )
        )

        layout.addWidget(
            ToolCard(
                title="OSC アクションシーケンサー（Macro）",
                badge="利用可能",
                badge_color="#5ce0a8",
                description="ボタン／視点／待機ループマクロの編集と単体テスト。定点農業の検証や「料理パネル ⇔ 発注パネル」移動マクロの作成に利用できます。",
                button_text="マクロを起動",
                on_launch=self._open_macro,
            )
        )

        layout.addWidget(
            ToolCard(
                title="OSC 接続テスト（CLI）",
                badge="デバッグ",
                badge_color="#7ab8ff",
                description="別ターミナルウィンドウで test_osc.py を起動し、VRChat が Jump / LookHorizontal / UseRight を受信できるか確認します。",
                button_text="テスト起動",
                on_launch=self._open_osc_test,
            )
        )

        layout.addStretch(1)

        footer = QLabel("ヒント：先に VRChat 内で Action Menu → Options → OSC → Enabled を有効にしてください。ウィンドウは裏に隠してOKですが、最小化しないでください。")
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
