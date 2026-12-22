"""Configurable VRChat OSC action-sequence engine for farming and cooking macros.

Runs entirely in the background over official VRChat OSC inputs and uses a
threading.Event for instant cancellation with guaranteed reset_all() cleanup.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from osc_client import VRChatOSCClient

BUTTON_TARGETS = (
    "UseRight",
    "GrabRight",
    "UseLeft",
    "GrabLeft",
    "MoveForward",
    "MoveBackward",
    "MoveLeft",
    "MoveRight",
    "LookLeft",
    "LookRight",
    "Jump",
    "Run",
)

AXIS_TARGETS = (
    "LookHorizontal",
    "LookVertical",
    "Vertical",
    "Horizontal",
    "UseAxisRight",
    "GrabAxisRight",
    "UseAxisLeft",
    "GrabAxisLeft",
)

MACROS_DIR = Path(__file__).with_name("macros")


@dataclass
class MacroStep:
    kind: str = "button"  # "button" | "axis" | "wait"
    target: str = "UseRight"
    value: float = 1.0
    duration: float = 0.15
    repeat: int = 1
    note: str = ""

    def normalized(self) -> MacroStep:
        kind = self.kind if self.kind in ("button", "axis", "wait") else "wait"
        target = self.target.strip() if kind != "wait" else ""
        value = max(-1.0, min(1.0, float(self.value)))
        duration = max(0.01, float(self.duration))
        repeat = max(1, int(self.repeat))
        return MacroStep(
            kind=kind,
            target=target,
            value=value,
            duration=duration,
            repeat=repeat,
            note=self.note.strip(),
        )

    def describe(self) -> str:
        if self.kind == "wait":
            base = f"Wait {self.duration:.2f}s"
        elif self.kind == "axis":
            base = f"{self.target} = {self.value:+.2f} ({self.duration:.2f}s)"
        else:
            base = f"{self.target} tap ({self.duration:.2f}s)"
        if self.repeat > 1:
            base += f" x{self.repeat}"
        if self.note:
            base += f" [{self.note}]"
        return base


@dataclass
class MacroPreset:
    name: str = "New Macro"
    loop_interval_sec: float = 2.0
    loop_count: int = 0  # 0 = infinite
    steps: list[MacroStep] = field(default_factory=list)


def sanitize_filename(name: str) -> str:
    """Convert a preset name into a safe Windows filename stem."""
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name.strip())
    return cleaned or "macro"


def preset_from_dict(data: dict) -> MacroPreset:
    raw_steps = data.get("steps", [])
    steps: list[MacroStep] = []
    for item in raw_steps:
        if not isinstance(item, dict):
            continue
        steps.append(
            MacroStep(
                kind=str(item.get("kind", "wait")),
                target=str(item.get("target", "")),
                value=float(item.get("value", 1.0)),
                duration=float(item.get("duration", 0.2)),
                repeat=int(item.get("repeat", 1)),
                note=str(item.get("note", "")),
            ).normalized()
        )
    return MacroPreset(
        name=str(data.get("name", "Untitled")).strip() or "Untitled",
        loop_interval_sec=max(0.0, float(data.get("loop_interval_sec", 2.0))),
        loop_count=max(0, int(data.get("loop_count", 0))),
        steps=steps,
    )


def save_preset(preset: MacroPreset, directory: Path = MACROS_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{sanitize_filename(preset.name)}.json"
    payload = {
        "name": preset.name,
        "loop_interval_sec": max(0.0, float(preset.loop_interval_sec)),
        "loop_count": max(0, int(preset.loop_count)),
        "steps": [asdict(step.normalized()) for step in preset.steps],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_preset(path: Path) -> MacroPreset:
    data = json.loads(path.read_text(encoding="utf-8"))
    return preset_from_dict(data)


def delete_preset_file(name: str, directory: Path = MACROS_DIR) -> bool:
    path = directory / f"{sanitize_filename(name)}.json"
    if path.exists():
        path.unlink()
        return True
    return False


def create_builtin_presets() -> list[MacroPreset]:
    """Provide safe starter templates users can tune in-place for their own layout."""
    return [
        MacroPreset(
            name="定点3マス農業スキャン（例）",
            loop_interval_sec=5.0,
            loop_count=0,
            steps=[
                MacroStep("axis", "LookHorizontal", -0.35, 0.25, 1, "左の畑へ回転"),
                MacroStep("wait", "", 0.0, 0.20, 1, "照準の安定待ち"),
                MacroStep("button", "UseRight", 1.0, 0.15, 1, "左マスを操作"),
                MacroStep("axis", "LookHorizontal", 0.35, 0.25, 1, "中央の畑へ戻る"),
                MacroStep("wait", "", 0.0, 0.20, 1, ""),
                MacroStep("button", "UseRight", 1.0, 0.15, 1, "中央マスを操作"),
                MacroStep("axis", "LookHorizontal", 0.35, 0.25, 1, "右の畑へ回転"),
                MacroStep("wait", "", 0.0, 0.20, 1, ""),
                MacroStep("button", "UseRight", 1.0, 0.15, 1, "右マスを操作"),
                MacroStep("axis", "LookHorizontal", -0.35, 0.25, 1, "初期方向へ戻る"),
            ],
        ),
        MacroPreset(
            name="定点定期 UseRight（例）",
            loop_interval_sec=3.0,
            loop_count=0,
            steps=[
                MacroStep("button", "UseRight", 1.0, 0.15, 1, "対象を使用／操作"),
            ],
        ),
    ]


def list_presets(directory: Path = MACROS_DIR) -> list[MacroPreset]:
    """Load saved presets from disk; fall back to built-in examples if empty."""
    presets: list[MacroPreset] = []
    if directory.exists():
        for path in sorted(directory.glob("*.json")):
            try:
                presets.append(load_preset(path))
            except Exception:  # noqa: BLE001
                continue
    if not presets:
        presets = create_builtin_presets()
    return presets


def execute_step(
    client: VRChatOSCClient,
    step: MacroStep,
    stop_event: threading.Event,
) -> bool:
    """Execute one MacroStep (including its repeat count).

    Returns True if completed normally, False if interrupted by stop_event.
    """
    s = step.normalized()
    for rep in range(s.repeat):
        if stop_event.is_set():
            return False

        if s.kind == "wait":
            if stop_event.wait(s.duration):
                return False
        elif s.kind == "button":
            if not s.target:
                continue
            # Guarantee a clean 0 -> 1 -> 0 edge so VRChat registers consecutive presses.
            client.set_button(s.target, False)
            if stop_event.wait(0.03):
                return False
            try:
                client.set_button(s.target, True)
                if stop_event.wait(s.duration):
                    return False
            finally:
                client.set_button(s.target, False)
        elif s.kind == "axis":
            if not s.target:
                continue
            client.set_axis(s.target, 0.0)
            if stop_event.wait(0.03):
                return False
            try:
                client.set_axis(s.target, s.value)
                if stop_event.wait(s.duration):
                    return False
            finally:
                client.set_axis(s.target, 0.0)

        # Short gap between repeated taps of the same step.
        if rep + 1 < s.repeat and stop_event.wait(0.06):
            return False

    return True


class MacroRunner:
    """Background thread executor for MacroPreset sequences."""

    def __init__(
        self,
        osc_host: str = "127.0.0.1",
        osc_port: int = 9000,
        on_progress: Callable[[int, int, str], None] | None = None,
        on_log: Callable[[str], None] | None = None,
        on_finished: Callable[[str], None] | None = None,
    ) -> None:
        self.osc_host = osc_host
        self.osc_port = osc_port
        self._on_progress = on_progress
        self._on_log = on_log
        self._on_finished = on_finished

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._client: VRChatOSCClient | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, preset: MacroPreset, start_delay_sec: float = 0.0) -> None:
        if self.is_running:
            return
        if not preset.steps:
            self._emit_finished("シーケンスが空です")
            return

        # Snapshot steps so UI edits do not mutate an active run.
        snapshot = MacroPreset(
            name=preset.name,
            loop_interval_sec=max(0.0, float(preset.loop_interval_sec)),
            loop_count=max(0, int(preset.loop_count)),
            steps=[step.normalized() for step in preset.steps],
        )
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            args=(snapshot, max(0.0, float(start_delay_sec))),
            daemon=True,
        )
        self._thread.start()

    def run_single_step(self, step: MacroStep, start_delay_sec: float = 0.0) -> None:
        """Execute a single step on the worker thread for quick camera/timing calibration."""
        single = MacroPreset(
            name="Single Step",
            loop_interval_sec=0.0,
            loop_count=1,
            steps=[step.normalized()],
        )
        self.start(single, start_delay_sec=start_delay_sec)

    def stop(self) -> None:
        self._stop_event.set()
        if self._client is not None:
            try:
                self._client.reset_all()
            except OSError:
                pass

    def emergency_reset(self) -> None:
        """Send 0/0.0 to all common VRChat OSC movement and interaction inputs."""
        self.stop()
        with VRChatOSCClient(self.osc_host, self.osc_port) as client:
            client.reset_inputs(BUTTON_TARGETS, AXIS_TARGETS)

    def wait(self, timeout: float = 2.0) -> None:
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def _emit_progress(self, cycle: int, step_idx: int, text: str) -> None:
        if self._on_progress is not None:
            self._on_progress(cycle, step_idx, text)

    def _emit_log(self, msg: str) -> None:
        if self._on_log is not None:
            self._on_log(msg)

    def _emit_finished(self, reason: str) -> None:
        if self._on_finished is not None:
            self._on_finished(reason)

    def _run_loop(self, preset: MacroPreset, start_delay_sec: float) -> None:
        reason = "完了"
        client = VRChatOSCClient(self.osc_host, self.osc_port)
        self._client = client
        try:
            if start_delay_sec > 0:
                self._emit_log(f"{start_delay_sec:.1f}s 後に「{preset.name}」を実行します...")
                self._emit_progress(0, -1, f"開始カウントダウン {start_delay_sec:.1f}s")
                if self._stop_event.wait(start_delay_sec):
                    reason = "キャンセルされました"
                    return

            cycle = 0
            while not self._stop_event.is_set():
                cycle += 1
                total = len(preset.steps)
                self._emit_log(f"{cycle} 周目を開始（全 {total} ステップ）")

                for idx, step in enumerate(preset.steps):
                    if self._stop_event.is_set():
                        reason = "停止しました"
                        return
                    self._emit_progress(cycle, idx, f"{cycle} 周目 | ステップ {idx + 1}/{total}: {step.describe()}")
                    ok = execute_step(client, step, self._stop_event)
                    if not ok:
                        reason = "停止しました"
                        return

                if preset.loop_count > 0 and cycle >= preset.loop_count:
                    reason = f"{cycle} 周完了"
                    return

                if preset.loop_interval_sec > 0:
                    self._emit_progress(cycle, -1, f"{cycle} 周目完了、{preset.loop_interval_sec:.1f}s 待機中...")
                    remaining = preset.loop_interval_sec
                    # Sleep in short chunks so UI status countdown stays responsive.
                    while remaining > 0 and not self._stop_event.is_set():
                        chunk = min(0.25, remaining)
                        t0 = time.monotonic()
                        if self._stop_event.wait(chunk):
                            reason = "停止しました"
                            return
                        remaining -= max(chunk, time.monotonic() - t0)
        except Exception as exc:  # noqa: BLE001
            reason = f"実行エラー: {exc}"
            self._emit_log(reason)
        finally:
            try:
                client.reset_all()
            finally:
                client.close()
                self._client = None
            self._emit_finished(reason)
