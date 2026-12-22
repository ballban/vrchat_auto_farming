"""Lightweight VRChat OSC input client (zero external dependencies).

Implements OSC 1.0 UDP packet encoding using only Python's standard library,
targeting VRChat's official OSC input receiver (default 127.0.0.1:9000).
"""

from __future__ import annotations

import socket
import struct
import time
from typing import Iterable


def _pad_osc_bytes(raw: bytes) -> bytes:
    """Append NUL terminator and pad to a 4-byte boundary per OSC 1.0."""
    padding = 4 - (len(raw) % 4)
    return raw + (b"\x00" * padding)


def encode_osc_message(address: str, *args: int | float | bool | str) -> bytes:
    """Encode a single OSC 1.0 message into bytes."""
    if not address.startswith("/"):
        raise ValueError(f"OSC address must start with '/': {address!r}")

    chunks = [_pad_osc_bytes(address.encode("utf-8"))]
    type_tags = [","]
    payload = bytearray()

    for arg in args:
        # Check bool before int because bool is a subclass of int in Python.
        if isinstance(arg, bool):
            type_tags.append("T" if arg else "F")
        elif isinstance(arg, int):
            type_tags.append("i")
            payload.extend(struct.pack(">i", arg))
        elif isinstance(arg, float):
            type_tags.append("f")
            payload.extend(struct.pack(">f", arg))
        elif isinstance(arg, str):
            type_tags.append("s")
            payload.extend(_pad_osc_bytes(arg.encode("utf-8")))
        else:
            raise TypeError(f"Unsupported OSC argument type: {type(arg).__name__}")

    chunks.append(_pad_osc_bytes("".join(type_tags).encode("ascii")))
    chunks.append(bytes(payload))
    return b"".join(chunks)


class VRChatOSCClient:
    """Tracks active VRChat OSC inputs so they can always be safely released."""

    def __init__(self, host: str = "127.0.0.1", port: int = 9000) -> None:
        self.host = host
        self.port = port
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._active_buttons: set[str] = set()
        self._active_axes: set[str] = set()

    def close(self) -> None:
        try:
            self.reset_all()
        finally:
            self._sock.close()

    def __enter__(self) -> VRChatOSCClient:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def send_raw(self, address: str, *args: int | float | bool | str) -> None:
        packet = encode_osc_message(address, *args)
        self._sock.sendto(packet, (self.host, self.port))

    def set_button(self, name: str, pressed: bool) -> None:
        """Send an int (1/0) to /input/<name>."""
        address = f"/input/{name}"
        value = 1 if pressed else 0
        self.send_raw(address, value)
        if pressed:
            self._active_buttons.add(name)
        else:
            self._active_buttons.discard(name)

    def tap_button(
        self,
        name: str,
        hold_sec: float = 0.12,
        pre_reset: bool = True,
    ) -> None:
        """Press a button input, hold briefly, then release it to 0."""
        if pre_reset:
            # Ensure a clean 0 -> 1 -> 0 edge so VRChat registers the press.
            self.set_button(name, False)
            time.sleep(0.03)
        try:
            self.set_button(name, True)
            time.sleep(max(0.02, hold_sec))
        finally:
            self.set_button(name, False)

    def set_axis(self, name: str, value: float) -> None:
        """Send a clamped float (-1.0 to 1.0) to /input/<name>."""
        clamped = max(-1.0, min(1.0, float(value)))
        address = f"/input/{name}"
        self.send_raw(address, clamped)
        if clamped != 0.0:
            self._active_axes.add(name)
        else:
            self._active_axes.discard(name)

    def pulse_axis(
        self,
        name: str,
        value: float = 1.0,
        hold_sec: float = 0.15,
        pre_reset: bool = True,
    ) -> None:
        """Set an axis input temporarily, then always reset it back to 0.0."""
        if pre_reset:
            self.set_axis(name, 0.0)
            time.sleep(0.03)
        try:
            self.set_axis(name, value)
            time.sleep(max(0.02, hold_sec))
        finally:
            self.set_axis(name, 0.0)

    def reset_inputs(
        self,
        buttons: Iterable[str] = (),
        axes: Iterable[str] = (),
    ) -> None:
        """Explicitly send 0 / 0.0 to specific input names."""
        for name in buttons:
            self.set_button(name, False)
        for name in axes:
            self.set_axis(name, 0.0)

    def reset_all(self) -> None:
        """Release all currently tracked active buttons and axes."""
        for name in list(self._active_buttons):
            try:
                self.set_button(name, False)
            except OSError:
                self._active_buttons.discard(name)
        for name in list(self._active_axes):
            try:
                self.set_axis(name, 0.0)
            except OSError:
                self._active_axes.discard(name)
