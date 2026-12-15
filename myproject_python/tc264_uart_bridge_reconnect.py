#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reconnectable direct serial bridge for the TC264 lower controller."""

from __future__ import annotations

import os
import time
from typing import Callable, Dict, List, Optional

import serial
from serial.tools import list_ports


DEFAULT_PORT_CANDIDATES = (
    "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B21002409-if00",
    "/dev/ttyACM0",
    "/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0",
    "/dev/ttyUSB0",
    "/dev/ttyS9",
)


class TC264UartBridge:
    """TC264 serial bridge that survives USB removal and re-enumeration.

    The bridge never queues control frames. If the port is unavailable, a send
    returns False. The next control-loop call retries when the reconnect timer
    expires and sends only that call's current target.
    """

    def __init__(
        self,
        port: Optional[str] = None,
        baudrate: int = 115200,
        timeout: float = 0.0,
        exclusive: bool = True,
        reconnect_enabled: bool = True,
        reconnect_interval: float = 0.5,
        auto_port: bool = True,
        log_interval: float = 5.0,
        logger: Optional[Callable[[str], None]] = None,
    ):
        self.preferred_port = str(port or "").strip()
        self.port = self.preferred_port
        self.baudrate = int(baudrate)
        self.timeout = float(timeout)
        self.exclusive = bool(exclusive)
        self.reconnect_enabled = bool(reconnect_enabled)
        self.reconnect_interval = max(0.05, float(reconnect_interval))
        self.auto_port = bool(auto_port)
        self.log_interval = max(0.5, float(log_interval))
        self._logger = logger

        self.ser = None
        self._rx = bytearray()
        self._closed = False
        self._ever_connected = False
        self._next_reconnect_at = 0.0
        self._last_log_at = 0.0

        self.connect_attempts = 0
        self.reconnect_count = 0
        self.disconnect_count = 0
        self.tx_frames = 0
        self.tx_errors = 0
        self.rx_frames = 0
        self.rx_errors = 0
        self.rx_bad_footer = 0
        self.rx_bad_checksum = 0
        self.last_error = ""
        self.last_connect_time = 0.0
        self.last_disconnect_time = 0.0

        self._ensure_connected(force=True)

    @property
    def is_connected(self) -> bool:
        return bool(self.ser is not None and getattr(self.ser, "is_open", False))

    @staticmethod
    def _existing_ports() -> List[str]:
        available = {item.device for item in list_ports.comports()}
        for candidate in DEFAULT_PORT_CANDIDATES:
            if os.path.exists(candidate):
                available.add(candidate)
        return sorted(available)

    def _select_port(self) -> str:
        if self.preferred_port and os.path.exists(self.preferred_port):
            return self.preferred_port
        if not self.auto_port:
            return self.preferred_port

        available = self._existing_ports()
        for candidate in DEFAULT_PORT_CANDIDATES:
            if candidate in available:
                return candidate
        return available[0] if available else self.preferred_port

    @staticmethod
    def _open_serial(port: str, baudrate: int, timeout: float, exclusive: bool):
        if not port:
            raise RuntimeError("no serial ports found for TC264")
        try:
            return serial.Serial(
                port,
                baudrate=baudrate,
                timeout=timeout,
                exclusive=exclusive,
            )
        except TypeError:
            return serial.Serial(port, baudrate=baudrate, timeout=timeout)

    def _log(self, message: str, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_log_at < self.log_interval:
            return
        self._last_log_at = now
        if self._logger is not None:
            self._logger(message)
        else:
            print(message, flush=True)

    def _schedule_retry(self) -> None:
        self._next_reconnect_at = time.monotonic() + self.reconnect_interval

    def _mark_disconnected(self, exc: object, direction: str) -> None:
        was_connected = self.is_connected
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass
        self.ser = None
        self._rx.clear()
        self.last_error = f"{type(exc).__name__}: {exc}"
        self.last_disconnect_time = time.time()
        if was_connected:
            self.disconnect_count += 1
        self._schedule_retry()
        self._log(
            f"[WARN] TC264 UART {direction} disconnected: {self.last_error}; "
            f"retry in {self.reconnect_interval:.2f}s",
            force=was_connected,
        )

    def _ensure_connected(self, force: bool = False) -> bool:
        if self._closed:
            return False
        if self.is_connected:
            return True
        if self.connect_attempts > 0 and not self.reconnect_enabled:
            return False

        now = time.monotonic()
        if not force and now < self._next_reconnect_at:
            return False

        self.connect_attempts += 1
        selected_port = self.preferred_port
        try:
            selected_port = self._select_port()
            opened = self._open_serial(
                selected_port,
                self.baudrate,
                self.timeout,
                self.exclusive,
            )
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self._schedule_retry()
            self._log(
                f"[WARN] TC264 UART unavailable on {selected_port or 'auto'}: "
                f"{self.last_error}; retrying",
            )
            return False

        was_reconnect = self._ever_connected
        self.ser = opened
        self.port = selected_port
        self._rx.clear()
        self.last_error = ""
        self.last_connect_time = time.time()
        self._next_reconnect_at = 0.0
        if was_reconnect:
            self.reconnect_count += 1
        self._ever_connected = True
        action = "reconnected" if was_reconnect else "connected"
        self._log(
            f"[INFO] TC264 UART {action}: {self.port} @ {self.baudrate} "
            f"(attempt={self.connect_attempts}, reconnects={self.reconnect_count})",
            force=True,
        )
        return True

    @staticmethod
    def _checksum(cmd: int, high: int, low: int) -> int:
        return (int(cmd) + int(high) + int(low)) & 0xFF

    @staticmethod
    def _clamp_u16(value: int) -> int:
        return max(0, min(65535, int(value)))

    def _write_frame(self, frame: bytes) -> bool:
        if not self._ensure_connected():
            return False
        try:
            written = self.ser.write(frame)
            if written != len(frame):
                raise serial.SerialTimeoutException(
                    f"short write: {written}/{len(frame)} bytes"
                )
        except (OSError, serial.SerialException) as exc:
            self.tx_errors += 1
            self._mark_disconnected(exc, "TX")
            return False
        self.tx_frames += 1
        return True

    def send_auto_target(self, target_x: int) -> bool:
        value = self._clamp_u16(target_x)
        high = (value >> 8) & 0xFF
        low = value & 0xFF
        cmd = 0x01
        frame = bytes((0xFF, cmd, high, low, self._checksum(cmd, high, low), 0xFE))
        return self._write_frame(frame)

    def send_manual(self, vx: int, vz: int) -> bool:
        vx_b = max(0, min(255, int(vx) + 128))
        vz_b = max(0, min(255, int(vz) + 128))
        cmd = 0x03
        frame = bytes((0xFF, cmd, vx_b, vz_b, self._checksum(cmd, vx_b, vz_b), 0xFE))
        return self._write_frame(frame)

    def read_available(self) -> List[Dict[str, int | str]]:
        if not self._ensure_connected():
            return []
        try:
            waiting = self.ser.in_waiting
            if waiting:
                self._rx.extend(self.ser.read(waiting))
        except (OSError, serial.SerialException) as exc:
            self.rx_errors += 1
            self._mark_disconnected(exc, "RX")
            return []

        items: List[Dict[str, int | str]] = []
        while self._rx:
            if self._rx[0] != 0xFF:
                newline_idx = self._rx.find(b"\n")
                next_frame_idx = self._rx.find(b"\xFF")
                if newline_idx != -1 and (next_frame_idx == -1 or newline_idx < next_frame_idx):
                    line = bytes(self._rx[: newline_idx + 1])
                    del self._rx[: newline_idx + 1]
                    text = line.decode("utf-8", errors="replace").strip()
                    if text:
                        items.append({"type": "line", "text": text})
                    continue
                if next_frame_idx > 0:
                    text = bytes(self._rx[:next_frame_idx]).decode(
                        "utf-8", errors="replace"
                    ).strip()
                    del self._rx[:next_frame_idx]
                    if text:
                        items.append({"type": "text", "text": text})
                    continue
                if len(self._rx) > 512:
                    text = bytes(self._rx).decode("utf-8", errors="replace").strip()
                    self._rx.clear()
                    if text:
                        items.append({"type": "text", "text": text})
                    continue
                break

            if len(self._rx) < 6:
                break

            frame = bytes(self._rx[:6])
            if frame[5] != 0xFE:
                self.rx_bad_footer += 1
                del self._rx[0]
                continue

            cmd, high, low, checksum = frame[1], frame[2], frame[3], frame[4]
            if checksum != self._checksum(cmd, high, low):
                self.rx_bad_checksum += 1
                del self._rx[0]
                continue

            value = (high << 8) | low
            items.append(
                {"type": "frame", "cmd": cmd, "value": value, "raw": frame.hex(" ")}
            )
            self.rx_frames += 1
            del self._rx[:6]

        return items

    def connection_status(self) -> Dict[str, int | float | str | bool]:
        return {
            "connected": self.is_connected,
            "port": self.port,
            "connect_attempts": self.connect_attempts,
            "reconnect_count": self.reconnect_count,
            "disconnect_count": self.disconnect_count,
            "tx_frames": self.tx_frames,
            "tx_errors": self.tx_errors,
            "rx_frames": self.rx_frames,
            "rx_errors": self.rx_errors,
            "rx_bad_footer": self.rx_bad_footer,
            "rx_bad_checksum": self.rx_bad_checksum,
            "last_error": self.last_error,
            "last_connect_time": self.last_connect_time,
            "last_disconnect_time": self.last_disconnect_time,
        }

    def handle_io_error(self, exc: object) -> None:
        self._mark_disconnected(exc, "I/O")

    def close(self) -> None:
        self._closed = True
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass
        self.ser = None
        self._rx.clear()
