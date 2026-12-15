#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Direct serial bridge for the TC264 lower controller.

Lower-controller receive protocol:
    FF 01 HIGH LOW CHECKSUM FE

The 16-bit payload is the absolute target X coordinate used by TC264 as
data1_r. In the current lower code, auto mode sets set_ANGLE=320 and uses
data1_r as ANGLE, so OrangePi should send a 0..640 target X value.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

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
    def __init__(
        self,
        port: Optional[str] = None,
        baudrate: int = 115200,
        timeout: float = 0.0,
        exclusive: bool = True,
    ):
        self.port = port or self._auto_port()
        self.ser = self._open_serial(self.port, baudrate, timeout, exclusive)
        self._rx = bytearray()

    @staticmethod
    def _auto_port() -> str:
        available = {item.device for item in list_ports.comports()}
        for candidate in DEFAULT_PORT_CANDIDATES:
            if candidate.startswith("/dev/serial/by-id/"):
                if os.path.exists(candidate):
                    return candidate
            if candidate in available:
                return candidate
        if available:
            return sorted(available)[0]
        raise RuntimeError("no serial ports found for TC264")

    @staticmethod
    def _open_serial(port: str, baudrate: int, timeout: float, exclusive: bool):
        try:
            return serial.Serial(
                port,
                baudrate=baudrate,
                timeout=timeout,
                exclusive=exclusive,
            )
        except TypeError:
            return serial.Serial(port, baudrate=baudrate, timeout=timeout)

    @staticmethod
    def _checksum(cmd: int, high: int, low: int) -> int:
        return (int(cmd) + int(high) + int(low)) & 0xFF

    @staticmethod
    def _clamp_u16(value: int) -> int:
        return max(0, min(65535, int(value)))

    def send_auto_target(self, target_x: int) -> None:
        value = self._clamp_u16(target_x)
        high = (value >> 8) & 0xFF
        low = value & 0xFF
        cmd = 0x01
        frame = bytes((0xFF, cmd, high, low, self._checksum(cmd, high, low), 0xFE))
        self.ser.write(frame)

    def send_manual(self, vx: int, vz: int) -> None:
        vx_b = max(0, min(255, int(vx) + 128))
        vz_b = max(0, min(255, int(vz) + 128))
        cmd = 0x03
        frame = bytes((0xFF, cmd, vx_b, vz_b, self._checksum(cmd, vx_b, vz_b), 0xFE))
        self.ser.write(frame)

    def read_available(self) -> List[Dict[str, int | str]]:
        waiting = self.ser.in_waiting
        if waiting:
            self._rx.extend(self.ser.read(waiting))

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
                    text = bytes(self._rx[:next_frame_idx]).decode("utf-8", errors="replace").strip()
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
                del self._rx[0]
                continue

            cmd, high, low, checksum = frame[1], frame[2], frame[3], frame[4]
            if checksum != self._checksum(cmd, high, low):
                del self._rx[0]
                continue

            value = (high << 8) | low
            items.append({"type": "frame", "cmd": cmd, "value": value, "raw": frame.hex(" ")})
            del self._rx[:6]

        return items

    def close(self) -> None:
        if self.ser and self.ser.is_open:
            self.ser.close()
