#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Receive-only serial monitor for TC264 -> OrangePi.

Run on OrangePi:
    cd /home/orangepi/Desktop/417work/myproject_python
    python3 tc264_receive_only.py

Optional:
    python3 tc264_receive_only.py --port /dev/ttyUSB0
    python3 tc264_receive_only.py --raw

This file does not send anything to TC264.
It only listens and prints received data.
"""

import argparse
import os
import time

import serial
from serial.tools import list_ports


DEFAULT_PORT_CANDIDATES = (
    "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B21002409-if00",
    "/dev/ttyACM0",
    "/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0",
    "/dev/ttyUSB0",
    "/dev/ttyS9",
)

CSV_FIELDS = (
    "yaw",
    "data1_t",
    "jy901_ok",
    "jy901_checksum_fail",
    "jy901_drop",
    "jy901_fifo",
    "rx_len2",
    "pwm",
)


def parse_args():
    parser = argparse.ArgumentParser(description="TC264 -> OrangePi receive-only monitor")
    parser.add_argument("--port", default=None, help="serial port, default: auto detect")
    parser.add_argument("--baudrate", type=int, default=115200)
    parser.add_argument("--idle-print-seconds", type=float, default=2.0)
    parser.add_argument("--raw", action="store_true", help="also print raw received bytes")
    return parser.parse_args()


def auto_port():
    ports = {port.device: port.description for port in list_ports.comports()}
    for candidate in DEFAULT_PORT_CANDIDATES:
        if candidate.startswith("/dev/serial/by-id/"):
            if os.path.exists(candidate):
                return candidate
            continue
        if candidate in ports:
            return candidate
    if ports:
        return sorted(ports.keys())[0]
    raise RuntimeError("no serial ports found")


def checksum(cmd, high, low):
    return (int(cmd) + int(high) + int(low)) & 0xFF


def signed_u16(value):
    return value - 65536 if value >= 32768 else value


def parse_csv_line(line):
    parts = [part.strip() for part in line.split(",")]
    if len(parts) != len(CSV_FIELDS):
        return None
    return dict(zip(CSV_FIELDS, parts))


def print_line(line):
    parsed = parse_csv_line(line)
    if parsed is None:
        print(f"[TC264 LINE] {line}", flush=True)
        return

    print(
        "[TC264 DEBUG] "
        f"yaw={parsed['yaw']} "
        f"data1_t={parsed['data1_t']} "
        f"ok={parsed['jy901_ok']} "
        f"checksum_fail={parsed['jy901_checksum_fail']} "
        f"drop={parsed['jy901_drop']} "
        f"fifo={parsed['jy901_fifo']} "
        f"rx_len2={parsed['rx_len2']} "
        f"pwm={parsed['pwm']}",
        flush=True,
    )


def drain_rx_buffer(ser, rx_buffer, show_raw):
    waiting = ser.in_waiting
    if not waiting:
        return False

    chunk = ser.read(waiting)
    if show_raw:
        print(f"[RAW] {chunk.hex(' ')}", flush=True)
    rx_buffer.extend(chunk)
    printed = False

    while rx_buffer:
        if rx_buffer[0] == 0xFF:
            if len(rx_buffer) < 6:
                break

            frame = bytes(rx_buffer[:6])
            if frame[5] != 0xFE:
                del rx_buffer[0]
                continue

            cmd, high, low, got_checksum = frame[1], frame[2], frame[3], frame[4]
            expected_checksum = checksum(cmd, high, low)
            if got_checksum != expected_checksum:
                print(
                    f"[BAD FRAME] raw={frame.hex(' ')} "
                    f"expected_checksum={expected_checksum:02x}",
                    flush=True,
                )
                del rx_buffer[0]
                printed = True
                continue

            value = (high << 8) | low
            print(
                f"[TC264 FRAME] cmd=0x{cmd:02X} value={value} "
                f"signed={signed_u16(value)} raw={frame.hex(' ')}",
                flush=True,
            )
            del rx_buffer[:6]
            printed = True
            continue

        newline_index = rx_buffer.find(b"\n")
        next_frame_index = rx_buffer.find(b"\xFF")

        if newline_index != -1 and (next_frame_index == -1 or newline_index < next_frame_index):
            line = bytes(rx_buffer[: newline_index + 1])
            del rx_buffer[: newline_index + 1]
            text = line.decode("utf-8", errors="replace").strip()
            if text:
                print_line(text)
                printed = True
            continue

        if next_frame_index > 0:
            text = bytes(rx_buffer[:next_frame_index]).decode("utf-8", errors="replace").strip()
            del rx_buffer[:next_frame_index]
            if text:
                print_line(text)
                printed = True
            continue

        if len(rx_buffer) > 512:
            text = bytes(rx_buffer).decode("utf-8", errors="replace").strip()
            rx_buffer.clear()
            if text:
                print_line(text)
                printed = True
            continue

        break

    return printed


def main():
    args = parse_args()
    port = args.port or auto_port()
    try:
        ser = serial.Serial(port, baudrate=args.baudrate, timeout=0, exclusive=True)
    except TypeError:
        ser = serial.Serial(port, baudrate=args.baudrate, timeout=0)
    rx_buffer = bytearray()

    print(f"[INFO] Listening TC264 -> OrangePi on {port} @ {args.baudrate}", flush=True)
    print("[INFO] Receive-only mode: this script will NOT send bytes to TC264.", flush=True)

    last_data_time = time.time()
    last_idle_print_time = 0.0

    try:
        while True:
            now = time.time()
            if drain_rx_buffer(ser, rx_buffer, args.raw):
                last_data_time = now
            elif now - last_idle_print_time >= args.idle_print_seconds:
                last_idle_print_time = now
                print(f"[WAIT] no TC264 data for {now - last_data_time:.1f}s", flush=True)
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("\n[INFO] stopped", flush=True)
    finally:
        ser.close()


if __name__ == "__main__":
    main()
