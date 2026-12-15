#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Receive-only TC264 serial monitor for OrangePi.

Use this when you only want to verify TC264 -> OrangePi data flow:
    python3 tc264_uart_monitor.py
    python3 tc264_uart_monitor.py --port /dev/ttyUSB0
"""

import argparse
import time

from tc264_uart_bridge import TC264UartBridge


def parse_args():
    parser = argparse.ArgumentParser(description="Receive-only TC264 UART monitor")
    parser.add_argument("--port", default=None)
    parser.add_argument("--baudrate", type=int, default=115200)
    parser.add_argument("--idle-print-seconds", type=float, default=2.0)
    return parser.parse_args()


def main():
    args = parse_args()
    bridge = TC264UartBridge(port=args.port, baudrate=args.baudrate)
    print(f"[INFO] Listening TC264 UART: {bridge.port} @ {args.baudrate}", flush=True)
    print("[INFO] This script does not send anything to TC264.", flush=True)

    last_seen = time.time()
    last_idle = 0.0
    try:
        while True:
            items = bridge.read_available()
            now = time.time()
            if items:
                last_seen = now
                for item in items:
                    if item.get("type") in ("line", "text"):
                        print(f"[TC264 LINE] {item.get('text')}", flush=True)
                    else:
                        print(
                            f"[TC264 FRAME] cmd={item.get('cmd')} "
                            f"value={item.get('value')} raw={item.get('raw')}",
                            flush=True,
                        )
            elif now - last_idle >= args.idle_print_seconds:
                last_idle = now
                print(f"[WAIT] no TC264 data for {now - last_seen:.1f}s", flush=True)
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("\n[INFO] stopped", flush=True)
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
