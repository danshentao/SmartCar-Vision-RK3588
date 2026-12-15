#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone shared-memory image viewer for OrangePi.

This file intentionally does not import any project-local modules.  It uses the
same shared-memory frame format as myproject_python:

    header: struct "QII" -> fid(uint64), width(uint32), height(uint32)
    data:   width * height * 3 bytes, RGB image

The frame is flipped vertically and converted from RGB to BGR before display,
matching the existing upper-computer code.
"""

from __future__ import annotations

import argparse
import struct
import threading
import time
from multiprocessing import resource_tracker, shared_memory

import cv2
import numpy as np


SHM_NAME_DEFAULT = "shm_ar_video"
SHM_HEADER_SIZE = 16
MAX_FRAME_WIDTH = 4096
MAX_FRAME_HEIGHT = 4096


def remove_shm_from_resource_tracker(shm_name: str) -> None:
    """Avoid Python resource_tracker unlinking a shared memory segment we do not own."""
    try:
        resource_tracker.unregister("/" + shm_name, "shared_memory")
    except Exception:
        pass


def decode_shared_memory_frame(shm: shared_memory.SharedMemory):
    """Decode one frame from shared memory and return (fid, bgr_frame)."""
    header = bytes(shm.buf[:SHM_HEADER_SIZE])
    fid, width, height = struct.unpack("QII", header)

    if width <= 0 or height <= 0 or width > MAX_FRAME_WIDTH or height > MAX_FRAME_HEIGHT:
        raise ValueError(f"invalid frame size: {width}x{height}")

    frame_size = width * height * 3
    if SHM_HEADER_SIZE + frame_size > len(shm.buf):
        raise ValueError(
            f"frame exceeds shm buffer: {width}x{height}, "
            f"need={frame_size}, buffer={len(shm.buf)}"
        )

    rgb_view = np.ndarray(
        (height, width, 3),
        dtype=np.uint8,
        buffer=shm.buf[SHM_HEADER_SIZE : SHM_HEADER_SIZE + frame_size],
    )
    rgb_frame = rgb_view.copy()
    del rgb_view

    if rgb_frame.size == 0:
        raise ValueError(f"empty frame: fid={fid}, size={width}x{height}")

    bgr_frame = cv2.flip(rgb_frame, 0)
    bgr_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_RGB2BGR)
    return fid, bgr_frame


class SharedMemoryFrameSource:
    """Tiny self-contained background reader for the camera shared memory."""

    def __init__(
        self,
        shm_name: str,
        poll_interval: float = 0.002,
        reconnect_interval: float = 1.0,
        unregister_resource: bool = True,
    ):
        self.shm_name = shm_name
        self.poll_interval = float(poll_interval)
        self.reconnect_interval = float(reconnect_interval)
        self.unregister_resource = bool(unregister_resource)

        self._lock = threading.Lock()
        self._thread = None
        self._running = False
        self._shm = None
        self._latest_fid = 0
        self._latest_frame = None
        self._last_error_print_t = 0.0

    def _connect(self) -> bool:
        if self._shm is not None:
            return True
        try:
            self._shm = shared_memory.SharedMemory(name=self.shm_name)
            if self.unregister_resource:
                remove_shm_from_resource_tracker(self.shm_name)
            print(f"[INFO] connected shared memory: {self.shm_name}", flush=True)
            return True
        except FileNotFoundError:
            self._shm = None
            return False

    def _close(self) -> None:
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            self._shm = None

    def _print_decode_error(self, exc: Exception) -> None:
        now = time.time()
        if now - self._last_error_print_t >= 1.0:
            print(f"[WARN] shared-memory frame decode failed: {exc}", flush=True)
            self._last_error_print_t = now

    def _capture_loop(self) -> None:
        while self._running:
            if not self._connect():
                time.sleep(self.reconnect_interval)
                continue

            try:
                fid, frame = decode_shared_memory_frame(self._shm)
                with self._lock:
                    if fid != self._latest_fid:
                        self._latest_fid = fid
                        self._latest_frame = frame
                time.sleep(self.poll_interval)
            except (BufferError, FileNotFoundError, struct.error, ValueError, cv2.error) as exc:
                self._print_decode_error(exc)
                self._close()
                time.sleep(self.reconnect_interval)
            except Exception as exc:
                self._print_decode_error(exc)
                self._close()
                time.sleep(self.reconnect_interval)

    def start(self) -> bool:
        if self._running:
            return True
        connected = self._connect()
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return connected

    def get_frame(self):
        with self._lock:
            if self._latest_frame is None:
                return False, 0, None
            return True, self._latest_fid, self._latest_frame.copy()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self._close()


def draw_status(frame, fid: int, fps: float, shm_name: str):
    """Draw a small status overlay without changing the original frame size."""
    out = frame.copy()
    text_lines = [
        f"shm: {shm_name}",
        f"fid: {fid}",
        f"fps: {fps:.1f}",
        "q/ESC: quit",
    ]
    y = 24
    for text in text_lines:
        cv2.putText(out, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3)
        cv2.putText(out, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 255, 40), 1)
        y += 26
    return out


def resize_for_window(frame, max_width: int, max_height: int):
    height, width = frame.shape[:2]
    if max_width <= 0 or max_height <= 0:
        return frame
    scale = min(max_width / float(width), max_height / float(height), 1.0)
    if scale >= 0.999:
        return frame
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Display frames from shm_ar_video in an OpenCV popup window."
    )
    parser.add_argument("--shm-name", default=SHM_NAME_DEFAULT, help="shared memory name")
    parser.add_argument("--poll-interval", type=float, default=0.002, help="reader poll interval")
    parser.add_argument("--reconnect-interval", type=float, default=1.0, help="reconnect interval")
    parser.add_argument("--window-name", default="afterbinary shared-memory view")
    parser.add_argument("--max-width", type=int, default=960, help="display max width, <=0 disables")
    parser.add_argument("--max-height", type=int, default=720, help="display max height, <=0 disables")
    parser.add_argument("--wait-ms", type=int, default=1, help="cv2.waitKey delay")
    return parser.parse_args()


def main():
    args = parse_args()
    source = SharedMemoryFrameSource(
        shm_name=args.shm_name,
        poll_interval=args.poll_interval,
        reconnect_interval=args.reconnect_interval,
    )

    print(f"[INFO] waiting for shared memory: {args.shm_name}", flush=True)
    source.start()

    cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)
    last_fid = 0
    last_fps_t = time.time()
    fps = 0.0
    shown_frames = 0
    last_wait_print_t = 0.0

    try:
        while True:
            ok, fid, frame = source.get_frame()
            if not ok or frame is None:
                now = time.time()
                if now - last_wait_print_t >= 1.0:
                    print("[WARN] no frame yet; keep waiting...", flush=True)
                    last_wait_print_t = now
                key = cv2.waitKey(max(1, int(args.wait_ms))) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                time.sleep(0.01)
                continue

            if fid != last_fid:
                shown_frames += 1
                now = time.time()
                dt = now - last_fps_t
                if dt >= 0.5:
                    fps = shown_frames / dt
                    shown_frames = 0
                    last_fps_t = now
                last_fid = fid

            display = draw_status(frame, int(fid), fps, args.shm_name)
            display = resize_for_window(display, int(args.max_width), int(args.max_height))
            cv2.imshow(args.window_name, display)

            key = cv2.waitKey(max(1, int(args.wait_ms))) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
    finally:
        source.stop()
        cv2.destroyAllWindows()
        print("[INFO] viewer stopped", flush=True)


if __name__ == "__main__":
    main()
