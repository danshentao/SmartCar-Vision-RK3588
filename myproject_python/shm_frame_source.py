#!/usr/bin/env python3

import struct
import threading
import time
from multiprocessing import resource_tracker, shared_memory

import cv2
import numpy as np


SHM_NAME = "shm_ar_video"
SHM_HEADER_SIZE = 16
MAX_FRAME_WIDTH = 4096
MAX_FRAME_HEIGHT = 4096


def remove_shm_from_resource_tracker(shm_name):
    try:
        resource_tracker.unregister("/" + shm_name, "shared_memory")
    except Exception:
        pass


def decode_shared_memory_frame(shm):
    header = bytes(shm.buf[:SHM_HEADER_SIZE])
    fid, width, height = struct.unpack("QII", header)
    if (
        width <= 0
        or height <= 0
        or width > MAX_FRAME_WIDTH
        or height > MAX_FRAME_HEIGHT
    ):
        raise ValueError(f"invalid shared-memory frame size: {width}x{height}")

    size = width * height * 3
    if SHM_HEADER_SIZE + size > len(shm.buf):
        raise ValueError(
            "shared-memory frame exceeds buffer: "
            f"{width}x{height} needs {size} bytes, buffer={len(shm.buf)}"
        )

    img_view = np.ndarray(
        (height, width, 3),
        dtype=np.uint8,
        buffer=shm.buf[SHM_HEADER_SIZE : SHM_HEADER_SIZE + size],
    )
    frame = img_view.copy()
    del img_view
    if frame.size == 0:
        raise ValueError(f"empty shared-memory frame: fid={fid} size={width}x{height}")
    frame = cv2.flip(frame, 0)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    return fid, frame


class SharedMemoryFrameSource:
    def __init__(
        self,
        shm_name=SHM_NAME,
        poll_interval=0.002,
        reconnect_interval=1.0,
        unregister_resource=True,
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

    def _print_capture_error(self, exc):
        now = time.time()
        if now - self._last_error_print_t >= 1.0:
            print(f"[WARN] shared-memory frame decode failed: {exc}", flush=True)
            self._last_error_print_t = now

    def _connect(self):
        if self._shm is not None:
            return True

        try:
            self._shm = shared_memory.SharedMemory(name=self.shm_name)
            if self.unregister_resource:
                remove_shm_from_resource_tracker(self.shm_name)
            return True
        except FileNotFoundError:
            self._shm = None
            return False

    def _close(self):
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            self._shm = None

    def _capture_loop(self):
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
                self._print_capture_error(exc)
                self._close()
                time.sleep(self.reconnect_interval)
            except Exception as exc:
                self._print_capture_error(exc)
                self._close()
                time.sleep(self.reconnect_interval)

    def start(self):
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

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self._close()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
