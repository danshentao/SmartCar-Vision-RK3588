#!/usr/bin/env python3

import struct
import sys
import time
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shm_frame_source import SHM_HEADER_SIZE, SharedMemoryFrameSource


def test_shared_memory_source_reads_latest_frame():
    shm_name = "codex_test_shm_centerline"
    width, height = 4, 3
    shm = shared_memory.SharedMemory(
        name=shm_name,
        create=True,
        size=SHM_HEADER_SIZE + width * height * 3,
    )
    try:
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        rgb[0, 0] = (255, 0, 0)
        shm.buf[:SHM_HEADER_SIZE] = struct.pack("QII", 1, width, height)
        shm.buf[SHM_HEADER_SIZE : SHM_HEADER_SIZE + rgb.nbytes] = rgb.tobytes()

        source = SharedMemoryFrameSource(
            shm_name=shm_name,
            poll_interval=0.001,
            reconnect_interval=0.01,
            unregister_resource=False,
        )
        assert source.start() is True

        ok = False
        fid = 0
        frame = None
        deadline = time.time() + 1.0
        while time.time() < deadline:
            ok, fid, frame = source.get_frame()
            if ok:
                break
            time.sleep(0.01)

        assert ok is True
        assert fid == 1
        assert frame.shape == (height, width, 3)
        assert tuple(frame[-1, 0]) == (0, 0, 255)
        source.stop()
    finally:
        try:
            shm.close()
        finally:
            shm.unlink()


if __name__ == "__main__":
    test_shared_memory_source_reads_latest_frame()
    print("shm frame source tests passed")
