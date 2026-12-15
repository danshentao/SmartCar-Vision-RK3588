#!/usr/bin/env python3

import sys
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import blank


def test_process_frame_runs_binary_mst_tracking():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for point in [
        (320, 460),
        (330, 410),
        (340, 360),
        (360, 310),
        (380, 260),
        (400, 210),
    ]:
        cv2.circle(frame, point, 14, (255, 0, 0), -1)

    calculator = blank.TrackingErrorCalculator(frame_width=640, startline=0, endline=0)
    result = blank.process_frame(frame, calculator)

    assert result["arrow_count"] == 6
    assert result["tracking"]["has_valid_path"] is True
    assert result["tracking"]["center_error"] == 35.0
    assert result["tracking"]["prospect_x"] == 355.0
    assert result["topology"]["selected_path"][0] == (320, 460)
    assert result["tracking"]["startline_point"] == (320, 460)
    assert result["tracking"]["endline_point"] == (400, 210)


def test_process_frame_uses_actual_frame_width_for_error():
    frame = np.zeros((480, 320, 3), dtype=np.uint8)
    for point in [
        (160, 460),
        (165, 410),
        (170, 360),
        (180, 310),
        (190, 260),
        (200, 210),
    ]:
        cv2.circle(frame, point, 14, (255, 0, 0), -1)

    calculator = blank.TrackingErrorCalculator(frame_width=640, startline=0, endline=0)
    result = blank.process_frame(frame, calculator)

    assert result["tracking"]["has_valid_path"] is True
    assert result["tracking"]["prospect_x"] == 177.5
    assert result["tracking"]["center_error"] == 17.5


if __name__ == "__main__":
    test_process_frame_runs_binary_mst_tracking()
    test_process_frame_uses_actual_frame_width_for_error()
    print("blank pipeline tests passed")

