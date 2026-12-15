#!/usr/bin/env python3

import sys
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from binary_center_pipeline import extract_binary_centers


def make_frame():
    frame = np.zeros((120, 180, 3), dtype=np.uint8)
    cv2.circle(frame, (50, 60), 8, (255, 0, 0), -1)
    cv2.circle(frame, (130, 60), 18, (255, 0, 0), -1)
    return frame


def test_small_target_inside_forbidden_polygon_is_removed():
    frame = make_frame()
    polygon = [(20, 30), (90, 30), (90, 90), (20, 90)]

    result = extract_binary_centers(
        frame,
        forbidden_polygons=[polygon],
        forbidden_area_threshold=300,
    )

    assert result["arrow_count"] == 1
    assert result["centers"] == [(130, 60)]
    assert result["removed_centers"] == [(50, 60)]


def test_extra_centers_are_appended_after_filtering():
    frame = make_frame()
    polygon = [(20, 30), (90, 30), (90, 90), (20, 90)]

    result = extract_binary_centers(
        frame,
        forbidden_polygons=[polygon],
        forbidden_area_threshold=300,
        extra_centers=[(100, 20), (100, 60), (100, 100)],
    )

    assert result["mst_centers"] == [
        (130, 60),
        (100, 20),
        (100, 60),
        (100, 100),
    ]


if __name__ == "__main__":
    test_small_target_inside_forbidden_polygon_is_removed()
    test_extra_centers_are_appended_after_filtering()
    print("binary center pipeline tests passed")

