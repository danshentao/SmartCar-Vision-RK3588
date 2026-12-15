#!/usr/bin/env python3

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mst_path_math import analyze_track_topology
from tracking_error_math import TrackingErrorCalculator, calculate_tracking_error


def near(a, b, eps=1e-9):
    return abs(a - b) < eps


def test_selected_path_prospect_average():
    topology = {
        "selected_path": [
            (320, 440),
            (340, 400),
            (350, 360),
            (360, 320),
            (370, 280),
            (380, 240),
            (390, 200),
        ]
    }
    result = calculate_tracking_error(
        topology,
        frame_width=640,
        startline=0,
        endline=0,
    )
    assert result["has_valid_path"] is True
    assert result["guide_points"][0] == (320, 440)
    assert result["guide_points"][-1] == (390, 200)
    assert result["startline_point"] == (320, 440)
    assert result["endline_point"] == (390, 200)
    assert near(result["prospect_x"], 358.57142857142856)
    assert near(result["center_error"], 38.571428571428555)


def test_startline_endline_slice_average():
    topology = {
        "selected_path": [
            (320, 440),
            (340, 400),
            (350, 360),
            (360, 320),
            (370, 280),
            (380, 240),
            (390, 200),
        ]
    }
    result = calculate_tracking_error(
        topology,
        frame_width=640,
        startline=1,
        endline=2,
    )
    assert result["startline_point"] == (340, 400)
    assert result["endline_point"] == (370, 280)
    assert result["selected_range_points"] == [
        (340, 400),
        (350, 360),
        (360, 320),
        (370, 280),
    ]
    assert near(result["prospect_x"], 355.0)
    assert near(result["center_error"], 35.0)


def test_fallback_and_last_error():
    calculator = TrackingErrorCalculator(frame_width=640, startline=0, endline=0)
    fallback = [(300, 300), (330, 420)]
    first = calculator.update({}, fallback)
    assert first["has_valid_path"] is True
    assert near(first["prospect_x"], 315.0)
    assert near(first["center_error"], -5.0)

    second = calculator.update({}, [])
    assert second["has_valid_path"] is False
    assert near(second["center_error"], -5.0)


def test_mst_integration():
    centers = [
        (320, 460),
        (330, 410),
        (340, 360),
        (360, 310),
        (380, 260),
        (400, 210),
    ]
    topology = analyze_track_topology(centers, frame_width=640, frame_height=480)
    result = calculate_tracking_error(
        topology,
        fallback_center_pts=centers,
        frame_width=640,
        startline=0,
        endline=0,
    )
    assert result["has_valid_path"] is True
    assert near(result["prospect_x"], 355.0)
    assert near(result["center_error"], 35.0)


if __name__ == "__main__":
    test_selected_path_prospect_average()
    test_startline_endline_slice_average()
    test_fallback_and_last_error()
    test_mst_integration()
    print("tracking_error_math tests passed")

