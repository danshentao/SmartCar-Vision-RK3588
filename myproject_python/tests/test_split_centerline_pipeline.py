#!/usr/bin/env python3

import cv2
import numpy as np
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from binary_center_pipeline import extract_binary_centers
from centerline_pipeline import CenterlineTracker
from mst_pipeline import build_mst_topology
from visualize_centerline import draw_centerline_overlay


def test_split_pipeline_computes_centerline_and_overlay():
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

    binary_result = extract_binary_centers(frame)
    topology = build_mst_topology(
        binary_result["centers"],
        frame_width=640,
        frame_height=480,
    )
    tracker = CenterlineTracker(startline=0, endline=0)
    tracking = tracker.update(
        topology,
        binary_result["centers"],
        frame_width=640,
    )
    overlay = draw_centerline_overlay(frame, binary_result, topology, tracking)

    assert binary_result["arrow_count"] == 6
    assert tracking["has_valid_path"] is True
    assert tracking["prospect_x"] == 355.0
    assert tracking["center_error"] == 35.0
    assert overlay.shape == frame.shape
    assert np.any(overlay != frame)
    assert tuple(overlay[460, 0]) == (0, 0, 255)
    assert tuple(overlay[210, 0]) == (0, 255, 255)


def test_overlay_draws_alternative_path_without_vertical_guides():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    centers = [
        (320, 460),
        (320, 400),
        (320, 340),
        (280, 280),
        (250, 220),
        (360, 280),
        (390, 220),
    ]
    binary_result = {
        "arrow_count": len(centers),
        "centers": centers,
    }
    topology = build_mst_topology(centers, frame_width=640, frame_height=480)
    tracker = CenterlineTracker(startline=0, endline=0)
    tracking = tracker.update(topology, centers, frame_width=640)
    overlay = draw_centerline_overlay(frame, binary_result, topology, tracking)

    assert topology["alternative_path"]
    assert np.any(
        (overlay[:, :, 0] > 200)
        & (overlay[:, :, 1] < 100)
        & (overlay[:, :, 2] < 100)
    )
    assert tuple(overlay[0, frame.shape[1] // 2]) == (0, 0, 0)
    assert tuple(overlay[0, int(round(tracking["prospect_x"]))]) == (0, 0, 0)
    assert tuple(overlay[460, 0]) == (0, 0, 255)
    assert tuple(overlay[220, 0]) == (0, 255, 255)


def test_left_branch_is_normal_and_right_branch_is_loop():
    centers = [
        (320, 460),
        (320, 400),
        (320, 340),
        (280, 280),
        (250, 220),
        (360, 280),
        (390, 220),
    ]

    topology = build_mst_topology(centers, frame_width=640, frame_height=480)

    assert topology["normal_path"]
    assert topology["loop_path"]
    assert topology["selected_path_role"] == "normal"
    assert topology["selected_path"] == topology["normal_path"]
    assert topology["alternative_path"] == topology["loop_path"]
    assert topology["normal_path"][-1][0] < topology["loop_path"][-1][0]


def test_loop_path_can_be_selected_through_reserved_interface():
    centers = [
        (320, 460),
        (320, 400),
        (320, 340),
        (280, 280),
        (250, 220),
        (360, 280),
        (390, 220),
    ]

    topology = build_mst_topology(
        centers,
        frame_width=640,
        frame_height=480,
        main_path="loop",
    )

    assert topology["selected_path_role"] == "loop"
    assert topology["selected_path"] == topology["loop_path"]
    assert topology["alternative_path"] == topology["normal_path"]


def test_mst_rejects_points_that_are_not_above_the_current_path():
    centers = [
        (460, 390),
        (430, 320),
        (180, 300),
        (390, 250),
    ]

    topology = build_mst_topology(centers, frame_width=640, frame_height=480)

    assert (180, 300) not in topology["selected_path"]
    assert topology["selected_path"] == [
        (460, 390),
        (430, 320),
        (390, 250),
    ]
    selected_point_set = set(topology["selected_path"])
    for edge in topology["selected_edges"]:
        start = centers[edge[0]]
        end = centers[edge[1]]
        assert start in selected_point_set
        assert end in selected_point_set
        assert end[1] < start[1]


def test_loop_path_allows_top_down_growth_after_branching():
    centers = [
        (320, 460),
        (320, 400),
        (320, 340),
        (280, 280),
        (250, 220),
        (360, 280),
        (390, 220),
        (420, 240),
    ]

    topology = build_mst_topology(
        centers,
        frame_width=640,
        frame_height=480,
        main_path="loop",
    )

    assert topology["selected_path_role"] == "loop"
    assert (420, 240) in topology["loop_path"]
    assert (420, 240) in topology["selected_path"]
    assert topology["normal_path"] == [
        (320, 460),
        (320, 400),
        (320, 340),
        (280, 280),
        (250, 220),
    ]


def test_loop_path_can_start_with_downward_edge_from_normal_path_top():
    centers = [
        (604, 472),
        (194, 473),
        (199, 456),
        (234, 454),
        (586, 442),
        (296, 409),
        (234, 396),
        (454, 394),
        (320, 357),
        (276, 349),
        (378, 350),
        (351, 326),
        (303, 324),
    ]

    topology = build_mst_topology(
        centers,
        frame_width=640,
        frame_height=480,
        main_path="loop",
    )

    assert topology["selected_path_role"] == "loop"
    assert topology["normal_path"] == [
        (194, 473),
        (199, 456),
        (234, 454),
        (234, 396),
        (276, 349),
        (303, 324),
    ]
    assert (320, 357) in topology["loop_path"]
    assert (454, 394) in topology["loop_path"]
    assert (586, 442) in topology["loop_path"]
    assert (604, 472) in topology["loop_path"]
    assert topology["loop_path"] == topology["selected_path"]


def test_working_picture_3_points_generate_loop_path():
    centers = [
        (615, 474),
        (229, 475),
        (247, 462),
        (575, 428),
        (295, 414),
        (225, 409),
        (437, 384),
        (305, 357),
        (257, 355),
        (358, 347),
        (325, 326),
        (278, 326),
    ]

    topology = build_mst_topology(centers, frame_width=640, frame_height=480)
    loop_selected = build_mst_topology(
        centers,
        frame_width=640,
        frame_height=480,
        main_path="loop",
    )

    assert topology["selected_path_role"] == "normal"
    assert topology["loop_path"]
    assert (615, 474) in topology["loop_path"]
    assert (575, 428) in topology["loop_path"]
    assert (437, 384) in topology["loop_path"]
    assert loop_selected["selected_path_role"] == "loop"
    assert loop_selected["selected_path"] == loop_selected["loop_path"]


if __name__ == "__main__":
    test_split_pipeline_computes_centerline_and_overlay()
    test_overlay_draws_alternative_path_without_vertical_guides()
    test_left_branch_is_normal_and_right_branch_is_loop()
    test_loop_path_can_be_selected_through_reserved_interface()
    test_mst_rejects_points_that_are_not_above_the_current_path()
    test_loop_path_allows_top_down_growth_after_branching()
    test_loop_path_can_start_with_downward_edge_from_normal_path_top()
    test_working_picture_3_points_generate_loop_path()
    print("split centerline pipeline tests passed")

