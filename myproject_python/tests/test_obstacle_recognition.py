#!/usr/bin/env python3

import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obstacle_recognition import (
    ObstacleRecognizer,
    box_points,
    build_avoidance_polygon,
    detection_line_in_band,
    draw_obstacle_overlay,
    collect_obstacle_mst_points,
    normalize_detection,
    process_avoidance_detections,
)


def test_obstacle_recognizer_defaults_to_three_runtimes_on_all_npu_cores(monkeypatch):
    class FakeRKNN:
        NPU_CORE_0 = "core0"
        NPU_CORE_1 = "core1"
        NPU_CORE_2 = "core2"
        NPU_CORE_0_1_2 = "all"
        NPU_CORE_AUTO = "auto"
        instances = []
        def __init__(self):
            self.loaded = []
            self.core_masks = []
            self.released = False
            FakeRKNN.instances.append(self)
        def load_rknn(self, model):
            self.loaded.append(model)
            return 0
        def init_runtime(self, core_mask=None):
            self.core_masks.append(core_mask)
            return 0
        def release(self):
            self.released = True
    class FakeRKNNModule:
        RKNNLite = FakeRKNN
    class FakeFunc:
        IMG_SIZE = (640, 640)
        CLASSES = ("car", "gold", "human", "board")
    monkeypatch.setitem(sys.modules, "rknnlite.api", FakeRKNNModule)
    monkeypatch.setattr("obstacle_recognition.import_runtime_func", lambda: FakeFunc)
    monkeypatch.setattr("obstacle_recognition.apply_threshold", lambda func, threshold: threshold)
    monkeypatch.setattr("obstacle_recognition.runtime_model_info", lambda threshold: {"models": ["model.rknn"]})

    recognizer = ObstacleRecognizer(threshold=0.5)

    assert recognizer.tpes == 3
    assert [item.core_masks[0] for item in FakeRKNN.instances] == [
        FakeRKNN.NPU_CORE_0,
        FakeRKNN.NPU_CORE_1,
        FakeRKNN.NPU_CORE_2,
    ]
    recognizer.release()
    assert all(item.released for item in FakeRKNN.instances)


def test_box_points_returns_center_top_and_bottom_midpoints():
    points = box_points((10, 20, 50, 80))

    assert points == {
        "center": (30, 50),
        "top_mid": (30, 20),
        "bottom_mid": (30, 80),
    }


def test_normalize_detection_includes_label_score_box_and_points():
    detection = normalize_detection(
        box=(10.2, 20.7, 50.9, 80.1),
        class_id=2,
        score=0.876,
        labels=("car", "gold", "human", "board"),
    )

    assert detection["class_id"] == 2
    assert detection["label"] == "human"
    assert detection["score"] == 0.876
    assert detection["box"] == (10, 21, 51, 80)
    assert detection["points"]["center"] == (30, 50)
    assert detection["points"]["top_mid"] == (30, 21)
    assert detection["points"]["bottom_mid"] == (30, 80)


def test_draw_obstacle_overlay_draws_three_connected_points():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    detection = normalize_detection(
        box=(10, 20, 50, 80),
        class_id=0,
        score=0.9,
        labels=("car",),
    )

    overlay = draw_obstacle_overlay(frame, [detection])

    assert overlay.shape == frame.shape
    assert tuple(overlay[20, 30]) != (0, 0, 0)
    assert tuple(overlay[50, 30]) != (0, 0, 0)
    assert tuple(overlay[80, 30]) != (0, 0, 0)
    assert np.any(overlay != frame)


def test_detection_line_in_band_requires_all_three_points_between_lines():
    detection = normalize_detection(
        box=(10, 20, 50, 80),
        class_id=0,
        score=0.9,
        labels=("car",),
    )

    assert detection_line_in_band(detection, startline_y=10, endline_y=90) is True
    assert detection_line_in_band(detection, startline_y=30, endline_y=90) is False
    assert detection_line_in_band(detection, startline_y=10, endline_y=70) is False


def test_car_in_band_gets_shifted_avoidance_points_to_the_right():
    detection = normalize_detection(
        box=(10, 20, 50, 80),
        class_id=0,
        score=0.9,
        labels=("car", "gold", "human", "board"),
    )

    processed = process_avoidance_detections(
        [detection],
        frame_width=300,
        startline_y=10,
        endline_y=90,
    )

    assert processed[0]["avoidance_action"] == "car_shift_right"
    assert processed[0]["avoidance_distance"] == 100
    assert processed[0]["avoidance_points"] == {
        "center": (130, 50),
        "top_mid": (130, 20),
        "bottom_mid": (130, 80),
    }
    assert processed[0]["avoidance_polygon"] == [
        (30, 20),
        (130, 20),
        (130, 80),
        (30, 80),
    ]


def test_human_uses_human_distance_and_clamps_to_frame_width():
    detection = normalize_detection(
        box=(120, 20, 150, 80),
        class_id=2,
        score=0.9,
        labels=("car", "gold", "human", "board"),
    )

    processed = process_avoidance_detections(
        [detection],
        frame_width=400,
        startline_y=10,
        endline_y=90,
    )

    assert processed[0]["avoidance_action"] == "human_shift_right"
    assert processed[0]["avoidance_distance"] == 100
    assert processed[0]["avoidance_points"]["center"] == (235, 50)


def test_car_on_right_side_shifts_avoidance_points_to_the_left():
    detection = normalize_detection(
        box=(210, 20, 250, 80),
        class_id=0,
        score=0.9,
        labels=("car", "gold", "human", "board"),
    )

    processed = process_avoidance_detections(
        [detection],
        frame_width=300,
        startline_y=10,
        endline_y=90,
    )

    assert processed[0]["avoidance_action"] == "car_shift_left"
    assert processed[0]["avoidance_points"] == {
        "center": (130, 50),
        "top_mid": (130, 20),
        "bottom_mid": (130, 80),
    }
    assert processed[0]["avoidance_polygon"] == [
        (230, 20),
        (130, 20),
        (130, 80),
        (230, 80),
    ]


def test_human_on_center_line_shifts_avoidance_points_to_the_left():
    detection = normalize_detection(
        box=(140, 20, 180, 80),
        class_id=2,
        score=0.9,
        labels=("car", "gold", "human", "board"),
    )

    processed = process_avoidance_detections(
        [detection],
        frame_width=320,
        startline_y=10,
        endline_y=90,
    )

    assert processed[0]["avoidance_action"] == "human_shift_left"
    assert processed[0]["avoidance_points"]["center"] == (60, 50)


def test_explicit_human_distance_can_override_default():
    detection = normalize_detection(
        box=(120, 20, 150, 80),
        class_id=2,
        score=0.9,
        labels=("car", "gold", "human", "board"),
    )

    processed = process_avoidance_detections(
        [detection],
        frame_width=400,
        startline_y=10,
        endline_y=90,
        human_distance=30,
    )

    assert processed[0]["avoidance_distance"] == 30
    assert processed[0]["avoidance_action"] == "human_shift_right"
    assert processed[0]["avoidance_points"]["center"] == (165, 50)


def test_board_and_gold_do_not_create_avoidance_points_yet():
    board = normalize_detection(
        box=(10, 20, 50, 80),
        class_id=3,
        score=0.9,
        labels=("car", "gold", "human", "board"),
    )
    gold = normalize_detection(
        box=(60, 20, 90, 80),
        class_id=1,
        score=0.9,
        labels=("car", "gold", "human", "board"),
    )

    processed = process_avoidance_detections(
        [board, gold],
        frame_width=160,
        startline_y=10,
        endline_y=90,
    )

    assert processed[0]["avoidance_action"] == "ignore_board"
    assert processed[0]["avoidance_points"] is None
    assert processed[1]["avoidance_action"] == "reserved_gold"
    assert processed[1]["avoidance_points"] is None


def test_board_flag_and_gold_center_and_car_points_are_collected_for_mst():
    board = normalize_detection(
        box=(10, 20, 50, 80),
        class_id=3,
        score=0.9,
        labels=("car", "gold", "human", "board"),
    )
    gold = normalize_detection(
        box=(60, 20, 90, 80),
        class_id=1,
        score=0.9,
        labels=("car", "gold", "human", "board"),
    )
    car = normalize_detection(
        box=(100, 20, 140, 80),
        class_id=0,
        score=0.9,
        labels=("car", "gold", "human", "board"),
    )

    processed = process_avoidance_detections(
        [board, gold, car],
        frame_width=300,
        startline_y=10,
        endline_y=90,
    )
    summary = collect_obstacle_mst_points(processed)

    assert summary["board_flag"] == 1
    assert summary["extra_centers"] == [
        (75, 50),
        (220, 20),
        (220, 50),
        (220, 80),
    ]
    assert summary["forbidden_polygons"] == [
        [(120, 20), (220, 20), (220, 80), (120, 80)]
    ]


def test_board_flag_is_set_even_when_board_is_outside_start_end_band():
    board = normalize_detection(
        box=(10, 20, 50, 80),
        class_id=3,
        score=0.9,
        labels=("car", "gold", "human", "board"),
    )

    processed = process_avoidance_detections(
        [board],
        frame_width=300,
        startline_y=100,
        endline_y=150,
    )
    summary = collect_obstacle_mst_points(processed)

    assert processed[0]["avoidance_action"] == "outside_start_end_band"
    assert summary["board_flag"] == 1


def test_build_avoidance_polygon_uses_old_and_new_top_bottom_points():
    old_points = box_points((10, 20, 50, 80))
    new_points = {
        "top_mid": (130, 20),
        "center": (130, 50),
        "bottom_mid": (130, 80),
    }

    assert build_avoidance_polygon(old_points, new_points) == [
        (30, 20),
        (130, 20),
        (130, 80),
        (30, 80),
    ]


if __name__ == "__main__":
    test_box_points_returns_center_top_and_bottom_midpoints()
    test_normalize_detection_includes_label_score_box_and_points()
    test_draw_obstacle_overlay_draws_three_connected_points()
    test_detection_line_in_band_requires_all_three_points_between_lines()
    test_car_in_band_gets_shifted_avoidance_points_to_the_right()
    test_human_uses_human_distance_and_clamps_to_frame_width()
    test_car_on_right_side_shifts_avoidance_points_to_the_left()
    test_human_on_center_line_shifts_avoidance_points_to_the_left()
    test_explicit_human_distance_can_override_default()
    test_board_and_gold_do_not_create_avoidance_points_yet()
    test_board_flag_and_gold_center_and_car_points_are_collected_for_mst()
    test_board_flag_is_set_even_when_board_is_outside_start_end_band()
    test_build_avoidance_polygon_uses_old_and_new_top_bottom_points()
    print("obstacle recognition tests passed")

