#!/usr/bin/env python3

import sys
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main_centerline_shm import (
    apply_startup_prompts,
    build_display_frame,
    parse_args,
    ProspectXPublisher,
    tracking_band_y,
)


def sample_inputs():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    mask = np.zeros((120, 160), dtype=np.uint8)
    cv2.rectangle(mask, (20, 30), (60, 80), 255, -1)
    binary_result = {
        "mask": mask,
        "arrow_count": 2,
        "centers": [(30, 90), (45, 50)],
    }
    topology = {
        "selected_edges": [(0, 1)],
        "alternative_edges": [],
        "arrow_start_pt": (30, 110),
        "has_fork_point": False,
        "fork_point": (0, 0),
    }
    tracking = {
        "has_valid_path": True,
        "center_error": 0.0,
        "prospect_x": 80.0,
        "startline": 0,
        "endline": 0,
        "startline_point": (30, 90),
        "endline_point": (45, 50),
    }
    return frame, binary_result, topology, tracking


def test_original_mode_without_path_returns_raw_frame():
    frame, binary_result, topology, tracking = sample_inputs()

    display = build_display_frame(
        frame,
        binary_result,
        topology,
        tracking,
        display_mode="original",
        show_path=False,
    )

    assert np.array_equal(display, frame)


def test_binary_mode_returns_three_channel_binary_image():
    frame, binary_result, topology, tracking = sample_inputs()

    display = build_display_frame(
        frame,
        binary_result,
        topology,
        tracking,
        display_mode="binary",
        show_path=False,
    )

    assert display.shape == frame.shape
    assert tuple(display[40, 30]) == (255, 255, 255)
    assert tuple(display[0, 0]) == (0, 0, 0)


def test_overlay_mode_can_hide_path():
    frame, binary_result, topology, tracking = sample_inputs()

    with_path = build_display_frame(
        frame,
        binary_result,
        topology,
        tracking,
        display_mode="overlay",
        show_path=True,
    )
    without_path = build_display_frame(
        frame,
        binary_result,
        topology,
        tracking,
        display_mode="overlay",
        show_path=False,
    )

    assert np.any(with_path != without_path)
    assert np.array_equal(without_path, frame)


def test_startup_prompts_can_select_binary_and_hide_path():
    answers = iter(["3", "n", "y"])
    args = parse_args([])

    configured = apply_startup_prompts(
        args,
        argv=[],
        input_func=lambda _: next(answers),
        output_func=lambda _: None,
    )

    assert configured.display_mode == "binary"
    assert configured.hide_path is True
    assert configured.enable_model is True


def test_explicit_cli_display_args_skip_prompts():
    calls = []
    args = parse_args(["--display-mode", "original", "--hide-path", "--enable-model"])

    configured = apply_startup_prompts(
        args,
        argv=["--display-mode", "original", "--hide-path", "--enable-model"],
        input_func=lambda prompt: calls.append(prompt) or "1",
        output_func=lambda _: None,
    )

    assert configured.display_mode == "original"
    assert configured.hide_path is True
    assert configured.enable_model is True
    assert calls == []


class FakeMsg:
    def __init__(self):
        self.data = []


class FakePublisher:
    def __init__(self):
        self.messages = []

    def publish(self, msg):
        self.messages.append(list(msg.data))


class FakeNode:
    last_instance = None

    def __init__(self, name):
        self.name = name
        self.publisher = FakePublisher()
        self.destroyed = False
        FakeNode.last_instance = self

    def create_publisher(self, msg_type, topic, queue_size):
        self.msg_type = msg_type
        self.topic = topic
        self.queue_size = queue_size
        return self.publisher

    def destroy_node(self):
        self.destroyed = True


class FakeRclpy:
    def __init__(self):
        self.initialized = False
        self.shutdown_called = False

    def ok(self):
        return self.initialized

    def init(self):
        self.initialized = True

    def shutdown(self):
        self.shutdown_called = True
        self.initialized = False


def test_prospect_x_publisher_sends_rounded_value_like_last_mid_line():
    fake_rclpy = FakeRclpy()
    publisher = ProspectXPublisher(
        rclpy_module=fake_rclpy,
        node_cls=FakeNode,
        msg_cls=FakeMsg,
        output_func=lambda _: None,
    )

    assert publisher.enabled is True
    assert FakeNode.last_instance.name == "send_multi_data"
    assert FakeNode.last_instance.topic == "/to_TC264"

    assert publisher.publish(123.6) is True
    assert FakeNode.last_instance.publisher.messages == [[124]]

    publisher.close()
    assert FakeNode.last_instance.destroyed is True
    assert fake_rclpy.shutdown_called is True


def test_tracking_band_y_uses_previous_tracking_or_full_frame():
    assert tracking_band_y(None, 480) == (479, 0)
    assert tracking_band_y({"has_valid_path": False}, 480) == (479, 0)
    assert tracking_band_y(
        {
            "has_valid_path": True,
            "startline_point": (10, 400),
            "endline_point": (20, 120),
        },
        480,
    ) == (400, 120)


if __name__ == "__main__":
    test_original_mode_without_path_returns_raw_frame()
    test_binary_mode_returns_three_channel_binary_image()
    test_overlay_mode_can_hide_path()
    test_startup_prompts_can_select_binary_and_hide_path()
    test_explicit_cli_display_args_skip_prompts()
    test_tracking_band_y_uses_previous_tracking_or_full_frame()
    test_prospect_x_publisher_sends_rounded_value_like_last_mid_line()
    print("main centerline display tests passed")

