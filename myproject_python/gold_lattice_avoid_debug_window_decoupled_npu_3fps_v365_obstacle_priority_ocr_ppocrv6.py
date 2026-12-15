#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OpenCV local debug window for the OrangePi 417work Python vision pipeline.
It combines line following, optional car/human avoidance, optional gold chase,
and board-OCR path selection in one debug-friendly main program.

V3 avoidance changes:
- pre-entry stable reference seeding before junction avoidance;
- Frenet left-first hierarchical candidate selection;
- minimal sufficient left offset instead of maximum-left cost chasing;
- separate AVOID/HOLD/RECOVER target slew;
- --lattice-stop-enabled 0 also disables the internal STOP state.

V365 obstacle-priority changes:
- fresh car/human detections can request the existing Lattice state machine
  before the reference centerline is already blocked;
- while Lattice owns control, line safety/OCR/gold targets remain observable
  but cannot replace the Lattice target sent through the normal final chain.

V2 safety changes:
- absolute screen-coordinate left/right preference;
- hard candidate boundary validation with vehicle footprint;
- reference-line continuity lock during AVOID/HOLD/RECOVER;
- Lattice control priority over ordinary line emergency/lost-force while a safe plan exists.

Recommended location on OrangePi:
    /home/orangepi/Desktop/417work/myproject_python/gold_no_avoid_debug_window.py

Run:
    cd /home/orangepi/Desktop/417work/myproject_python
    python3 gold_no_avoid_debug_window.py

Keys:
    q / ESC : quit
    m       : toggle async/sync detector mode
    a       : toggle avoidance mode
    p       : pause / resume
    s       : save snapshot
    1       : overlay view
    2       : original view
    3       : binary view
"""

import argparse
import builtins
from collections import deque
import contextlib
import faulthandler
import html
import importlib.util
import json
import math
import os
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import re
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse
import webbrowser
from pathlib import Path
from types import SimpleNamespace


import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:
    Image = None
    ImageDraw = None
    ImageFont = None

from blue_arrow_binary import BLUE_BINARY_PARAM_SPECS
from tc264_uart_bridge import TC264UartBridge

faulthandler.enable(all_threads=True)

_QUIET_OUTPUT_LOCK = threading.Lock()
_RKNN_INIT_LOCK = threading.Lock()


DEFAULT_PROJECT_DIR = Path("/home/orangepi/Desktop/417work/myproject_python")
DEFAULT_PPOCR_DIR = Path("/home/orangepi/ppocr_clean")
DEFAULT_PPOCR_RKNN_DIR = Path(
    "/home/orangepi/Desktop/417work/"
    "Give-YT-OCR-PP-OCRv6-tiny-det-small-rec-rknn210"
)
TC264_PORT_DEFAULT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B21002409-if00"
TC264_AUTO_PORT_GLOBS = (
    ("/dev/serial/by-id", "usb-1a86_USB_Single_Serial_*"),
    ("/dev/serial/by-id", "usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_*"),
    ("/dev", "ttyACM*"),
    ("/dev", "ttyUSB*"),
)

# V2 low-speed validation baseline (keep OCR and Web enabled):
# --lattice-offsets=-150,-130,-110,-90,-70,-50,-30,-15,0,50,90
# --lattice-w-right-bias 6.0 --lattice-w-left-preference 2.5
# --lattice-left-preference-px 45 --lattice-max-out-ratio 0.05
# --lattice-edge-hard-margin 20 --lattice-vehicle-half-width 30
# --lattice-reference-lock-enabled 1 --lattice-reference-lock-alpha 0.50
# --lattice-reference-max-shift-px 18 --lattice-control-priority 1


# ---------------------------------------------------------------------------
# Tuning switchboard
# ---------------------------------------------------------------------------
# Keep the important behavior switches near the top so track-side tuning does
# not require hunting through the main loop.

# Gold chase switch at program start: 1 = chase gold, 0 = centerline only.
GOLD_ENABLED_DEFAULT = 1
GOLD_PULL_GAIN_DEFAULT = 0.25
GOLD_PULL_MAX_DEFAULT = 45

# 吃金币保守门槛：
# 1) GOLD_MST_INJECTION_ENABLED_DEFAULT:
#    0 = 金币不参与 MST 生成赛道折线，只在现有中线附近轻微拉拽；更稳。
#    1 = 把金币作为额外点塞进 MST，可能更积极，但赛道外金币会更容易把路径拽歪。
# 2) GOLD_REQUIRE_TRACK_SUPPORT_DEFAULT:
#    1 = 金币必须靠近当前选中的赛道路径才允许吃；0 = 不检查赛道支撑。
# 3) GOLD_TRACK_SUPPORT_MAX_DISTANCE_DEFAULT:
#    金币中心到当前赛道路径的最大允许距离，单位 px；越小越保守。
GOLD_MST_INJECTION_ENABLED_DEFAULT = 0
GOLD_REQUIRE_TRACK_SUPPORT_DEFAULT = 1
GOLD_TRACK_SUPPORT_MAX_DISTANCE_DEFAULT = 55

# Obstacle avoidance switch: 1 = car/human can enter avoidance mode, 0 = only
# display detections. The safe x band below is an obstacle-zone test: avoidance
# stays active while a car/human overlaps that band. It is not a TC264 target
# clamp; the final target output band is controlled by --target-x-min/max.
AVOIDANCE_ENABLED_DEFAULT = 1
AVOIDANCE_SAFE_MIN_X_DEFAULT = 150
AVOIDANCE_SAFE_MAX_X_DEFAULT = 500
AVOIDANCE_HOLD_SECONDS_DEFAULT = 1.35
AVOIDANCE_EXIT_STABLE_SECONDS_DEFAULT = 0.45
AVOIDANCE_LOST_RECOVERY_SECONDS_DEFAULT = 0.0
AVOIDANCE_CAR_DISTANCE_DEFAULT = 370
AVOIDANCE_HUMAN_DISTANCE_DEFAULT = 190
AVOIDANCE_OBSTACLE_BAND_MARGIN_DEFAULT = 230
AVOIDANCE_CAR_COLLISION_MARGIN_X_DEFAULT = 150
AVOIDANCE_CAR_COLLISION_MARGIN_Y_DEFAULT = 80

# 避障强度参数：
# 1) AVOIDANCE_TARGET_ASSIST_ENABLED_DEFAULT:
#    1 = 识别到车/人并进入避障模式后，直接把 target 往障碍反方向拉；0 = 只靠 MST 绕障点。
# 2) AVOIDANCE_TARGET_ASSIST_GAIN_DEFAULT:
#    避障目标混合比例，1.0 = 基本直接打到避障目标，0.5 = 和原巡线目标折中。
# 3) AVOIDANCE_ESCAPE_MARGIN_DEFAULT:
#    避障目标越过安全区边界的额外像素；例如安全区 200..440，向右避障目标约为 440+margin。
# 4) AVOIDANCE_TARGET_SLEW_PX_DEFAULT:
#    避障期间允许 target 每帧最大变化量，通常要比普通巡线更大，否则来不及躲。
# 5) AVOIDANCE_RETURN_ENABLED_DEFAULT:
#    障碍消失后仍处在避障保持/恢复阶段时，主动往反方向回线，避免绕完后直走。
# 6) AVOIDANCE_RETURN_MARGIN_DEFAULT:
#    回线目标越过安全区另一侧边界的像素；越大回线越果断，但太大会甩。
# 7) AVOIDANCE_RETURN_GAIN_DEFAULT:
#    回线目标混合比例，只在障碍消失后的 return 阶段生效。
AVOIDANCE_TARGET_ASSIST_ENABLED_DEFAULT = 1
AVOIDANCE_TARGET_ASSIST_GAIN_DEFAULT = 0.52
AVOIDANCE_ESCAPE_MARGIN_DEFAULT = 135
AVOIDANCE_TARGET_SLEW_PX_DEFAULT = 120
AVOIDANCE_RETURN_ENABLED_DEFAULT = 1
AVOIDANCE_RETURN_MARGIN_DEFAULT = 18
AVOIDANCE_RETURN_GAIN_DEFAULT = 0.16

# Global lost-line recovery: when the line disappears, keep steering toward the
# last reliable line target instead of only doing that inside avoidance mode.
LOST_LINE_RECOVERY_ENABLED_DEFAULT = 1

# 丢失路径回归补偿参数：
# 1) LOST_LINE_RECOVERY_COMP_ENABLED_DEFAULT:
#    1 = 丢线后在“上一次可靠中线”的基础上，额外往画面中心拉回；0 = 只保持上一次可靠中线。
# 2) LOST_LINE_RECOVERY_COMP_GAIN_DEFAULT:
#    拉回增益，公式近似为 compensation = gain * (320 - target)，值越大回归越积极。
# 3) LOST_LINE_RECOVERY_COMP_MAX_DEFAULT:
#    单帧最大补偿像素，防止丢线瞬间目标大跳。
# 4) LOST_LINE_RECOVERY_COMP_RAMP_SECONDS_DEFAULT:
#    渐进增强时间，单位是秒；丢线刚开始补偿为 0，经过这段时间后补偿达到满强度。
# 5) LOST_LINE_RECOVERY_FORCE_CENTER_SECONDS_DEFAULT:
#    丢线超过这段时间后，不再相信旧路径，直接把目标压回画面中心；0 = 关闭强回中。
# 6) LOST_LINE_RECOVERY_TARGET_SLEW_PX_DEFAULT:
#    丢线期间允许 target 每帧最大变化量，防止普通限速让回归动作太慢。
# 7) LOST_LINE_RECOVERY_SUPPRESS_QUADRATIC_DEFAULT:
#    丢线时是否屏蔽动态二次补偿，避免回中目标又被额外偏移推走。
# 8) LOST_LINE_RECOVERY_SUPPRESS_OCR_BIAS_DEFAULT:
#    丢线时是否屏蔽 OCR 右转辅助偏置，避免找线时还继续保持选路偏置。
LOST_LINE_RECOVERY_COMP_ENABLED_DEFAULT = 1
LOST_LINE_RECOVERY_COMP_GAIN_DEFAULT = 1
LOST_LINE_RECOVERY_COMP_MAX_DEFAULT = 100
LOST_LINE_RECOVERY_COMP_RAMP_SECONDS_DEFAULT = 0.60
LOST_LINE_RECOVERY_FORCE_CENTER_SECONDS_DEFAULT = 0
LOST_LINE_RECOVERY_TARGET_SLEW_PX_DEFAULT = 50
LOST_LINE_RECOVERY_SUPPRESS_QUADRATIC_DEFAULT = 1
LOST_LINE_RECOVERY_SUPPRESS_OCR_BIAS_DEFAULT = 1

# 巡线目标紧急保护：
# 视觉还没完全丢线，但 prospect_x 已经明显偏到一侧时，直接绕过
# jump_clip / filt / hold，把目标快速打到对应方向，防止上位机把危险目标滤回中间。
LINE_EMERGENCY_ENABLED_DEFAULT = 1
LINE_EMERGENCY_CENTER_ERROR_DEFAULT = 180
LINE_EMERGENCY_RIGHT_PROSPECT_X_DEFAULT = 540
LINE_WARNING_RIGHT_PROSPECT_X_DEFAULT = 520
LINE_EMERGENCY_RIGHT_TARGET_X_DEFAULT = 600
LINE_WARNING_RIGHT_TARGET_X_DEFAULT = 540
LINE_EMERGENCY_LEFT_PROSPECT_X_DEFAULT = 120
LINE_EMERGENCY_LEFT_TARGET_X_DEFAULT = 40
LINE_LOST_FORCE_ENABLED_DEFAULT = 1
LINE_LOST_FORCE_TARGET_X_DEFAULT = 600
TARGET_CHAIN_DEBUG_DEFAULT = 1

# Board OCR: while a board is visible, run RKNN OCR continuously and use
# its latest direction to choose the path. Board gone means normal path.
BOARD_OCR_ENABLED_DEFAULT = 1
BOARD_OCR_MIN_SCORE_DEFAULT = 0.35
BOARD_OCR_STRIDE_DEFAULT = 2
BOARD_OCR_RKNN_CORE_DEFAULT = 0
BOARD_OCR_LOST_HOLD_ENABLED_DEFAULT = 1
BOARD_OCR_LOST_HOLD_SECONDS_DEFAULT = 1.20
BOARD_OCR_CURVE_HOLD_ENABLED_DEFAULT = 1
BOARD_OCR_CURVE_EXIT_CENTER_ERROR_DEFAULT = 25
BOARD_OCR_CURVE_EXIT_TARGET_ERROR_DEFAULT = 25
BOARD_OCR_CURVE_EXIT_STABLE_SECONDS_DEFAULT = 0.30

# OCR 选路辅助：
# 识别到右路后，只切换 MST 的 main_path 有时不够，因为旧路径滤波、目标限速、
# 丢线回归补偿会继续把 target 拉回中间。下面这些参数只在 OCR 选路期间生效。
BOARD_OCR_PATH_ASSIST_ENABLED_DEFAULT = 1
BOARD_OCR_RIGHT_TARGET_BIAS_DEFAULT = 95
BOARD_OCR_RESET_FILTER_ON_PATH_CHANGE_DEFAULT = 1
BOARD_OCR_SUPPRESS_LOST_COMP_DEFAULT = 1
BOARD_OCR_DIRECTION_TRUST_SECONDS_DEFAULT = 1.50

# Legacy OCR busy arguments are accepted for old run commands, but ignored.
BOARD_OCR_UART_FLAG_ENABLED_DEFAULT = 1
BOARD_OCR_BUSY_TARGET_HOLD_SECONDS_DEFAULT = 0.0

# Traffic-light stop overlay: this is a final send-layer override only. It does
# not change line/OCR/avoidance/gold target generation.
TRAFFIC_STOP_ENABLED_DEFAULT = 1
TRAFFIC_STOP_MIN_SCORE_DEFAULT = 0.7
TRAFFIC_STOP_HOLD_SECONDS_DEFAULT = 0.30
TRAFFIC_STOP_RELEASE_ON_GREEN_DEFAULT = 1
TRAFFIC_STOP_COMMAND_DEFAULT = 700

# Orange recognition ROI: 1 = only centers inside this region join MST.
RECOGNITION_ROI_ENABLED_DEFAULT = 1
RECOGNITION_ROI_TOP_Y_DEFAULT = 250
RECOGNITION_ROI_TOP_LEFT_RATIO_DEFAULT = 0.14
RECOGNITION_ROI_TOP_RIGHT_RATIO_DEFAULT = 0.88
RECOGNITION_ROI_BOTTOM_LEFT_RATIO_DEFAULT = 0.00
RECOGNITION_ROI_BOTTOM_RIGHT_RATIO_DEFAULT = 1.00
BOTTOM_IGNORE_ENABLED_DEFAULT = 1
BOTTOM_IGNORE_CENTER_X_DEFAULT = 320
BOTTOM_IGNORE_HALF_WIDTH_DEFAULT = 80
BOTTOM_IGNORE_HEIGHT_DEFAULT = 85


def ensure_project_path(project_dir):
    project_dir = Path(project_dir)
    if str(project_dir) not in sys.path:
        sys.path.insert(0, str(project_dir))
    return project_dir


def import_pipeline(project_dir):
    ensure_project_path(project_dir)
    from binary_center_pipeline import extract_binary_centers
    from centerline_pipeline import CenterlineTracker
    from mst_pipeline import build_mst_topology
    from obstacle_recognition_dual_npu import (
        ObstacleRecognizer,
        collect_obstacle_mst_points,
        process_avoidance_detections,
    )
    from shm_frame_source_dual_npu import SHM_NAME, SharedMemoryFrameSource
    from visualize_centerline import draw_centerline_overlay

    return {
        "extract_binary_centers": extract_binary_centers,
        "CenterlineTracker": CenterlineTracker,
        "build_mst_topology": build_mst_topology,
        "ObstacleRecognizer": ObstacleRecognizer,
        "collect_obstacle_mst_points": collect_obstacle_mst_points,
        "process_avoidance_detections": process_avoidance_detections,
        "SHM_NAME": SHM_NAME,
        "SharedMemoryFrameSource": SharedMemoryFrameSource,
        "draw_centerline_overlay": draw_centerline_overlay,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="One-file OpenCV debug window for centerline, avoidance, gold, and board OCR."
    )
    parser.add_argument("--project-dir", default=str(DEFAULT_PROJECT_DIR))
    parser.add_argument("--shm-name", default=None)
    parser.add_argument("--startline", type=int, default=0)
    parser.add_argument("--endline", type=int, default=0)
    parser.add_argument(
        "--main-path",
        choices=("normal", "loop", "auto"),
        default="normal",
    )
    parser.add_argument(
        "--display-mode",
        choices=("overlay", "original", "binary"),
        default="overlay",
    )
    parser.add_argument("--hide-path", action="store_true")
    parser.add_argument("--no-model", action="store_true", help="start without RKNN model")
    parser.add_argument("--model-threshold", type=float, default=0.35)
    parser.add_argument("--model-core", type=int, default=0)
    parser.add_argument("--model-tpes", type=int, default=1)
    parser.add_argument(
        "--traffic-stop-enabled",
        type=int,
        choices=(0, 1),
        default=TRAFFIC_STOP_ENABLED_DEFAULT,
        help="1 enables final target_x=700 override for red/yellow traffic lights",
    )
    parser.add_argument(
        "--traffic-stop-min-score",
        type=float,
        default=TRAFFIC_STOP_MIN_SCORE_DEFAULT,
        help="minimum score for light_red/light_yellow/light_green traffic stop logic",
    )
    parser.add_argument(
        "--traffic-stop-hold-seconds",
        type=float,
        default=TRAFFIC_STOP_HOLD_SECONDS_DEFAULT,
        help="seconds to keep sending stop after red/yellow disappears",
    )
    parser.add_argument(
        "--traffic-stop-release-on-green",
        type=int,
        choices=(0, 1),
        default=TRAFFIC_STOP_RELEASE_ON_GREEN_DEFAULT,
        help="1 releases a held traffic stop immediately when light_green is detected",
    )
    parser.add_argument(
        "--traffic-stop-command",
        type=int,
        default=TRAFFIC_STOP_COMMAND_DEFAULT,
        help="target_x value sent to TC264 for traffic-light stop",
    )
    parser.add_argument(
        "--avoidance-enabled",
        type=int,
        choices=(0, 1),
        default=AVOIDANCE_ENABLED_DEFAULT,
        help="1 lets car/human detections enter avoidance mode; 0 displays them only",
    )
    parser.add_argument(
        "--avoidance-planner",
        choices=("legacy", "lattice"),
        default="lattice",
        help="legacy uses the old avoidance_points/assist logic; lattice uses reference-line Frenet/Lattice planning",
    )
    parser.add_argument("--lattice-enabled", type=int, choices=(0, 1), default=1)
    parser.add_argument("--lattice-debug", type=int, choices=(0, 1), default=1)
    parser.add_argument("--lattice-offsets", default="-220,-180,-140,-100,-60,-20,0,80,140")
    parser.add_argument("--lattice-lookahead-ratio", type=float, default=0.55)
    parser.add_argument("--lattice-path-points", type=int, default=18)
    parser.add_argument("--lattice-follow-index", type=int, default=8)
    parser.add_argument("--lattice-horizon-steps", type=int, default=6)
    parser.add_argument("--lattice-human-base-expand", type=float, default=75.0)
    parser.add_argument("--lattice-car-base-expand", type=float, default=60.0)
    parser.add_argument("--lattice-stone-base-expand", type=float, default=65.0)
    parser.add_argument("--lattice-human-uncertainty", type=float, default=12.0)
    parser.add_argument("--lattice-car-uncertainty", type=float, default=4.0)
    parser.add_argument("--lattice-stone-uncertainty", type=float, default=2.0)
    parser.add_argument("--lattice-min-merge-gap", type=float, default=120.0)
    parser.add_argument("--lattice-w-obs", type=float, default=10.0)
    parser.add_argument("--lattice-w-line", type=float, default=1.0)
    parser.add_argument("--lattice-w-smooth", type=float, default=2.0)
    parser.add_argument("--lattice-w-edge", type=float, default=3.0)
    parser.add_argument(
        "--lattice-w-right-bias",
        type=float,
        default=1.2,
        help="absolute screen-right candidate penalty; uses candidate follow_x, not Frenet d_end",
    )
    parser.add_argument(
        "--lattice-w-left-preference",
        type=float,
        default=2.5,
        help="soft preference for candidates left of image center during avoidance; 0 disables",
    )
    parser.add_argument(
        "--lattice-left-preference-px",
        type=float,
        default=45.0,
        help="preferred candidate follow point is this many pixels left of image center",
    )
    parser.add_argument("--lattice-w-switch", type=float, default=4.0)
    parser.add_argument("--lattice-w-recover", type=float, default=1.5)
    parser.add_argument(
        "--lattice-max-out-ratio",
        type=float,
        default=0.05,
        help="hard invalidation threshold for vehicle-footprint path points outside image",
    )
    parser.add_argument(
        "--lattice-edge-hard-margin",
        type=float,
        default=20.0,
        help="hard image-edge margin in pixels, added to vehicle half width for near path",
    )
    parser.add_argument(
        "--lattice-vehicle-half-width",
        type=float,
        default=30.0,
        help="vehicle half width in preview pixels for hard boundary checking",
    )
    parser.add_argument(
        "--lattice-near-hard-ratio",
        type=float,
        default=0.55,
        help="near fraction of candidate path where any hard-edge violation invalidates it",
    )
    parser.add_argument(
        "--lattice-reference-lock-enabled",
        type=int,
        choices=(0, 1),
        default=1,
        help="stabilize reference line during AVOID/HOLD/RECOVER to prevent branch jumps",
    )
    parser.add_argument(
        "--lattice-reference-lock-alpha",
        type=float,
        default=0.50,
        help="reference-line continuity update gain during avoidance; smaller locks more strongly",
    )
    parser.add_argument(
        "--lattice-reference-max-shift-px",
        type=float,
        default=18.0,
        help="maximum per-update x shift accepted by locked reference line",
    )
    parser.add_argument(
        "--lattice-control-priority",
        type=int,
        choices=(0, 1),
        default=1,
        help="while Lattice owns AVOID/HOLD/RECOVER, suppress ordinary line direct overrides",
    )
    parser.add_argument(
        "--lattice-obstacle-priority-enabled",
        type=int,
        choices=(0, 1),
        default=1,
        help="let fresh near car/human detections request the existing Lattice state machine",
    )
    parser.add_argument(
        "--lattice-car-priority-y-ratio",
        type=float,
        default=0.30,
        help="car box bottom y/frame_height threshold for immediate Lattice request",
    )
    parser.add_argument(
        "--lattice-human-priority-y-ratio",
        type=float,
        default=0.27,
        help="human box bottom y/frame_height threshold for immediate Lattice request",
    )
    parser.add_argument(
        "--lattice-left-first-enabled",
        type=int,
        choices=(0, 1),
        default=1,
        help="hierarchical Frenet selection: safe left first, then center, then right fallback",
    )
    parser.add_argument(
        "--lattice-left-min-offset-px",
        type=float,
        default=25.0,
        help="minimum absolute negative Frenet offset used for a left avoidance candidate",
    )
    parser.add_argument(
        "--lattice-side-center-epsilon-px",
        type=float,
        default=12.0,
        help="absolute Frenet offset treated as center candidate",
    )
    parser.add_argument(
        "--lattice-preentry-reference-enabled",
        type=int,
        choices=(0, 1),
        default=1,
        help="seed avoidance reference from the most recent stable pre-obstacle centerline",
    )
    parser.add_argument(
        "--lattice-stable-reference-alpha",
        type=float,
        default=0.35,
        help="normal-mode smoothing gain for the pre-entry stable reference",
    )
    parser.add_argument(
        "--lattice-avoid-slew-px",
        type=float,
        default=76.0,
        help="target_x max change per planner update in AVOID/CHAIN_AVOID",
    )
    parser.add_argument(
        "--lattice-hold-slew-px",
        type=float,
        default=62.0,
        help="target_x max change per planner update in HOLD",
    )
    parser.add_argument(
        "--lattice-recover-slew-px",
        type=float,
        default=48.0,
        help="target_x max change per planner update in RECOVER/BOUNDARY_RECOVER",
    )
    parser.add_argument(
        "--lattice-track-keepalive-seconds",
        type=float,
        default=0.60,
        help="keep a missed obstacle track active for this long before marking stale",
    )
    parser.add_argument(
        "--lattice-track-delete-seconds",
        type=float,
        default=1.10,
        help="delete an obstacle track after this age",
    )
    parser.add_argument("--lattice-slow-cost", type=float, default=3.5)
    parser.add_argument("--lattice-stop-cost", type=float, default=8.0)
    parser.add_argument("--lattice-near-y-ratio", type=float, default=0.78)
    parser.add_argument("--lattice-emergency-y-ratio", type=float, default=0.90)
    parser.add_argument("--lattice-hold-frames", type=int, default=10)
    parser.add_argument("--lattice-safe-frames", type=int, default=4)
    parser.add_argument("--lattice-switch-penalty", type=float, default=4.0)
    parser.add_argument("--lattice-target-slew-px", type=float, default=45.0)
    parser.add_argument("--lattice-stop-enabled", type=int, choices=(0, 1), default=1)
    parser.add_argument("--lattice-stop-command", type=int, default=700)
    parser.add_argument("--detector-worker-enabled", type=int, choices=(0, 1), default=1)
    parser.add_argument(
        "--detector-worker-type",
        choices=("thread", "process"),
        default="thread",
        help="thread is supported now; process is accepted and falls back to thread",
    )
    parser.add_argument("--detector-rknn-core", type=int, default=0)
    parser.add_argument(
        "--detector-rknn-core-mask",
        default="0,1",
        help="comma-separated RK3588 NPU cores for parallel detector runtimes",
    )
    parser.add_argument("--detector-max-age-ms", type=float, default=180.0)
    parser.add_argument("--detector-input-queue-size", type=int, default=1)
    parser.add_argument("--detector-stride", type=int, default=1)
    parser.add_argument(
        "--detector-feed-poll-ms",
        type=float,
        default=0.5,
        help="independent shared-memory detector feeder polling interval in milliseconds",
    )
    parser.add_argument(
        "--detector-init-timeout-seconds",
        type=float,
        default=30.0,
        help="maximum time to wait for detector RKNN runtimes to finish initialization",
    )
    parser.add_argument(
        "--detector-stop-timeout-seconds",
        type=float,
        default=5.0,
        help="maximum time to wait for detector feeder/workers during dynamic shutdown",
    )
    parser.add_argument(
        "--detector-retry-seconds",
        type=float,
        default=2.0,
        help="delay before retrying a failed asynchronous detector initialization",
    )
    parser.add_argument("--ocr-worker-enabled", type=int, choices=(0, 1), default=1)
    parser.add_argument("--ocr-rknn-core", type=int, default=2)
    parser.add_argument("--planner-hz-limit", type=float, default=40.0)
    parser.add_argument("--display-stride", type=int, default=1)
    parser.add_argument("--web-update-stride", type=int, default=1)
    parser.add_argument("--avoidance-area-threshold", type=float, default=200.0)
    parser.add_argument("--car-distance", type=int, default=AVOIDANCE_CAR_DISTANCE_DEFAULT)
    parser.add_argument("--human-distance", type=int, default=AVOIDANCE_HUMAN_DISTANCE_DEFAULT)
    parser.add_argument(
        "--avoidance-safe-min-x",
        type=int,
        default=AVOIDANCE_SAFE_MIN_X_DEFAULT,
        help="left edge of the obstacle safety zone; avoidance stays active while an obstacle overlaps this x band",
    )
    parser.add_argument(
        "--avoidance-safe-max-x",
        type=int,
        default=AVOIDANCE_SAFE_MAX_X_DEFAULT,
        help="right edge of the obstacle safety zone; this is not a target_x clamp",
    )
    parser.add_argument(
        "--avoidance-hold-seconds",
        type=float,
        default=AVOIDANCE_HOLD_SECONDS_DEFAULT,
        help="seconds to keep avoidance mode after the obstacle disappears",
    )
    parser.add_argument(
        "--avoidance-exit-stable-seconds",
        type=float,
        default=AVOIDANCE_EXIT_STABLE_SECONDS_DEFAULT,
        help="valid line must stay visible this long before avoidance mode exits",
    )
    parser.add_argument(
        "--avoidance-lost-recovery-seconds",
        type=float,
        default=AVOIDANCE_LOST_RECOVERY_SECONDS_DEFAULT,
        help="max seconds to keep recovery steering while line is lost; 0 keeps it until the line returns",
    )
    parser.add_argument(
        "--avoidance-target-assist-enabled",
        type=int,
        choices=(0, 1),
        default=AVOIDANCE_TARGET_ASSIST_ENABLED_DEFAULT,
        help="避障目标辅助开关：1=避障期间直接把 target 往障碍反方向拉，0=只靠 MST 绕障点",
    )
    parser.add_argument(
        "--avoidance-target-assist-gain",
        type=float,
        default=AVOIDANCE_TARGET_ASSIST_GAIN_DEFAULT,
        help="避障目标混合比例：1=直接打到避障目标，0.5=和原巡线目标折中",
    )
    parser.add_argument(
        "--avoidance-escape-margin",
        type=float,
        default=AVOIDANCE_ESCAPE_MARGIN_DEFAULT,
        help="避障目标越过安全区边界的额外像素，越大避障越猛",
    )
    parser.add_argument(
        "--avoidance-target-slew-px",
        type=int,
        default=AVOIDANCE_TARGET_SLEW_PX_DEFAULT,
        help="避障期间每帧 target_x 最大变化量，通常要大于 --target-slew-px",
    )
    parser.add_argument(
        "--avoidance-return-enabled",
        type=int,
        choices=(0, 1),
        default=AVOIDANCE_RETURN_ENABLED_DEFAULT,
        help="1=障碍消失后按反方向主动回线，0=避障后只靠普通巡线/丢线恢复",
    )
    parser.add_argument(
        "--avoidance-return-margin",
        type=float,
        default=AVOIDANCE_RETURN_MARGIN_DEFAULT,
        help="避障回线目标越过安全区另一侧边界的像素，越大回线越果断",
    )
    parser.add_argument(
        "--avoidance-return-gain",
        type=float,
        default=AVOIDANCE_RETURN_GAIN_DEFAULT,
        help="避障回线目标混合比例，只在障碍消失后的 return 阶段生效",
    )
    parser.add_argument(
        "--lost-line-recovery-enabled",
        type=int,
        choices=(0, 1),
        default=LOST_LINE_RECOVERY_ENABLED_DEFAULT,
        help="1 uses the last reliable line target whenever the track is lost; 0 falls back to center",
    )
    parser.add_argument(
        "--lost-line-recovery-comp-enabled",
        type=int,
        choices=(0, 1),
        default=LOST_LINE_RECOVERY_COMP_ENABLED_DEFAULT,
        help="丢线回归补偿开关：1=在上次可靠中线基础上往画面中心拉回，0=不加补偿",
    )
    parser.add_argument(
        "--lost-line-recovery-comp-gain",
        type=float,
        default=LOST_LINE_RECOVERY_COMP_GAIN_DEFAULT,
        help="丢线回归补偿增益：补偿约等于 gain * (320 - target)，越大回中心越快",
    )
    parser.add_argument(
        "--lost-line-recovery-comp-max",
        type=float,
        default=LOST_LINE_RECOVERY_COMP_MAX_DEFAULT,
        help="丢线回归单帧最大补偿像素，限制目标突变",
    )
    parser.add_argument(
        "--lost-line-recovery-comp-ramp-seconds",
        type=float,
        default=LOST_LINE_RECOVERY_COMP_RAMP_SECONDS_DEFAULT,
        help="丢线回归补偿渐进增强时间，单位秒；0=立即满强度",
    )
    parser.add_argument(
        "--lost-line-recovery-force-center-seconds",
        type=float,
        default=LOST_LINE_RECOVERY_FORCE_CENTER_SECONDS_DEFAULT,
        help="丢线超过该时间后强制把 target_x 拉回画面中心；单位秒，0=关闭",
    )
    parser.add_argument(
        "--lost-line-recovery-target-slew-px",
        type=int,
        default=LOST_LINE_RECOVERY_TARGET_SLEW_PX_DEFAULT,
        help="丢线期间每帧 target_x 最大变化量，通常要大于 --target-slew-px",
    )
    parser.add_argument(
        "--lost-line-recovery-suppress-quadratic",
        type=int,
        choices=(0, 1),
        default=LOST_LINE_RECOVERY_SUPPRESS_QUADRATIC_DEFAULT,
        help="1=丢线期间不叠加动态二次补偿，0=保持原来的二次补偿",
    )
    parser.add_argument(
        "--lost-line-recovery-suppress-ocr-bias",
        type=int,
        choices=(0, 1),
        default=LOST_LINE_RECOVERY_SUPPRESS_OCR_BIAS_DEFAULT,
        help="1=丢线期间不叠加 OCR 右转偏置，0=保持 OCR 偏置",
    )
    parser.add_argument(
        "--car-collision-width-ratio",
        type=float,
        default=1.0 / 3.0,
        help="only the middle part of a car box is treated as collision area",
    )
    parser.add_argument(
        "--obstacle-band-margin",
        type=int,
        default=AVOIDANCE_OBSTACLE_BAND_MARGIN_DEFAULT,
        help="extra vertical pixels around the start/end band for car/human avoidance",
    )
    parser.add_argument(
        "--car-collision-margin-x",
        type=int,
        default=AVOIDANCE_CAR_COLLISION_MARGIN_X_DEFAULT,
        help="extra horizontal safety pixels around the car middle collision zone",
    )
    parser.add_argument(
        "--car-collision-margin-y",
        type=int,
        default=AVOIDANCE_CAR_COLLISION_MARGIN_Y_DEFAULT,
        help="extra vertical safety pixels around the car middle collision zone",
    )
    parser.add_argument("--preferred-branch", type=int, default=-1)
    parser.add_argument("--window-name", default="417work gold no-avoid debug")
    parser.add_argument("--snapshot", default="gold_no_avoid_snapshot.png")
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--no-window", action="store_true", help="do not open cv2.imshow; useful for web-only preview")
    parser.add_argument(
        "--web-preview",
        action="store_true",
        default=True,
        help="serve final display frame and tuning page on the web port",
    )
    parser.add_argument(
        "--no-web-preview",
        dest="web_preview",
        action="store_false",
        help="disable the 8090 tuning web page",
    )
    parser.add_argument("--web-host", default="0.0.0.0")
    parser.add_argument("--web-port", type=int, default=8090)
    parser.add_argument("--web-path", default="/gold_debug")
    parser.add_argument("--web-quality", type=int, default=50)
    parser.add_argument(
        "--web-open-browser",
        type=int,
        choices=(0, 1),
        default=1,
        help="1=try to open the tuning web page on the local desktop when DISPLAY is available",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        choices=(0, 1),
        default=0,
        help="1 restores INFO/WARN/debug prints; default only prints tuning URL and TC264_TX",
    )
    for name, label, value_type, default, low, high, step in BLUE_BINARY_PARAM_SPECS:
        parser.add_argument(
            "--" + name.replace("_", "-"),
            type=value_type,
            default=default,
            help=f"{label}; range {low}..{high}; step {step}",
        )
    parser.add_argument(
        "--tc264-port",
        default=TC264_PORT_DEFAULT,
        help="serial port connected to TC264",
    )
    parser.add_argument(
        "--tc264-auto-port",
        type=int,
        choices=(0, 1),
        default=1,
        help="1=if --tc264-port is missing, auto-pick an existing USB serial port; 0=only use --tc264-port",
    )
    parser.add_argument("--tc264-baudrate", type=int, default=115200)
    parser.add_argument("--no-tc264-uart", action="store_true", help="disable direct TC264 UART output")
    parser.add_argument("--tc264-rx-only", action="store_true", help="only receive TC264 feedback; do not send target_x")
    parser.add_argument("--tc264-print-every", type=int, default=10)
    parser.add_argument(
        "--line-target-mode",
        choices=("lookahead", "average"),
        default="lookahead",
        help="lookahead uses a near forward path point; average uses the original whole-path prospect_x",
    )
    parser.add_argument(
        "--line-lookahead-y",
        type=int,
        default=55,
        help="lookahead pixels upward from the nearest path point; smaller turns later, larger turns earlier",
    )
    parser.add_argument(
        "--line-lookahead-window",
        type=int,
        default=3,
        help="number of nearby path points averaged around the lookahead point",
    )
    parser.add_argument(
        "--target-x-quadratic-offset-a",
        type=float,
        default=0.000,
        help="a in dynamic offset: a * (target - center)^2 + bias; 0 keeps only bias",
    )
    parser.add_argument(
        "--target-x-quadratic-offset-bias",
        type=float,
        default=0,
        help="bias in quadratic offset: a * (target - center)^2 + bias",
    )
    parser.add_argument(
        "--target-x-quadratic-offset-limit",
        type=int,
        default=0,
        help="max absolute quadratic target_x offset in pixels; 0 disables this clamp",
    )
    parser.add_argument(
        "--target-x-min",
        type=int,
        default=0,
        help="minimum target_x sent to TC264 after all steering logic",
    )
    parser.add_argument(
        "--target-x-max",
        type=int,
        default=640,
        help="maximum target_x sent to TC264 after all steering logic",
    )
    parser.add_argument(
        "--line-target-filter-alpha",
        type=float,
        default=0.35,
        help="low-pass filter for line target; smaller is smoother but slower",
    )
    parser.add_argument(
        "--line-target-jump-reject-px",
        type=int,
        default=100,
        help="clip sudden raw line-target jumps before filtering; 0 disables clipping",
    )
    parser.add_argument(
        "--line-target-max-offset",
        type=int,
        default=320,
        help="max line target offset from image center before final target-x offset; 320 gives a 0..640 band on 640-wide frames; 0 disables this pre-clamp",
    )
    parser.add_argument(
        "--line-emergency-enabled",
        type=int,
        choices=(0, 1),
        default=LINE_EMERGENCY_ENABLED_DEFAULT,
        help="1=prospect_x明显偏边时跳过jump_clip/filt/hold并强制给救线target",
    )
    parser.add_argument(
        "--line-emergency-center-error",
        type=float,
        default=LINE_EMERGENCY_CENTER_ERROR_DEFAULT,
        help="触发强右/强左修正所需的最小abs(center_error)，单位像素",
    )
    parser.add_argument(
        "--line-emergency-right-prospect-x",
        type=float,
        default=LINE_EMERGENCY_RIGHT_PROSPECT_X_DEFAULT,
        help="prospect_x超过该值时直接强右拉",
    )
    parser.add_argument(
        "--line-warning-right-prospect-x",
        type=float,
        default=LINE_WARNING_RIGHT_PROSPECT_X_DEFAULT,
        help="prospect_x超过该值但未到强右阈值时提前右拉",
    )
    parser.add_argument(
        "--line-emergency-right-target-x",
        type=float,
        default=LINE_EMERGENCY_RIGHT_TARGET_X_DEFAULT,
        help="强右拉时直接使用的target_x",
    )
    parser.add_argument(
        "--line-warning-right-target-x",
        type=float,
        default=LINE_WARNING_RIGHT_TARGET_X_DEFAULT,
        help="提前右拉时直接使用的target_x",
    )
    parser.add_argument(
        "--line-emergency-left-prospect-x",
        type=float,
        default=LINE_EMERGENCY_LEFT_PROSPECT_X_DEFAULT,
        help="prospect_x低于该值时直接强左拉",
    )
    parser.add_argument(
        "--line-emergency-left-target-x",
        type=float,
        default=LINE_EMERGENCY_LEFT_TARGET_X_DEFAULT,
        help="强左拉时直接使用的target_x",
    )
    parser.add_argument(
        "--line-lost-force-enabled",
        type=int,
        choices=(0, 1),
        default=LINE_LOST_FORCE_ENABLED_DEFAULT,
        help="1=完全丢线后直接发送line-lost-force-target-x",
    )
    parser.add_argument(
        "--line-lost-force-target-x",
        type=float,
        default=LINE_LOST_FORCE_TARGET_X_DEFAULT,
        help="完全丢线后的强制target_x，当前用于优先验证右侧出线救回",
    )
    parser.add_argument(
        "--target-chain-debug",
        type=int,
        choices=(0, 1),
        default=TARGET_CHAIN_DEBUG_DEFAULT,
        help="1=发送TC264前打印raw/prospect/clip/filt/final/sent完整链路",
    )
    parser.add_argument(
        "--recognition-roi-enabled",
        type=int,
        choices=(0, 1),
        default=RECOGNITION_ROI_ENABLED_DEFAULT,
        help="1 filters MST centers to the orange recognition ROI; 0 uses the full frame",
    )
    parser.add_argument(
        "--recognition-roi-top-y",
        type=int,
        default=RECOGNITION_ROI_TOP_Y_DEFAULT,
        help="orange ROI top y; larger ignores more far-away upper-frame detections",
    )
    parser.add_argument(
        "--recognition-roi-top-left-ratio",
        type=float,
        default=RECOGNITION_ROI_TOP_LEFT_RATIO_DEFAULT,
        help="orange ROI top-left x ratio of frame width",
    )
    parser.add_argument(
        "--recognition-roi-top-right-ratio",
        type=float,
        default=RECOGNITION_ROI_TOP_RIGHT_RATIO_DEFAULT,
        help="orange ROI top-right x ratio of frame width",
    )
    parser.add_argument(
        "--recognition-roi-bottom-left-ratio",
        type=float,
        default=RECOGNITION_ROI_BOTTOM_LEFT_RATIO_DEFAULT,
        help="orange ROI bottom-left x ratio of frame width",
    )
    parser.add_argument(
        "--recognition-roi-bottom-right-ratio",
        type=float,
        default=RECOGNITION_ROI_BOTTOM_RIGHT_RATIO_DEFAULT,
        help="orange ROI bottom-right x ratio of frame width",
    )
    parser.add_argument(
        "--bottom-ignore-enabled",
        type=int,
        choices=(0, 1),
        default=BOTTOM_IGNORE_ENABLED_DEFAULT,
        help="1 ignores a near-bottom center zone that often creates startup/turning jumps",
    )
    parser.add_argument(
        "--bottom-ignore-center-x",
        type=int,
        default=BOTTOM_IGNORE_CENTER_X_DEFAULT,
        help="bottom ignore zone center x",
    )
    parser.add_argument(
        "--bottom-ignore-half-width",
        type=int,
        default=BOTTOM_IGNORE_HALF_WIDTH_DEFAULT,
        help="bottom ignore zone half width in pixels",
    )
    parser.add_argument(
        "--bottom-ignore-height",
        type=int,
        default=BOTTOM_IGNORE_HEIGHT_DEFAULT,
        help="bottom ignore zone height in pixels from the bottom of the frame",
    )
    parser.add_argument(
        "--gold-enabled",
        type=int,
        choices=(0, 1),
        default=GOLD_ENABLED_DEFAULT,
        help="1 enables gold chase; 0 only displays gold and keeps steering on centerline",
    )
    parser.add_argument(
        "--board-ocr-enabled",
        type=int,
        choices=(0, 1),
        default=BOARD_OCR_ENABLED_DEFAULT,
        help="1 runs RKNN PPOCR continuously while a board is detected",
    )
    parser.add_argument(
        "--board-ocr-uart-flag-enabled",
        type=int,
        choices=(0, 1),
        default=BOARD_OCR_UART_FLAG_ENABLED_DEFAULT,
        help="compatibility only; ignored because OCR no longer overrides TC264 target_x",
    )
    parser.add_argument(
        "--board-ocr-busy-target-hold-seconds",
        type=float,
        default=BOARD_OCR_BUSY_TARGET_HOLD_SECONDS_DEFAULT,
        help="compatibility only; ignored because OCR no longer sends a busy target",
    )
    parser.add_argument("--board-ocr-host", default="0.0.0.0")
    parser.add_argument("--board-ocr-port", type=int, default=8092)
    parser.add_argument("--board-ocr-ppocr-dir", default=str(DEFAULT_PPOCR_DIR))
    parser.add_argument("--board-ocr-rknn-dir", default=str(DEFAULT_PPOCR_RKNN_DIR))
    parser.add_argument("--board-ocr-stride", type=int, default=BOARD_OCR_STRIDE_DEFAULT)
    parser.add_argument("--board-ocr-rknn-core", type=int, default=BOARD_OCR_RKNN_CORE_DEFAULT)
    parser.add_argument(
        "--board-ocr-lost-hold-enabled",
        type=int,
        choices=(0, 1),
        default=BOARD_OCR_LOST_HOLD_ENABLED_DEFAULT,
        help="1 keeps the last board OCR state briefly after the board disappears",
    )
    parser.add_argument(
        "--board-ocr-lost-hold-seconds",
        type=float,
        default=BOARD_OCR_LOST_HOLD_SECONDS_DEFAULT,
        help="seconds to keep the last board OCR state after board disappears",
    )
    parser.add_argument(
        "--board-ocr-curve-hold-enabled",
        type=int,
        choices=(0, 1),
        default=BOARD_OCR_CURVE_HOLD_ENABLED_DEFAULT,
        help="1 keeps the OCR path choice until the line looks out of the curve",
    )
    parser.add_argument(
        "--board-ocr-curve-exit-center-error",
        type=float,
        default=BOARD_OCR_CURVE_EXIT_CENTER_ERROR_DEFAULT,
        help="release curve hold when abs(center_error) is below this value",
    )
    parser.add_argument(
        "--board-ocr-curve-exit-target-error",
        type=float,
        default=BOARD_OCR_CURVE_EXIT_TARGET_ERROR_DEFAULT,
        help="release curve hold when abs(line_target_x - image_center) is below this value",
    )
    parser.add_argument(
        "--board-ocr-curve-exit-stable-seconds",
        type=float,
        default=BOARD_OCR_CURVE_EXIT_STABLE_SECONDS_DEFAULT,
        help="seconds the out-of-curve condition must stay true before releasing hold",
    )
    parser.add_argument(
        "--board-ocr-path-assist-enabled",
        type=int,
        choices=(0, 1),
        default=BOARD_OCR_PATH_ASSIST_ENABLED_DEFAULT,
        help="OCR 选路辅助开关：1=右路期间增强转入，0=只切换 main_path",
    )
    parser.add_argument(
        "--board-ocr-right-target-bias",
        type=float,
        default=BOARD_OCR_RIGHT_TARGET_BIAS_DEFAULT,
        help="OCR 判断走右时额外给 target_x 加的像素，帮助更果断进入右弯",
    )
    parser.add_argument(
        "--board-ocr-reset-filter-on-path-change",
        type=int,
        choices=(0, 1),
        default=BOARD_OCR_RESET_FILTER_ON_PATH_CHANGE_DEFAULT,
        help="OCR 选路从 normal/loop 切换时重置巡线滤波和输出限速，减少旧路径拖拽",
    )
    parser.add_argument(
        "--board-ocr-suppress-lost-comp",
        type=int,
        choices=(0, 1),
        default=BOARD_OCR_SUPPRESS_LOST_COMP_DEFAULT,
        help="OCR 选路期间丢线时不使用往 320 拉回的补偿，避免右转被拉回中线",
    )
    parser.add_argument(
        "--board-ocr-direction-trust-seconds",
        type=float,
        default=BOARD_OCR_DIRECTION_TRUST_SECONDS_DEFAULT,
        help="OCR 给出左/右后最短信任时间，单位秒；这段时间内不会因短暂 unknown 撤回选路",
    )
    parser.add_argument("--board-ocr-timeout", type=float, default=35.0)
    parser.add_argument("--board-ocr-cooldown", type=float, default=5.0)
    parser.add_argument("--board-ocr-min-score", type=float, default=BOARD_OCR_MIN_SCORE_DEFAULT)
    parser.add_argument("--board-ocr-crop-padding", type=int, default=72)
    parser.add_argument("--board-ocr-input-scale", type=float, default=1.5)
    parser.add_argument(
        "--board-ocr-right-main-path",
        choices=("normal", "loop", "auto"),
        default="loop",
        help="main_path used after OCR direction is right; left keeps the normal current path",
    )
    parser.add_argument("--gold-line-samples", type=int, default=80)
    parser.add_argument(
        "--gold-mst-injection-enabled",
        type=int,
        choices=(0, 1),
        default=GOLD_MST_INJECTION_ENABLED_DEFAULT,
        help="吃金币是否把金币点塞进 MST：0=只轻微拉拽现有中线，1=金币参与路径生成",
    )
    parser.add_argument(
        "--gold-require-track-support",
        type=int,
        choices=(0, 1),
        default=GOLD_REQUIRE_TRACK_SUPPORT_DEFAULT,
        help="1=金币必须靠近当前赛道路径才允许吃，防止追赛道外金币",
    )
    parser.add_argument(
        "--gold-track-support-max-distance",
        type=float,
        default=GOLD_TRACK_SUPPORT_MAX_DISTANCE_DEFAULT,
        help="金币中心到当前赛道路径的最大允许距离，单位 px；越小越保守",
    )
    parser.add_argument(
        "--gold-strategy",
        choices=("conservative", "direct"),
        default="conservative",
        help="conservative waits for stable, nearby gold before steering away from centerline",
    )
    parser.add_argument(
        "--gold-conservative-level",
        type=int,
        choices=(-1, 0, 1, 2, 3),
        default=2,
        help="-1 uses the detailed gold args below; 0 aggressive, 1 normal, 2 conservative, 3 very conservative",
    )
    parser.add_argument(
        "--gold-stable-frames",
        type=int,
        default=3,
        help="conservative mode: gold must stay near the same place for this many frames",
    )
    parser.add_argument(
        "--gold-max-offset",
        type=int,
        default=160,
        help="conservative mode: max horizontal pixels from the current line target to chase gold",
    )
    parser.add_argument(
        "--gold-pull-gain",
        type=float,
        default=GOLD_PULL_GAIN_DEFAULT,
        help="gold attraction gain; target shifts by gain * (gold_x - line_target_x)",
    )
    parser.add_argument(
        "--gold-pull-max",
        type=int,
        default=GOLD_PULL_MAX_DEFAULT,
        help="maximum pixels gold may pull target_x away from the current line target",
    )
    parser.add_argument(
        "--gold-lock-radius",
        type=int,
        default=55,
        help="conservative mode: max pixel movement to count as the same gold target",
    )
    parser.add_argument(
        "--gold-min-score",
        type=float,
        default=0.45,
        help="conservative mode: minimum model score before a gold target can be chased",
    )
    parser.add_argument(
        "--target-slew-px",
        type=int,
        default=15,
        help="max target_x change per frame; 0 disables slew limiting",
    )
    parser.add_argument(
        "--gold-reach-ignore-band",
        default=True,
        action="store_true",
        help="treat visible gold as reachable if the line is clear, even when current planner band did not reserve it",
    )
    return parser.parse_args()


def tc264_auto_port_enabled(args):
    return int(getattr(args, "tc264_auto_port", 1)) == 1


def list_tc264_port_candidates(preferred_port=""):
    candidates = []

    def add_candidate(path):
        if not path:
            return
        path_text = str(path)
        if path_text in candidates:
            return
        try:
            if Path(path_text).exists():
                candidates.append(path_text)
        except OSError:
            return

    add_candidate(preferred_port)
    for base_dir, pattern in TC264_AUTO_PORT_GLOBS:
        base_path = Path(base_dir)
        if not base_path.exists():
            continue
        for port_path in sorted(base_path.glob(pattern), key=lambda item: item.name):
            add_candidate(port_path)
    return candidates


def resolve_tc264_port(args):
    preferred_port = str(getattr(args, "tc264_port", "") or "").strip()
    if not tc264_auto_port_enabled(args):
        return preferred_port
    candidates = list_tc264_port_candidates(preferred_port)
    if candidates:
        resolved_port = candidates[0]
        if preferred_port and resolved_port != preferred_port:
            log_verbose(args, f"[WARN] TC264 port not found: {preferred_port}; auto using {resolved_port}")
        return resolved_port
    return preferred_port


def gold_chase_enabled(args):
    return int(getattr(args, "gold_enabled", GOLD_ENABLED_DEFAULT)) == 1


def gold_mst_injection_enabled(args):
    return int(
        getattr(args, "gold_mst_injection_enabled", GOLD_MST_INJECTION_ENABLED_DEFAULT)
    ) == 1


def gold_require_track_support(args):
    return int(
        getattr(args, "gold_require_track_support", GOLD_REQUIRE_TRACK_SUPPORT_DEFAULT)
    ) == 1


def avoidance_enabled(args):
    return int(getattr(args, "avoidance_enabled", AVOIDANCE_ENABLED_DEFAULT)) == 1


def avoidance_target_assist_enabled(args):
    return int(
        getattr(
            args,
            "avoidance_target_assist_enabled",
            AVOIDANCE_TARGET_ASSIST_ENABLED_DEFAULT,
        )
    ) == 1


def avoidance_return_enabled(args):
    return int(
        getattr(
            args,
            "avoidance_return_enabled",
            AVOIDANCE_RETURN_ENABLED_DEFAULT,
        )
    ) == 1


def lost_line_recovery_enabled(args):
    return int(
        getattr(args, "lost_line_recovery_enabled", LOST_LINE_RECOVERY_ENABLED_DEFAULT)
    ) == 1


def lost_line_recovery_compensation_enabled(args):
    return int(
        getattr(
            args,
            "lost_line_recovery_comp_enabled",
            LOST_LINE_RECOVERY_COMP_ENABLED_DEFAULT,
        )
    ) == 1


def lost_line_recovery_suppress_quadratic_enabled(args):
    return int(
        getattr(
            args,
            "lost_line_recovery_suppress_quadratic",
            LOST_LINE_RECOVERY_SUPPRESS_QUADRATIC_DEFAULT,
        )
    ) == 1


def lost_line_recovery_suppress_ocr_bias_enabled(args):
    return int(
        getattr(
            args,
            "lost_line_recovery_suppress_ocr_bias",
            LOST_LINE_RECOVERY_SUPPRESS_OCR_BIAS_DEFAULT,
        )
    ) == 1


def line_emergency_enabled(args):
    return int(getattr(args, "line_emergency_enabled", LINE_EMERGENCY_ENABLED_DEFAULT)) == 1


def line_lost_force_enabled(args):
    return int(getattr(args, "line_lost_force_enabled", LINE_LOST_FORCE_ENABLED_DEFAULT)) == 1


def target_chain_debug_enabled(args):
    return int(getattr(args, "target_chain_debug", TARGET_CHAIN_DEBUG_DEFAULT)) == 1


def board_ocr_enabled(args):
    return int(getattr(args, "board_ocr_enabled", BOARD_OCR_ENABLED_DEFAULT)) == 1


def traffic_stop_enabled(args):
    return int(getattr(args, "traffic_stop_enabled", TRAFFIC_STOP_ENABLED_DEFAULT)) == 1


def is_board_detection_label(label):
    return str(label) in ("board", "sign")


def board_ocr_path_assist_enabled(args):
    return int(
        getattr(args, "board_ocr_path_assist_enabled", BOARD_OCR_PATH_ASSIST_ENABLED_DEFAULT)
    ) == 1


def board_ocr_right_active(state):
    return str((state or {}).get("ocr_path_reason", "")).startswith("right_")


def board_ocr_path_active(state):
    reason = str((state or {}).get("ocr_path_reason", ""))
    return reason.startswith("right_") or reason.startswith("left_")


def reset_line_target_memory(state):
    state.pop("line_target_filtered_x", None)
    state.pop("line_target_good_x", None)
    state.pop("line_bad_frames", None)
    state.pop("last_target_x", None)
    state.pop("lost_line_since_t", None)


def recognition_roi_enabled(args):
    return int(
        getattr(args, "recognition_roi_enabled", RECOGNITION_ROI_ENABLED_DEFAULT)
    ) == 1


def bottom_ignore_enabled(args):
    return int(getattr(args, "bottom_ignore_enabled", BOTTOM_IGNORE_ENABLED_DEFAULT)) == 1


def verbose_enabled(args):
    return int(getattr(args, "verbose", 0)) == 1


def log_verbose(args, message):
    if verbose_enabled(args):
        print(message, flush=True)


@contextlib.contextmanager
def quiet_process_output(args):
    if verbose_enabled(args):
        yield
        return
    # File descriptors are process-wide. Serialise the short runtime-init
    # redirection so two detector workers cannot restore each other's stdout.
    with _QUIET_OUTPUT_LOCK:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        stdout_fd = os.dup(1)
        stderr_fd = os.dup(2)
        try:
            os.dup2(devnull_fd, 1)
            os.dup2(devnull_fd, 2)
            yield
        finally:
            os.dup2(stdout_fd, 1)
            os.dup2(stderr_fd, 2)
            os.close(stdout_fd)
            os.close(stderr_fd)
            os.close(devnull_fd)


def get_current_ip():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
    except Exception:
        try:
            ip = socket.gethostbyname(socket.gethostname())
        except Exception:
            ip = "127.0.0.1"
    finally:
        sock.close()
    return ip


def try_open_browser(url, args):
    if int(getattr(args, "web_open_browser", 1)) != 1:
        return
    if not str(os.environ.get("DISPLAY", "")).strip():
        return
    try:
        webbrowser.open(url, new=1, autoraise=True)
    except Exception:
        pass


def apply_gold_conservative_level(args):
    """Optional one-knob gold tuning; detailed CLI args still work at level -1."""
    level = int(getattr(args, "gold_conservative_level", -1))
    if level < 0:
        return
    presets = {
        0: {"gold_stable_frames": 1, "gold_max_offset": 240, "gold_lock_radius": 85, "gold_min_score": 0.30, "gold_pull_gain": 0.45, "gold_pull_max": 80, "gold_track_support_max_distance": 80},
        1: {"gold_stable_frames": 3, "gold_max_offset": 160, "gold_lock_radius": 55, "gold_min_score": 0.45, "gold_pull_gain": 0.25, "gold_pull_max": 45, "gold_track_support_max_distance": 55},
        2: {"gold_stable_frames": 5, "gold_max_offset": 120, "gold_lock_radius": 45, "gold_min_score": 0.55, "gold_pull_gain": 0.20, "gold_pull_max": 35, "gold_track_support_max_distance": 45},
        3: {"gold_stable_frames": 8, "gold_max_offset": 90, "gold_lock_radius": 35, "gold_min_score": 0.65, "gold_pull_gain": 0.18, "gold_pull_max": 30, "gold_track_support_max_distance": 35},
    }
    for name, value in presets.get(level, presets[1]).items():
        setattr(args, name, value)


def safe_int_point(point):
    if point is None:
        return None
    try:
        return (int(round(float(point[0]))), int(round(float(point[1]))))
    except Exception:
        return None


def put_text(image, text, origin, color=(255, 255, 255), scale=0.55, thickness=1):
    x, y = origin
    cv2.putText(
        image,
        text,
        (x + 1, y + 1),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        thickness + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


_PIL_FONT_CACHE = {}


def get_pil_font(size):
    if ImageFont is None:
        return None
    size = int(size)
    if size in _PIL_FONT_CACHE:
        return _PIL_FONT_CACHE[size]
    font_paths = (
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    font = None
    for font_path in font_paths:
        if Path(font_path).exists():
            try:
                font = ImageFont.truetype(font_path, size)
                break
            except Exception:
                pass
    if font is None:
        try:
            font = ImageFont.load_default()
        except Exception:
            font = None
    _PIL_FONT_CACHE[size] = font
    return font


def put_unicode_text(image, text, origin, color=(255, 255, 255), size=16):
    if Image is None or ImageDraw is None:
        put_text(image, text.encode("ascii", "ignore").decode("ascii"), origin, color=color, scale=0.48)
        return
    font = get_pil_font(size)
    if font is None:
        put_text(image, text.encode("ascii", "ignore").decode("ascii"), origin, color=color, scale=0.48)
        return
    x, y = origin
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_image)
    draw.text((int(x), int(y)), str(text), font=font, fill=(int(color[2]), int(color[1]), int(color[0])))
    image[:] = cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)


def web_number_param(name, label, value_type, low, high, step):
    return {
        "name": name,
        "label": label,
        "type": value_type,
        "kind": "number",
        "low": low,
        "high": high,
        "step": step,
    }


def web_select_param(name, label, options):
    return {
        "name": name,
        "label": label,
        "type": str,
        "kind": "select",
        "options": list(options),
    }


def is_web_switch_param(spec):
    name = str(spec.get("name", ""))
    if spec.get("kind") != "number":
        return False
    return (
        spec.get("type") is int
        and int(spec.get("low", -1)) == 0
        and int(spec.get("high", -1)) == 1
        and (
            name.endswith("_enabled")
            or name in ("gold_enabled", "avoidance_enabled", "recognition_roi_enabled")
        )
    )


def runtime_web_param_groups():
    blue_params = [
        web_number_param(name, label, value_type, low, high, step)
        for name, label, value_type, _default, low, high, step in BLUE_BINARY_PARAM_SPECS
    ]
    line_params = [
        web_number_param("line_lookahead_y", "巡线前瞻Y", int, 0, 260, 1),
        web_number_param("line_lookahead_window", "前瞻平均窗口", int, 1, 15, 1),
        web_number_param("line_target_filter_alpha", "巡线滤波alpha", float, 0.01, 1.0, 0.01),
        web_number_param("line_target_jump_reject_px", "目标跳变限幅", int, 0, 640, 1),
        web_number_param("line_target_max_offset", "中线预限幅", int, 0, 640, 1),
        web_number_param("target_slew_px", "最终输出限速", int, 0, 640, 1),
        web_number_param("target_x_min", "发送最小target", int, 0, 700, 1),
        web_number_param("target_x_max", "发送最大target", int, 0, 700, 1),
        web_number_param("target_x_quadratic_offset_a", "二次补偿系数", float, 0.0, 2.0, 0.001),
        web_number_param("target_x_quadratic_offset_bias", "二次补偿常量", float, -200, 200, 1),
        web_number_param("target_x_quadratic_offset_limit", "二次补偿限幅", int, 0, 320, 1),
        web_number_param("line_emergency_enabled", "救线开关", int, 0, 1, 1),
        web_number_param("line_emergency_center_error", "救线误差阈值", float, 0, 320, 1),
        web_number_param("line_emergency_right_prospect_x", "强右prospect阈值", float, 320, 640, 1),
        web_number_param("line_warning_right_prospect_x", "预右prospect阈值", float, 320, 640, 1),
        web_number_param("line_emergency_right_target_x", "强右target", float, 320, 700, 1),
        web_number_param("line_warning_right_target_x", "预右target", float, 320, 700, 1),
        web_number_param("line_emergency_left_prospect_x", "强左prospect阈值", float, 0, 320, 1),
        web_number_param("line_emergency_left_target_x", "强左target", float, 0, 320, 1),
        web_number_param("line_lost_force_enabled", "丢线强制开关", int, 0, 1, 1),
        web_number_param("line_lost_force_target_x", "丢线强制target", float, 0, 700, 1),
        web_number_param("lost_line_recovery_comp_enabled", "丢线补偿开关", int, 0, 1, 1),
        web_number_param("lost_line_recovery_comp_gain", "丢线补偿增益", float, 0, 5, 0.01),
        web_number_param("lost_line_recovery_comp_max", "丢线补偿最大值", float, 0, 320, 1),
        web_number_param("lost_line_recovery_comp_ramp_seconds", "丢线补偿渐进秒", float, 0, 5, 0.01),
        web_number_param("recognition_roi_enabled", "识别ROI开关", int, 0, 1, 1),
        web_number_param("recognition_roi_top_y", "识别ROI顶部Y", int, 0, 480, 1),
        web_number_param("bottom_ignore_enabled", "底部忽略开关", int, 0, 1, 1),
        web_number_param("bottom_ignore_center_x", "底部忽略中心X", int, 0, 640, 1),
        web_number_param("bottom_ignore_half_width", "底部忽略半宽", int, 0, 320, 1),
        web_number_param("bottom_ignore_height", "底部忽略高度", int, 0, 240, 1),
    ]
    avoid_params = [
        web_number_param("avoidance_enabled", "避障开关", int, 0, 1, 1),
        web_select_param(
            "avoidance_planner",
            "避障planner",
            (
                ("lattice", "lattice：基于参考线的Frenet/Lattice局部规划"),
                ("legacy", "legacy：原avoidance_points/target assist逻辑"),
            ),
        ),
        web_number_param("avoidance_safe_min_x", "避障安全区左边界", int, 0, 640, 1),
        web_number_param("avoidance_safe_max_x", "避障安全区右边界", int, 0, 640, 1),
        web_number_param("avoidance_area_threshold", "禁区面积阈值", float, 0, 10000, 1),
        web_number_param("car_distance", "车检测距离", int, 0, 640, 1),
        web_number_param("human_distance", "人检测距离", int, 0, 640, 1),
        web_number_param("obstacle_band_margin", "障碍纵向余量", int, 0, 320, 1),
        web_number_param("car_collision_margin_x", "车碰撞X余量", int, 0, 320, 1),
        web_number_param("car_collision_margin_y", "车碰撞Y余量", int, 0, 240, 1),
        web_number_param("avoidance_hold_seconds", "避障保持秒", float, 0, 5, 0.01),
        web_number_param("avoidance_exit_stable_seconds", "避障退出稳定秒", float, 0, 5, 0.01),
        web_number_param("avoidance_target_assist_enabled", "避障目标辅助开关", int, 0, 1, 1),
        web_number_param("avoidance_target_assist_gain", "避障辅助增益", float, 0, 1, 0.01),
        web_number_param("avoidance_escape_margin", "避障外扩距离", float, 0, 320, 1),
        web_number_param("avoidance_target_slew_px", "避障输出限速", int, 0, 640, 1),
        web_number_param("avoidance_return_enabled", "避障回线开关", int, 0, 1, 1),
        web_number_param("avoidance_return_margin", "避障回线余量", float, 0, 320, 1),
        web_number_param("avoidance_return_gain", "避障回线增益", float, 0, 2, 0.01),
    ]
    lattice_params = [
        web_number_param("lattice_enabled", "Lattice开关", int, 0, 1, 1),
        web_number_param("lattice_debug", "Lattice调试绘制", int, 0, 1, 1),
        web_number_param("lattice_lookahead_ratio", "参考线前瞻比例", float, 0.2, 0.9, 0.01),
        web_number_param("lattice_path_points", "候选路径点数", int, 6, 60, 1),
        web_number_param("lattice_follow_index", "跟踪点index", int, 0, 59, 1),
        web_number_param("lattice_horizon_steps", "障碍预测步数", int, 1, 20, 1),
        web_number_param("lattice_human_base_expand", "人基础外扩", float, 0, 240, 1),
        web_number_param("lattice_car_base_expand", "车基础外扩", float, 0, 240, 1),
        web_number_param("lattice_stone_base_expand", "石头基础外扩", float, 0, 240, 1),
        web_number_param("lattice_human_uncertainty", "人不确定度", float, 0, 60, 1),
        web_number_param("lattice_car_uncertainty", "车不确定度", float, 0, 60, 1),
        web_number_param("lattice_stone_uncertainty", "石头不确定度", float, 0, 60, 1),
        web_number_param("lattice_min_merge_gap", "障碍合并最小间隙", float, 0, 320, 1),
        web_number_param("lattice_w_obs", "障碍代价权重", float, 0, 50, 0.1),
        web_number_param("lattice_w_line", "近中线权重", float, 0, 20, 0.1),
        web_number_param("lattice_w_smooth", "平滑权重", float, 0, 20, 0.1),
        web_number_param("lattice_w_edge", "边缘软代价权重", float, 0, 30, 0.1),
        web_number_param("lattice_w_right_bias", "画面绝对右侧惩罚", float, 0, 30, 0.1),
        web_number_param("lattice_w_left_preference", "画面左侧偏好权重", float, 0, 30, 0.1),
        web_number_param("lattice_left_preference_px", "左侧偏好像素", float, 0, 200, 1),
        web_number_param("lattice_w_switch", "换边权重", float, 0, 30, 0.1),
        web_number_param("lattice_w_recover", "回中权重", float, 0, 20, 0.1),
        web_number_param("lattice_max_out_ratio", "硬边界最大越界比例", float, 0, 0.5, 0.01),
        web_number_param("lattice_edge_hard_margin", "硬边界安全余量", float, 0, 160, 1),
        web_number_param("lattice_vehicle_half_width", "车辆半宽像素", float, 0, 160, 1),
        web_number_param("lattice_near_hard_ratio", "近段硬约束比例", float, 0.1, 1.0, 0.01),
        web_number_param("lattice_reference_lock_enabled", "避障参考线锁定", int, 0, 1, 1),
        web_number_param("lattice_reference_lock_alpha", "参考线跟随增益", float, 0.01, 1.0, 0.01),
        web_number_param("lattice_reference_max_shift_px", "参考线单次最大平移", float, 1, 100, 1),
        web_number_param("lattice_control_priority", "Lattice控制优先", int, 0, 1, 1),
        web_number_param("lattice_left_first_enabled", "Frenet左侧分层优先", int, 0, 1, 1),
        web_number_param("lattice_left_min_offset_px", "左绕最小偏移", float, 0, 160, 1),
        web_number_param("lattice_side_center_epsilon_px", "中心候选容差", float, 0, 80, 1),
        web_number_param("lattice_preentry_reference_enabled", "入障前参考线", int, 0, 1, 1),
        web_number_param("lattice_stable_reference_alpha", "正常参考线平滑", float, 0.01, 1.0, 0.01),
        web_number_param("lattice_avoid_slew_px", "避障target限速", float, 0, 320, 1),
        web_number_param("lattice_hold_slew_px", "保持target限速", float, 0, 320, 1),
        web_number_param("lattice_recover_slew_px", "回线target限速", float, 0, 320, 1),
        web_number_param("lattice_track_keepalive_seconds", "障碍保持秒", float, 0, 3, 0.05),
        web_number_param("lattice_track_delete_seconds", "障碍删除秒", float, 0.1, 5, 0.05),
        web_number_param("lattice_stop_cost", "停车代价阈值", float, 0, 30, 0.1),
        web_number_param("lattice_emergency_y_ratio", "近距离急停Y比例", float, 0.4, 1.0, 0.01),
        web_number_param("lattice_hold_frames", "绕障保持帧", int, 0, 80, 1),
        web_number_param("lattice_safe_frames", "STOP解除安全帧", int, 1, 30, 1),
        web_number_param("lattice_switch_penalty", "换边额外惩罚", float, 0, 30, 0.1),
        web_number_param("lattice_target_slew_px", "Lattice target限速", float, 0, 320, 1),
        web_number_param("lattice_stop_enabled", "Lattice停车开关", int, 0, 1, 1),
        web_number_param("lattice_stop_command", "Lattice停车值", int, 0, 1000, 1),
    ]
    lattice_params.extend(
        [
            web_number_param(
                "lattice_obstacle_priority_enabled",
                "Obstacle priority switch",
                int,
                0,
                1,
                1,
            ),
            web_number_param(
                "lattice_car_priority_y_ratio",
                "Car priority bottom Y ratio",
                float,
                0.0,
                1.0,
                0.01,
            ),
            web_number_param(
                "lattice_human_priority_y_ratio",
                "Human priority bottom Y ratio",
                float,
                0.0,
                1.0,
                0.01,
            ),
        ]
    )
    async_params = [
        web_number_param("detector_worker_enabled", "检测异步worker开关", int, 0, 1, 1),
        web_select_param(
            "detector_worker_type",
            "检测worker类型",
            (("thread", "thread：线程latest-only"), ("process", "process：兼容选项/回退thread")),
        ),
        web_number_param("detector_rknn_core", "检测NPU核心", int, -1, 2, 1),
        web_number_param("detector_max_age_ms", "检测结果最大延迟ms", float, 20, 1000, 10),
        web_number_param("detector_stride", "检测提交抽帧", int, 1, 10, 1),
        web_number_param("detector_feed_poll_ms", "独立喂帧轮询ms", float, 0.1, 20, 0.1),
        web_number_param("ocr_worker_enabled", "OCR worker开关", int, 0, 1, 1),
        web_number_param("ocr_rknn_core", "OCR NPU核心", int, -1, 2, 1),
        web_number_param("planner_hz_limit", "Planner最大Hz", float, 1, 80, 1),
        web_number_param("display_stride", "显示抽帧", int, 1, 10, 1),
        web_number_param("web_update_stride", "Web更新抽帧", int, 1, 10, 1),
    ]
    gold_params = [
        web_number_param("gold_enabled", "吃金币开关", int, 0, 1, 1),
        web_number_param("gold_mst_injection_enabled", "金币参与MST", int, 0, 1, 1),
        web_number_param("gold_require_track_support", "金币需赛道支撑", int, 0, 1, 1),
        web_number_param("gold_track_support_max_distance", "金币离赛道最大距离", float, 0, 320, 1),
        web_number_param("gold_conservative_level", "金币保守等级", int, -1, 3, 1),
        web_number_param("gold_stable_frames", "金币稳定帧数", int, 1, 30, 1),
        web_number_param("gold_max_offset", "金币最大偏离", int, 0, 320, 1),
        web_number_param("gold_pull_gain", "金币拉拽增益", float, 0, 1, 0.01),
        web_number_param("gold_pull_max", "金币拉拽最大值", int, 0, 320, 1),
        web_number_param("gold_lock_radius", "金币锁定半径", int, 0, 200, 1),
        web_number_param("gold_min_score", "金币最低置信度", float, 0, 1, 0.01),
    ]
    ocr_params = [
        web_number_param("board_ocr_enabled", "OCR开关", int, 0, 1, 1),
        web_number_param("board_ocr_min_score", "路牌触发置信度", float, 0, 1, 0.01),
        web_number_param("board_ocr_stride", "OCR抽帧间隔", int, 1, 30, 1),
        web_number_param("board_ocr_rknn_core", "OCR NPU核心", int, -1, 2, 1),
        web_number_param("board_ocr_lost_hold_enabled", "路牌消失保持开关", int, 0, 1, 1),
        web_number_param("board_ocr_lost_hold_seconds", "路牌消失保持秒", float, 0, 5, 0.01),
        web_number_param("board_ocr_curve_hold_enabled", "弯道保持开关", int, 0, 1, 1),
        web_number_param("board_ocr_curve_exit_center_error", "出弯中心误差阈值", float, 0, 320, 1),
        web_number_param("board_ocr_curve_exit_target_error", "出弯target误差阈值", float, 0, 320, 1),
        web_number_param("board_ocr_curve_exit_stable_seconds", "出弯稳定秒", float, 0, 3, 0.01),
        web_number_param("board_ocr_path_assist_enabled", "OCR选路辅助开关", int, 0, 1, 1),
        web_number_param("board_ocr_right_target_bias", "OCR右转target偏置", float, -160, 160, 1),
        web_number_param("board_ocr_reset_filter_on_path_change", "选路切换重置滤波", int, 0, 1, 1),
        web_number_param("board_ocr_suppress_lost_comp", "OCR期间屏蔽丢线补偿", int, 0, 1, 1),
        web_number_param("board_ocr_direction_trust_seconds", "OCR方向信任秒", float, 0, 5, 0.01),
        web_number_param("board_ocr_crop_padding", "路牌裁剪外扩像素", int, 0, 120, 1),
        web_number_param("board_ocr_input_scale", "OCR裁剪图放大倍数", float, 1, 4, 0.1),
        web_select_param(
            "board_ocr_right_main_path",
            "OCR右转路径",
            (
                ("loop", "loop：走另一条树/右侧分支"),
                ("normal", "normal：保持普通路径"),
                ("auto", "auto：按主程序自动判断"),
            ),
        ),
    ]
    traffic_stop_params = [
        web_number_param("traffic_stop_enabled", "交通灯停车开关", int, 0, 1, 1),
        web_number_param("traffic_stop_min_score", "红黄绿灯最低置信度", float, 0, 1, 0.01),
        web_number_param("traffic_stop_hold_seconds", "停车保持秒", float, 0, 5, 0.01),
        web_number_param("traffic_stop_release_on_green", "绿灯立即解除开关", int, 0, 1, 1),
        web_number_param("traffic_stop_command", "停车发送值", int, 0, 1000, 1),
    ]
    return [
        ("蓝色二值化参数", blue_params),
        ("巡线参数", line_params),
        ("避障参数", avoid_params),
        ("Lattice 避障参数", lattice_params),
        ("异步 / NPU 参数", async_params),
        ("OCR 参数", ocr_params),
        ("交通灯停车参数", traffic_stop_params),
        ("吃金币参数", gold_params),
    ]


def apply_runtime_web_params(args, query):
    updated = []
    for _title, params in runtime_web_param_groups():
        for spec in params:
            name = spec["name"]
            if name not in query or not query[name]:
                continue
            try:
                raw_value = query[name][-1]
                if spec.get("kind") == "select":
                    allowed = {str(value) for value, _label in spec.get("options", [])}
                    if raw_value not in allowed:
                        continue
                    value = raw_value
                elif spec["type"] is int:
                    value = int(raw_value)
                    value = int(max(int(spec["low"]), min(int(spec["high"]), int(value))))
                else:
                    value = spec["type"](raw_value)
                    value = float(max(float(spec["low"]), min(float(spec["high"]), float(value))))
            except Exception:
                continue
            setattr(args, name, value)
            updated.append(name)
    if any(name.startswith("gold_") for name in updated):
        apply_gold_conservative_level(args)
    return updated


def render_runtime_tuning_html(args, stream_path, public_url):
    group_html = []
    for title, params in runtime_web_param_groups():
        rows = []
        for spec in params:
            name = spec["name"]
            value = getattr(args, name, "")
            control_html = ""
            hint = ""
            if is_web_switch_param(spec):
                selected_on = " selected" if int(value) == 1 else ""
                selected_off = " selected" if int(value) == 0 else ""
                control_html = (
                    f"<select name='{html.escape(name)}'>"
                    f"<option value='1'{selected_on}>1 = 开</option>"
                    f"<option value='0'{selected_off}>0 = 关</option>"
                    "</select>"
                )
                hint = "<em>开关：1=开，0=关</em>"
            elif spec.get("kind") == "select":
                options = []
                current = str(value)
                for option_value, option_label in spec.get("options", []):
                    selected = " selected" if str(option_value) == current else ""
                    options.append(
                        f"<option value='{html.escape(str(option_value))}'{selected}>"
                        f"{html.escape(str(option_label))}</option>"
                    )
                control_html = f"<select name='{html.escape(name)}'>{''.join(options)}</select>"
            else:
                control_html = (
                    f"<input name='{html.escape(name)}' type='number' "
                    f"min='{spec['low']}' max='{spec['high']}' step='{spec['step']}' "
                    f"value='{html.escape(str(value))}'>"
                )
            rows.append(
                "<label>"
                f"<span>{html.escape(spec['label'])}<small>{html.escape(name)}</small></span>"
                f"{control_html}{hint}"
                "</label>"
            )
        group_html.append(
            f"<section class='panel'><h2>{html.escape(title)}</h2>"
            f"<div class='grid'>{''.join(rows)}</div></section>"
        )
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>417work 实时调参</title>"
        "<style>"
        "body{margin:0;background:#11161c;color:#e8eaed;font-family:Arial,'Microsoft YaHei',sans-serif}"
        "header{position:sticky;top:0;z-index:5;background:#181f27;padding:10px 14px;border-bottom:1px solid #303946}"
        ".url{color:#9fb3c8;font-size:13px}.layout{display:grid;grid-template-columns:minmax(360px,48vw) 1fr;gap:12px;padding:12px}"
        ".video{background:#050608;border:1px solid #303946;padding:8px}.video img{width:100%;display:block}"
        "form{display:grid;gap:10px}.panel{border:1px solid #303946;background:#171c23;padding:10px}"
        "h1{font-size:18px;margin:0 0 4px}h2{font-size:15px;margin:0 0 8px;color:#fff}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px}"
        "label{display:grid;gap:3px;font-size:12px;color:#b9c3cf}small{display:block;color:#687789}"
        "input,select{background:#090d12;color:#fff;border:1px solid #3c4653;border-radius:4px;padding:5px 6px}"
        "em{font-style:normal;color:#76d47b;font-size:11px}"
        "button{background:#2f7df6;color:#fff;border:0;border-radius:5px;padding:10px 14px;font-weight:700}"
        "@media(max-width:980px){.layout{grid-template-columns:1fr}}"
        "</style></head><body>"
        "<header><h1>417work 实时调参</h1>"
        f"<div class='url'>调参网页：{html.escape(public_url)}</div></header>"
        "<main class='layout'>"
        f"<section class='video'><img src='{html.escape(stream_path)}'></section>"
        "<form method='get' action='/'>"
        + "".join(group_html)
        + "<button type='submit'>应用参数</button></form></main></body></html>"
    )


class MjpegPreviewServer:
    def __init__(self, host="0.0.0.0", port=8090, path="/gold_debug", quality=80, runtime_args=None):
        self.host = str(host or "0.0.0.0")
        self.port = int(port)
        self.path = str(path or "/gold_debug")
        if not self.path.startswith("/"):
            self.path = "/" + self.path
        self.quality = max(1, min(100, int(quality)))
        self._lock = threading.Lock()
        self._jpeg = None
        self._stop = threading.Event()
        self._httpd = None
        self._thread = None
        self.runtime_args = runtime_args

    def start(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                parsed = urlparse(self.path)
                route = parsed.path
                if route in ("/", "/index.html"):
                    if owner.runtime_args is not None:
                        apply_runtime_web_params(owner.runtime_args, parse_qs(parsed.query))
                    body = render_runtime_tuning_html(
                        owner.runtime_args,
                        owner.path,
                        owner.public_url(root=True),
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if route != owner.path:
                    self.send_error(404)
                    return

                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()

                while not owner._stop.is_set():
                    with owner._lock:
                        jpeg = owner._jpeg
                    if jpeg is None:
                        time.sleep(0.05)
                        continue
                    try:
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                        time.sleep(0.03)
                    except (BrokenPipeError, ConnectionResetError):
                        break

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def update(self, image):
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), self.quality]
        ok, buf = cv2.imencode(".jpg", image, encode_param)
        if not ok:
            return
        with self._lock:
            self._jpeg = buf.tobytes()

    def stop(self):
        self._stop.set()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def public_url(self, root=False):
        host = get_current_ip() if self.host in ("", "0.0.0.0") else self.host
        path = "/" if root else self.path
        return f"http://{host}:{self.port}{path}"


def parse_ppocr_output(output):
    ocr_text = ""
    direction = -1
    direction_text = "unknown"

    match = re.search(r"提取结果:\s*(.*)", output or "")
    if match:
        ocr_text = match.group(1).strip()

    match = re.search(r"输出:\s*(-?\d+)", output or "")
    if match:
        direction = int(match.group(1))

    if direction == 1:
        direction_text = "left"
    elif direction == 0:
        direction_text = "right"

    return {
        "ocr_text": ocr_text,
        "direction": direction,
        "direction_text": direction_text,
    }


def parse_ocr_text_direction(ocr_text):
    text = str(ocr_text or "").replace(" ", "").replace("\n", "")
    direction = -1

    left_closed = (
        "\u5de6\u9053\u5c01\u95ed",
        "\u5de6\u4fa7\u5c01\u95ed",
        "\u5de6\u8fb9\u5c01\u95ed",
    )
    right_closed = (
        "\u53f3\u9053\u5c01\u95ed",
        "\u53f3\u4fa7\u5c01\u95ed",
        "\u53f3\u8fb9\u5c01\u95ed",
    )
    straight_markers = ("\u76f4\u9053", "\u76f4\u8def", "\u76f4\u884c")
    straight_go_markers = (
        "\u8d70\u76f4\u9053",
        "\u8d70\u76f4\u8def",
        "\u76f4\u884c",
        "\u9009\u62e9\u76f4\u9053",
        "\u5efa\u8bae\u8d70\u76f4\u9053",
    )
    curve_go_markers = (
        "\u8d70\u5f2f\u9053",
        "\u8d70\u5f2f\u8def",
        "\u9009\u62e9\u5f2f\u9053",
        "\u5efa\u8bae\u8d70\u5f2f\u9053",
    )
    unavailable_markers = (
        "\u8d70\u4e0d\u4e86",
        "\u4e0d\u80fd\u8d70",
        "\u4e0d\u901a",
        "\u5c01\u95ed",
    )

    def marker_followed_by_unavailable(markers):
        for marker in markers:
            marker_pos = text.find(marker)
            if marker_pos < 0:
                continue
            for unavailable in unavailable_markers:
                unavailable_pos = text.find(unavailable, marker_pos)
                if 0 <= unavailable_pos - marker_pos <= 12:
                    return True
        return False

    if any(token in text for token in left_closed):
        direction = 0
    elif any(token in text for token in right_closed):
        direction = 1
    elif "\u53f3\u9053" in text and marker_followed_by_unavailable(straight_markers):
        direction = 0
    elif "\u5de6\u9053" in text and marker_followed_by_unavailable(straight_markers):
        direction = 1
    elif any(token in text for token in ("\u5411\u53f3", "\u53f3\u8f6c", "\u8d70\u53f3", "\u53f3\u884c")):
        direction = 0
    elif any(token in text for token in ("\u5411\u5de6", "\u5de6\u8f6c", "\u8d70\u5de6", "\u5de6\u884c")):
        direction = 1
    elif any(token in text for token in straight_go_markers) and not marker_followed_by_unavailable(straight_markers):
        direction = 1
    elif any(token in text for token in curve_go_markers):
        direction = 0

    if direction == 1:
        direction_text = "left"
    elif direction == 0:
        direction_text = "right"
    else:
        direction_text = "unknown"
    return {
        "ocr_text": text,
        "direction": direction,
        "direction_text": direction_text,
    }

class BoardOcrAutoServer:
    def __init__(self, args):
        self.args = args
        self.host = str(getattr(args, "board_ocr_host", "0.0.0.0") or "0.0.0.0")
        self.port = int(getattr(args, "board_ocr_port", 8092))
        self.ppocr_dir = Path(getattr(args, "board_ocr_ppocr_dir", DEFAULT_PPOCR_DIR))
        self.rknn_dir = Path(getattr(args, "board_ocr_rknn_dir", DEFAULT_PPOCR_RKNN_DIR))
        self.rknn_core = int(getattr(args, "board_ocr_rknn_core", BOARD_OCR_RKNN_CORE_DEFAULT))
        self.ocr_stride = max(1, int(getattr(args, "board_ocr_stride", BOARD_OCR_STRIDE_DEFAULT)))
        self.lost_hold_enabled = int(
            getattr(args, "board_ocr_lost_hold_enabled", BOARD_OCR_LOST_HOLD_ENABLED_DEFAULT)
        ) == 1
        self.lost_hold_seconds = max(
            0.0,
            float(
                getattr(
                    args,
                    "board_ocr_lost_hold_seconds",
                    BOARD_OCR_LOST_HOLD_SECONDS_DEFAULT,
                )
            ),
        )
        self.min_score = float(getattr(args, "board_ocr_min_score", BOARD_OCR_MIN_SCORE_DEFAULT))
        self.crop_padding = max(0, int(getattr(args, "board_ocr_crop_padding", 24)))
        self.input_scale = max(1.0, float(getattr(args, "board_ocr_input_scale", 1.5)))
        self.work_dir = Path(args.project_dir) / "ocr_web_work"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.latest_frame = self.work_dir / "latest_ocr_frame.jpg"
        self._httpd = None
        self._thread = None
        self._worker = None
        self._lock = threading.Lock()
        self._active = False
        self._busy = False
        self._visible_frame_count = 0
        self._quality_candidates = []
        self._last_candidate_fid = None
        self._last_ocr_visible_count = 0
        self._last_seen_t = 0.0
        self._ocr = None
        self._ocr_core = None
        self._ocr_module = None
        self.last_result = {
            "ok": False,
            "message": "waiting for board",
            "ocr_text": "",
            "direction": -1,
            "direction_text": "unknown",
            "raw_output": "",
            "timestamp": None,
            "elapsed_ms": 0,
            "fid": None,
        }

    def public_url(self):
        host = get_current_ip() if self.host in ("", "0.0.0.0") else self.host
        return f"http://{host}:{self.port}/"

    def latest_direction(self):
        with self._lock:
            if not self.is_board_active_locked():
                return -1
            return int(self.last_result.get("direction", -1))

    def latest_direction_text(self):
        with self._lock:
            if not self.is_board_active_locked():
                return "no_board"
            return str(self.last_result.get("direction_text", "unknown"))

    def is_board_active_locked(self):
        if self._active:
            return True
        if not self.lost_hold_enabled or self.lost_hold_seconds <= 0.0:
            return False
        if self._last_seen_t <= 0.0:
            return False
        return (time.time() - self._last_seen_t) <= self.lost_hold_seconds

    def is_board_active(self):
        with self._lock:
            return bool(self.is_board_active_locked())

    def is_busy(self):
        with self._lock:
            return bool(self._busy)

    def latest_result_identity(self):
        with self._lock:
            return (
                self.last_result.get("fid"),
                self.last_result.get("timestamp"),
                self.last_result.get("direction"),
                self.last_result.get("message"),
            )

    def sync_runtime_args(self):
        new_core = int(getattr(self.args, "board_ocr_rknn_core", BOARD_OCR_RKNN_CORE_DEFAULT))
        self.ocr_stride = max(
            1,
            int(getattr(self.args, "board_ocr_stride", BOARD_OCR_STRIDE_DEFAULT)),
        )
        self.lost_hold_enabled = int(
            getattr(self.args, "board_ocr_lost_hold_enabled", BOARD_OCR_LOST_HOLD_ENABLED_DEFAULT)
        ) == 1
        self.lost_hold_seconds = max(
            0.0,
            float(
                getattr(
                    self.args,
                    "board_ocr_lost_hold_seconds",
                    BOARD_OCR_LOST_HOLD_SECONDS_DEFAULT,
                )
            ),
        )
        self.min_score = float(
            getattr(self.args, "board_ocr_min_score", BOARD_OCR_MIN_SCORE_DEFAULT)
        )
        self.crop_padding = max(0, int(getattr(self.args, "board_ocr_crop_padding", 24)))
        self.input_scale = max(1.0, float(getattr(self.args, "board_ocr_input_scale", 1.5)))
        if self.rknn_core != new_core:
            self.rknn_core = new_core
        if self._ocr is not None and self._ocr_core != self.rknn_core and not self.is_busy():
            try:
                self._ocr.release()
            except Exception:
                pass
            self._ocr = None
            self._ocr_core = None
            self._ocr_module = None

    def start(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def _send_bytes(self, body, content_type, code=200):
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, data, code=200):
                body = json.dumps(data, ensure_ascii=False).encode("utf-8")
                self._send_bytes(body, "application/json; charset=utf-8", code=code)

            def do_GET(self):
                route = self.path.split("?", 1)[0]
                if route in ("/", "/index.html"):
                    self._send_bytes(owner.page_html().encode("utf-8"), "text/html; charset=utf-8")
                    return
                if route == "/result":
                    with owner._lock:
                        result = dict(owner.last_result)
                    self._send_json(result)
                    return
                if route == "/latest_frame.jpg" and owner.latest_frame.exists():
                    self._send_bytes(owner.latest_frame.read_bytes(), "image/jpeg")
                    return
                self.send_error(404)

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._ocr is not None:
            try:
                self._ocr.release()
            except Exception:
                pass
            self._ocr = None

    def page_html(self):
        with self._lock:
            result = dict(self.last_result)
            busy = self._busy
            active = self._active
        status_class = "ok" if result.get("ok") else "bad"
        frame_html = ""
        if self.latest_frame.exists():
            frame_html = f"<img src='/latest_frame.jpg?t={int(time.time())}' alt='latest board frame'>"
        return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="refresh" content="2">
  <title>Board OCR</title>
  <style>
    body {{ margin:0; background:#10131a; color:#eef3ff; font-family:Arial, sans-serif; }}
    main {{ max-width:980px; margin:0 auto; padding:26px 20px 42px; }}
    h1 {{ margin:0 0 16px; font-size:28px; }}
    .panel {{ border:1px solid #263348; border-radius:8px; padding:16px; margin:14px 0; background:#151b26; }}
    .ok {{ color:#1fe673; }}
    .bad {{ color:#ff6b73; }}
    .muted {{ color:#9fb0c9; font-size:14px; }}
    .result {{ font-size:22px; line-height:1.6; }}
    img {{ display:block; width:100%; max-height:520px; object-fit:contain; background:#05070b; border-radius:8px; }}
    pre {{ white-space:pre-wrap; word-break:break-word; color:#ced7e8; background:#0b0f17; border-radius:6px; padding:12px; max-height:360px; overflow:auto; }}
  </style>
</head>
<body>
<main>
  <h1>Board OCR</h1>
  <section class="panel result">
    <div>State: <strong class="{status_class}">{html.escape(str(result.get("message", "")))}</strong></div>
    <div>Board: <strong>{html.escape(str(active))}</strong></div>
    <div>Busy: <strong>{html.escape(str(busy))}</strong></div>
    <div>OCR: <strong>{html.escape(str(result.get("ocr_text", "")))}</strong></div>
    <div>Direction: <strong>{html.escape(str(result.get("direction_text", "")))}</strong>
      <span>({html.escape(str(result.get("direction", "")))})</span></div>
    <div class="muted">time: {html.escape(str(result.get("timestamp", "")))} | fid: {html.escape(str(result.get("fid", "")))} | elapsed: {html.escape(str(result.get("elapsed_ms", 0)))} ms</div>
  </section>
  <section class="panel">{frame_html}</section>
  <section class="panel"><pre>{html.escape(str(result.get("raw_output", "")))}</pre></section>
</main>
</body>
</html>"""

    def best_board_detection(self, detections):
        boards = [
            det
            for det in detections or []
            if is_board_detection_label(det.get("label"))
            and float(det.get("score", 0.0)) >= self.min_score
        ]
        if not boards:
            return None
        return max(boards, key=lambda det: float(det.get("score", 0.0)))

    def crop_board(self, frame, detection):
        height, width = frame.shape[:2]
        box = detection.get("box")
        if not box or len(box) != 4:
            return frame.copy()
        left, top, right, bottom = [int(round(float(value))) for value in box]
        pad = self.crop_padding
        left = max(0, left - pad)
        top = max(0, top - pad)
        right = min(width - 1, right + pad)
        bottom = min(height - 1, bottom + pad)
        if right <= left or bottom <= top:
            return frame.copy()
        return frame[top : bottom + 1, left : right + 1].copy()

    def prepare_ocr_candidate(self, image):
        if image is None or image.size == 0:
            return image, 0.0, 0.0
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        size_factor = math.sqrt(max(1.0, float(min(image.shape[:2]))))
        quality = sharpness * size_factor
        return image, sharpness, quality

    @staticmethod
    def enhance_ocr_image(image, scale):
        ocr_image = image
        scale = max(1.0, float(scale))
        if scale > 1.0:
            ocr_image = cv2.resize(
                image,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC,
            )
        blurred = cv2.GaussianBlur(ocr_image, (0, 0), 0.8)
        return cv2.addWeighted(ocr_image, 1.25, blurred, -0.25, 0.0)

    def update(self, frame, detections, fid):
        self.sync_runtime_args()
        detection = self.best_board_detection(detections)
        if detection is None:
            with self._lock:
                self._active = False
                self._visible_frame_count = 0
                self._quality_candidates = []
                self._last_candidate_fid = None
                self._last_ocr_visible_count = 0
                if not self._busy and not self.is_board_active_locked():
                    self.last_result = {
                        "ok": False,
                        "message": "waiting for board",
                        "ocr_text": "",
                        "direction": -1,
                        "direction_text": "no_board",
                        "raw_output": "",
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "elapsed_ms": 0,
                        "fid": int(fid),
                    }
            return False

        image, sharpness, quality = self.prepare_ocr_candidate(
            self.crop_board(frame, detection)
        )
        score = float(detection.get("score", 0.0))
        best = None
        with self._lock:
            self._active = True
            self._last_seen_t = time.time()
            self._visible_frame_count += 1
            visible_frame_count = self._visible_frame_count
            if self._busy:
                return True
            if (
                self._last_ocr_visible_count > 0
                and visible_frame_count - self._last_ocr_visible_count < self.ocr_stride
            ):
                return True
            if self._last_candidate_fid != int(fid):
                self._last_candidate_fid = int(fid)
                self._quality_candidates.append(
                    {
                        "image": image,
                        "fid": int(fid),
                        "score": score,
                        "sharpness": sharpness,
                        "quality": quality,
                    }
                )
                self._quality_candidates = self._quality_candidates[-3:]
            if len(self._quality_candidates) < 3:
                self.last_result = {
                    "ok": False,
                    "message": f"collecting clear frames {len(self._quality_candidates)}/3",
                    "ocr_text": "",
                    "direction": -1,
                    "direction_text": "collecting",
                    "raw_output": "",
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "elapsed_ms": 0,
                    "fid": int(fid),
                    "board_score": score,
                    "sharpness": sharpness,
                }
                return True
            best = max(self._quality_candidates, key=lambda item: item["quality"])
            self._quality_candidates = []
            self._last_ocr_visible_count = visible_frame_count
            self._busy = True
            self.last_result = {
                "ok": False,
                "message": "running RKNN OCR on best frame",
                "ocr_text": "",
                "direction": -1,
                "direction_text": "unknown",
                "raw_output": "",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_ms": 0,
                "fid": int(best["fid"]),
                "board_score": float(best["score"]),
                "sharpness": float(best["sharpness"]),
            }

        self._worker = threading.Thread(
            target=self._run_worker,
            args=(
                best["image"],
                int(best["fid"]),
                float(best["score"]),
                self.input_scale,
                float(best["sharpness"]),
            ),
            daemon=True,
        )
        self._worker.start()
        return True

    def _ensure_rknn_ocr(self):
        if self._ocr is not None:
            return self._ocr

        script_path = self.rknn_dir / "ppocr3_rknn_shm_ocr.py"
        if not script_path.exists():
            raise FileNotFoundError(f"missing RKNN OCR script: {script_path}")

        spec = importlib.util.spec_from_file_location("give_yt_ppocr3_rknn", str(script_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"failed to import RKNN OCR script: {script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self._ocr_module = module

        model_dir = self.rknn_dir / "models"
        ocr_args = SimpleNamespace(
            model_dir=str(model_dir),
            det_model="",
            rec_model="",
            cls_model="",
            dict=str(model_dir / "ppocr_keys_v1.txt"),
            core=self.rknn_core,
            det_width=640,
            det_height=640,
            rec_width=320,
            rec_height=48,
            cls_width=192,
            cls_height=48,
            det_thresh=0.30,
            box_thresh=0.60,
            unclip_ratio=1.60,
            min_box_size=3.0,
            rec_score_thresh=0.0,
            cls_thresh=0.90,
            input_type="uint8",
            save_crops="",
        )
        self._ocr = module.PPOCRv3Rknn(ocr_args)
        self._ocr_core = self.rknn_core
        return self._ocr

    def _run_worker(self, image, fid, score, input_scale, sharpness):
        start_t = time.time()
        try:
            ocr_image = self.enhance_ocr_image(image, input_scale)
            if not cv2.imwrite(str(self.latest_frame), ocr_image):
                raise RuntimeError("failed to write board OCR frame")
            ocr = self._ensure_rknn_ocr()
            results = ocr.ocr(ocr_image)
            ocr_text = "".join(item.get("text", "") for item in results)
            parsed = parse_ocr_text_direction(ocr_text)
            decision_source = "local_fallback"
            wenxin_answer = ""
            if ocr_text.strip():
                try:
                    from wenxin_api_example import judge_direction_from_ocr_text

                    wenxin_result = judge_direction_from_ocr_text(ocr_text)
                    wenxin_direction = int(wenxin_result.get("direction", -1))
                    wenxin_answer = str(wenxin_result.get("answer", ""))
                    if wenxin_direction in (0, 1):
                        parsed = {
                            "ocr_text": ocr_text,
                            "direction": wenxin_direction,
                            "direction_text": "left" if wenxin_direction == 1 else "right",
                        }
                        decision_source = "wenxin"
                except Exception as wenxin_exc:
                    wenxin_answer = f"ERROR: {wenxin_exc}"
                    log_verbose(self.args, f"[WENXIN WARN] fid={fid} {wenxin_exc}")
            raw_output = json.dumps(
                {
                    "ocr": results,
                    "decision_source": decision_source,
                    "wenxin_answer": wenxin_answer,
                },
                ensure_ascii=False,
            )
            result = {
                "ok": True,
                "message": f"done:{decision_source}",
                "ocr_text": parsed["ocr_text"],
                "direction": parsed["direction"],
                "direction_text": parsed["direction_text"],
                "raw_output": raw_output,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_ms": int((time.time() - start_t) * 1000),
                "fid": int(fid),
                "board_score": float(score),
                "sharpness": float(sharpness),
            }
            log_verbose(
                self.args,
                f"[OCR] fid={fid} text={result['ocr_text']} "
                f"source={decision_source} "
                f"direction={result['direction']} sharpness={sharpness:.1f} "
                f"elapsed={result['elapsed_ms']}ms",
            )
        except Exception as exc:
            result = {
                "ok": False,
                "message": str(exc),
                "ocr_text": "",
                "direction": -1,
                "direction_text": "error",
                "raw_output": "",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_ms": int((time.time() - start_t) * 1000),
                "fid": int(fid),
                "board_score": float(score),
                "sharpness": float(sharpness),
            }
            log_verbose(self.args, f"[OCR WARN] fid={fid} {exc}")
        finally:
            with self._lock:
                self.last_result = result
                self._busy = False

def draw_polyline(image, points, color, thickness=2, radius=4):
    pts = [safe_int_point(point) for point in points or []]
    pts = [point for point in pts if point is not None]
    if len(pts) >= 2:
        arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(image, [arr], False, color, thickness, cv2.LINE_AA)
    for point in pts:
        cv2.circle(image, point, radius, color, -1, cv2.LINE_AA)


def detection_color(label):
    if label == "gold":
        return (0, 215, 255)
    if label == "car":
        return (0, 0, 255)
    if label == "human":
        return (255, 0, 255)
    if is_board_detection_label(label):
        return (255, 255, 0)
    return (220, 220, 220)


def draw_detections(image, detections):
    for det in detections or []:
        label = det.get("label", "?")
        score = float(det.get("score", 0.0))
        color = detection_color(label)
        left, top, right, bottom = [int(v) for v in det.get("box", (0, 0, 0, 0))]
        cv2.rectangle(image, (left, top), (right, bottom), color, 2, cv2.LINE_AA)

        action = det.get("avoidance_action", "")
        caption = f"{label} {score:.2f}"
        if action:
            caption += f" {action}"
        put_text(image, caption, (left, max(18, top - 7)), color=color, scale=0.45)

        points = det.get("points") or {}
        for name, point in points.items():
            point_xy = safe_int_point(point)
            if point_xy is None:
                continue
            cv2.circle(image, point_xy, 4, color, -1, cv2.LINE_AA)

        avoidance_points = det.get("avoidance_points")
        if avoidance_points:
            ordered = [
                avoidance_points.get("top_mid"),
                avoidance_points.get("center"),
                avoidance_points.get("bottom_mid"),
            ]
            draw_polyline(image, ordered, (255, 0, 255), thickness=2, radius=5)

        avoidance_polygon = det.get("avoidance_polygon")
        if avoidance_polygon:
            pts = [safe_int_point(point) for point in avoidance_polygon]
            pts = [point for point in pts if point is not None]
            if len(pts) >= 3:
                poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                overlay = image.copy()
                cv2.fillPoly(overlay, [poly], (0, 0, 255))
                cv2.addWeighted(overlay, 0.18, image, 0.82, 0, dst=image)
                cv2.polylines(image, [poly], True, (255, 0, 255), 2, cv2.LINE_AA)


def draw_forbidden_polygons(image, polygons):
    for polygon in polygons or []:
        pts = [safe_int_point(point) for point in polygon]
        pts = [point for point in pts if point is not None]
        if len(pts) < 3:
            continue
        poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        overlay = image.copy()
        cv2.fillPoly(overlay, [poly], (0, 0, 180))
        cv2.addWeighted(overlay, 0.14, image, 0.86, 0, dst=image)
        cv2.polylines(image, [poly], True, (0, 0, 255), 2, cv2.LINE_AA)


def draw_recognition_roi(image, polygon):
    pts = [safe_int_point(point) for point in polygon or []]
    pts = [point for point in pts if point is not None]
    if len(pts) < 3:
        return
    poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
    overlay = image.copy()
    cv2.fillPoly(overlay, [poly], (0, 130, 255))
    cv2.addWeighted(overlay, 0.16, image, 0.84, 0, dst=image)
    cv2.polylines(image, [poly], True, (0, 130, 255), 3, cv2.LINE_AA)


def draw_ignore_polygons(image, polygons):
    for polygon in polygons or []:
        pts = [safe_int_point(point) for point in polygon or []]
        pts = [point for point in pts if point is not None]
        if len(pts) < 3:
            continue
        poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        overlay = image.copy()
        cv2.fillPoly(overlay, [poly], (0, 70, 255))
        cv2.addWeighted(overlay, 0.18, image, 0.82, 0, dst=image)
        cv2.polylines(image, [poly], True, (0, 70, 255), 2, cv2.LINE_AA)


def clamp_int(value, low, high):
    return int(max(low, min(high, int(round(float(value))))))


def clamp_float(value, low, high):
    return float(max(low, min(high, float(value))))


def build_recognition_roi_polygon(frame_shape, args):
    if not recognition_roi_enabled(args):
        return []

    height, width = frame_shape[:2]
    max_x = max(0, int(width) - 1)
    max_y = max(0, int(height) - 1)
    top_y = clamp_int(args.recognition_roi_top_y, 0, max_y)
    bottom_y = max_y

    top_left_ratio = clamp_float(args.recognition_roi_top_left_ratio, 0.0, 1.0)
    top_right_ratio = clamp_float(args.recognition_roi_top_right_ratio, 0.0, 1.0)
    bottom_left_ratio = clamp_float(args.recognition_roi_bottom_left_ratio, 0.0, 1.0)
    bottom_right_ratio = clamp_float(args.recognition_roi_bottom_right_ratio, 0.0, 1.0)

    top_left_x = clamp_int(top_left_ratio * max_x, 0, max_x)
    top_right_x = clamp_int(top_right_ratio * max_x, 0, max_x)
    bottom_left_x = clamp_int(bottom_left_ratio * max_x, 0, max_x)
    bottom_right_x = clamp_int(bottom_right_ratio * max_x, 0, max_x)

    if top_right_x <= top_left_x:
        top_left_x, top_right_x = 0, max_x
    if bottom_right_x <= bottom_left_x:
        bottom_left_x, bottom_right_x = 0, max_x

    return [
        (bottom_left_x, bottom_y),
        (top_left_x, top_y),
        (top_right_x, top_y),
        (bottom_right_x, bottom_y),
    ]


def build_bottom_ignore_polygon(frame_shape, args):
    if not bottom_ignore_enabled(args):
        return []

    height, width = frame_shape[:2]
    max_x = max(0, int(width) - 1)
    max_y = max(0, int(height) - 1)
    half_width = max(0, int(args.bottom_ignore_half_width))
    ignore_height = max(0, int(args.bottom_ignore_height))
    if half_width <= 0 or ignore_height <= 0:
        return []

    center_x = clamp_int(args.bottom_ignore_center_x, 0, max_x)
    left_x = clamp_int(center_x - half_width, 0, max_x)
    right_x = clamp_int(center_x + half_width, 0, max_x)
    top_y = clamp_int(max_y - ignore_height, 0, max_y)
    bottom_y = max_y
    if right_x <= left_x or bottom_y <= top_y:
        return []

    return [
        (left_x, bottom_y),
        (left_x, top_y),
        (right_x, top_y),
        (right_x, bottom_y),
    ]


def filter_points_inside_polygon(points, polygon):
    kept = []
    removed = []
    if not polygon:
        return list(points or []), removed
    for point in points or []:
        point_xy = safe_int_point(point)
        if point_xy is None:
            continue
        if point_in_polygon(point_xy, polygon):
            kept.append(point_xy)
        else:
            removed.append(point_xy)
    return kept, removed


def filter_points_outside_polygons(points, polygons):
    kept = []
    removed = []
    for point in points or []:
        point_xy = safe_int_point(point)
        if point_xy is None:
            continue
        if any(point_in_polygon(point_xy, polygon) for polygon in polygons or []):
            removed.append(point_xy)
        else:
            kept.append(point_xy)
    return kept, removed


def apply_recognition_roi(binary_result, frame_shape, args):
    polygon = build_recognition_roi_polygon(frame_shape, args)
    ignore_polygon = build_bottom_ignore_polygon(frame_shape, args)
    ignore_polygons = [ignore_polygon] if ignore_polygon else []
    binary_result["recognition_roi_polygon"] = polygon
    binary_result["ignore_polygons"] = ignore_polygons
    binary_result["roi_removed_centers"] = []
    if not polygon and not ignore_polygons:
        return binary_result

    mask = binary_result.get("mask")
    if mask is not None:
        filtered_mask = mask
        if polygon:
            roi_mask = np.zeros_like(mask)
            roi_pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(roi_mask, [roi_pts], 255)
            filtered_mask = cv2.bitwise_and(filtered_mask, roi_mask)
        if ignore_polygons:
            ignore_mask = np.zeros_like(mask)
            for ignore in ignore_polygons:
                ignore_pts = np.array(ignore, dtype=np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(ignore_mask, [ignore_pts], 255)
            filtered_mask = cv2.bitwise_and(filtered_mask, cv2.bitwise_not(ignore_mask))
        binary_result["mask"] = filtered_mask

    centers = list(binary_result.get("centers", []))
    extra_centers = list(binary_result.get("extra_centers", []))
    removed_centers = []
    removed_extra = []

    if polygon:
        centers, removed_centers = filter_points_inside_polygon(centers, polygon)
        extra_centers, removed_extra = filter_points_inside_polygon(extra_centers, polygon)

    ignore_removed_centers = []
    ignore_removed_extra = []
    if ignore_polygons:
        centers, ignore_removed_centers = filter_points_outside_polygons(
            centers,
            ignore_polygons,
        )
        extra_centers, ignore_removed_extra = filter_points_outside_polygons(
            extra_centers,
            ignore_polygons,
        )

    binary_result["centers"] = centers
    binary_result["extra_centers"] = extra_centers
    binary_result["mst_centers"] = list(centers) + list(extra_centers)
    binary_result["roi_removed_centers"] = (
        removed_centers
        + removed_extra
        + ignore_removed_centers
        + ignore_removed_extra
    )
    binary_result["removed_centers"] = list(binary_result.get("removed_centers", [])) + list(
        binary_result["roi_removed_centers"]
    )
    return binary_result


def detection_box(detection):
    box = detection.get("box")
    if not box or len(box) != 4:
        return None
    left, top, right, bottom = [int(round(float(value))) for value in box]
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def format_obstacle_debug_status(detections, state=None, limit=3):
    rows = []
    for det in detections or []:
        label = str(det.get("label", ""))
        if label not in ("car", "human"):
            continue
        box = detection_box(det)
        if box is None:
            continue
        left, top, right, bottom = box
        center_x = (float(left) + float(right)) * 0.5
        area = float(right - left) * float(bottom - top)
        score = float(det.get("score", 0.0))
        action = str(det.get("avoidance_action", "") or "none")
        rows.append(
            (
                float(bottom),
                area,
                f"{label} {score:.2f} {action} "
                f"box=({left},{top},{right},{bottom}) "
                f"cx={center_x:.1f} by={float(bottom):.1f} area={area:.0f}",
            )
        )

    if not rows:
        return "obstacles=None"

    rows.sort(key=lambda item: (item[0], item[1]), reverse=True)
    text = " | ".join(row[2] for row in rows[: max(1, int(limit))])

    state = state or {}
    avoid_target = state.get("latest_avoid_assist_target_x")
    if avoid_target is None:
        avoid_target = state.get("latest_avoid_target_x")
    if avoid_target is not None:
        text += f" | avoid_target={float(avoid_target):.0f}"
    avoid_gain = state.get("latest_avoid_gain")
    if avoid_gain is not None:
        text += f" gain={float(avoid_gain):.2f}"
    phase = state.get("avoidance_phase")
    if phase:
        text += f" phase={phase}"
    return text


def box_overlaps_y_band(box, startline_y, endline_y, frame_height, margin=0):
    if box is None:
        return False
    _, top, _, bottom = box
    low_y = max(0, min(int(startline_y), int(endline_y)) - int(margin))
    high_y = min(int(frame_height) - 1, max(int(startline_y), int(endline_y)) + int(margin))
    return bottom >= low_y and top <= high_y


def local_avoidance_direction(points, frame_width):
    frame_center_x = int(frame_width) / 2.0
    return "right" if int(points["center"][0]) < frame_center_x else "left"


def local_shift_points(points, distance, frame_width, direction):
    max_x = max(0, int(frame_width) - 1)
    shifted = {}
    for name, point in points.items():
        if direction == "left":
            x = max(0, int(point[0]) - int(distance))
        else:
            x = min(max_x, int(point[0]) + int(distance))
        shifted[name] = (x, int(point[1]))
    return shifted


def local_avoidance_polygon(points, avoidance_points):
    return [
        tuple(points["top_mid"]),
        tuple(avoidance_points["top_mid"]),
        tuple(avoidance_points["bottom_mid"]),
        tuple(points["bottom_mid"]),
    ]


def relax_obstacle_band_filter(
    detections,
    frame_width,
    frame_height,
    startline_y,
    endline_y,
    args,
):
    for detection in detections or []:
        label = detection.get("label")
        if label not in ("car", "human"):
            continue
        if detection.get("avoidance_points"):
            continue
        if detection.get("avoidance_action") != "outside_start_end_band":
            continue
        if not box_overlaps_y_band(
            detection_box(detection),
            startline_y,
            endline_y,
            frame_height,
            margin=args.obstacle_band_margin,
        ):
            continue

        points = detection.get("points") or {}
        if not all(name in points for name in ("top_mid", "center", "bottom_mid")):
            continue

        distance = args.car_distance if label == "car" else args.human_distance
        direction = local_avoidance_direction(points, frame_width)
        detection["in_start_end_band"] = True
        detection["band_relaxed"] = True
        detection["avoidance_distance"] = int(distance)
        detection["avoidance_action"] = f"{label}_shift_{direction}_relaxed"
        detection["avoidance_points"] = local_shift_points(
            points,
            distance,
            frame_width,
            direction,
        )
        detection["avoidance_polygon"] = local_avoidance_polygon(
            points,
            detection["avoidance_points"],
        )
    return detections


def car_middle_collision_polygon(
    detection,
    frame_width=None,
    frame_height=None,
    width_ratio=1.0 / 3.0,
    margin_x=0,
    margin_y=0,
):
    if detection.get("label") != "car":
        return None
    box = detection_box(detection)
    if box is None:
        return None
    left, top, right, bottom = box

    ratio = max(0.05, min(1.0, float(width_ratio)))
    center_x = (left + right) / 2.0
    half_width = (right - left) * ratio / 2.0
    margin_x = max(0, int(margin_x))
    margin_y = max(0, int(margin_y))
    max_x = int(frame_width) - 1 if frame_width is not None else right
    max_y = int(frame_height) - 1 if frame_height is not None else bottom
    collision_left = clamp_int(center_x - half_width - margin_x, 0, max_x)
    collision_right = clamp_int(center_x + half_width + margin_x, 0, max_x)
    collision_top = clamp_int(top - margin_y, 0, max_y)
    collision_bottom = clamp_int(bottom + margin_y, 0, max_y)
    if collision_right <= collision_left:
        collision_right = collision_left + 1
    if collision_bottom <= collision_top:
        collision_bottom = collision_top + 1

    return [
        (collision_left, collision_top),
        (collision_right, collision_top),
        (collision_right, collision_bottom),
        (collision_left, collision_bottom),
    ]


def collect_obstacle_mst_points_with_car_middle_zone(detections, args, frame_shape):
    extra_centers = []
    forbidden_polygons = []
    board_flag = 0
    del frame_shape

    for detection in detections or []:
        action = detection.get("avoidance_action")
        if is_board_detection_label(detection.get("label")):
            board_flag = 1

        if action == "reserved_gold" and gold_mst_injection_enabled(args):
            extra_centers.append(tuple(detection["points"]["center"]))
        elif detection.get("avoidance_points"):
            points = detection["avoidance_points"]
            extra_centers.extend(
                [
                    tuple(points["top_mid"]),
                    tuple(points["center"]),
                    tuple(points["bottom_mid"]),
                ]
            )

    return {
        "board_flag": board_flag,
        "extra_centers": extra_centers,
        "forbidden_polygons": forbidden_polygons,
    }


def collect_gold_only_mst_points(detections, args):
    """Reserve visible gold as a target point; ignore car/human for planning."""
    extra_centers = []
    board_flag = 0

    for detection in detections or []:
        label = detection.get("label")
        if is_board_detection_label(label):
            board_flag = 1
            detection["avoidance_action"] = "ignored_board"
            continue

        if label == "gold":
            detection["avoidance_action"] = "reserved_gold"
            center = safe_int_point((detection.get("points") or {}).get("center"))
            if center is not None and gold_mst_injection_enabled(args):
                extra_centers.append(center)
            continue

        if label in ("car", "human"):
            detection["avoidance_action"] = "ignored_no_avoidance"
            detection.pop("avoidance_points", None)
            detection.pop("avoidance_polygon", None)

    return {
        "board_flag": board_flag,
        "extra_centers": extra_centers,
        "forbidden_polygons": [],
    }


def collect_display_only_mst_points(detections):
    """Display detections without letting gold or obstacles change the path."""
    board_flag = 0

    for detection in detections or []:
        label = detection.get("label")
        if is_board_detection_label(label):
            board_flag = 1
            detection["avoidance_action"] = "ignored_board"
        elif label == "gold":
            detection["avoidance_action"] = "ignored_gold_disabled"
            detection.pop("avoidance_points", None)
            detection.pop("avoidance_polygon", None)
        elif label in ("car", "human"):
            detection["avoidance_action"] = "ignored_no_avoidance"
            detection.pop("avoidance_points", None)
            detection.pop("avoidance_polygon", None)

    return {
        "board_flag": board_flag,
        "extra_centers": [],
        "forbidden_polygons": [],
    }


def disable_gold_planning(detections):
    """Keep gold visible in overlays while preventing it from changing the path."""
    for detection in detections or []:
        if detection.get("label") != "gold":
            continue
        detection["avoidance_action"] = "ignored_gold_disabled"
        detection.pop("avoidance_points", None)
        detection.pop("avoidance_polygon", None)
    return detections


def draw_dashed_line(image, start, end, color, thickness=2, dash_length=12, gap_length=8):
    start = safe_int_point(start)
    end = safe_int_point(end)
    if start is None or end is None:
        return

    dx = float(end[0] - start[0])
    dy = float(end[1] - start[1])
    distance = float(np.hypot(dx, dy))
    if distance <= 0.0:
        cv2.circle(image, start, max(2, thickness + 1), color, -1, cv2.LINE_AA)
        return

    step = float(max(1, dash_length + gap_length))
    t = 0.0
    while t < distance:
        dash_end = min(distance, t + dash_length)
        p1 = (
            int(round(start[0] + dx * (t / distance))),
            int(round(start[1] + dy * (t / distance))),
        )
        p2 = (
            int(round(start[0] + dx * (dash_end / distance))),
            int(round(start[1] + dy * (dash_end / distance))),
        )
        cv2.line(image, p1, p2, color, thickness, cv2.LINE_AA)
        t += step


def point_in_polygon(point, polygon):
    point_xy = safe_int_point(point)
    if point_xy is None or not polygon:
        return False

    pts = [safe_int_point(poly_point) for poly_point in polygon]
    pts = [poly_point for poly_point in pts if poly_point is not None]
    if len(pts) < 3:
        return False

    poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
    return cv2.pointPolygonTest(poly, point_xy, False) >= 0


def line_hits_polygons(start, end, polygons, samples=80):
    start = safe_int_point(start)
    end = safe_int_point(end)
    if start is None or end is None:
        return False

    samples = max(2, int(samples))
    for idx in range(samples + 1):
        t = idx / float(samples)
        point = (
            int(round(start[0] + (end[0] - start[0]) * t)),
            int(round(start[1] + (end[1] - start[1]) * t)),
        )
        if any(point_in_polygon(point, polygon) for polygon in polygons or []):
            return True
    return False


def point_segment_distance(point, start, end):
    point = safe_int_point(point)
    start = safe_int_point(start)
    end = safe_int_point(end)
    if point is None or start is None or end is None:
        return float("inf")

    px, py = float(point[0]), float(point[1])
    ax, ay = float(start[0]), float(start[1])
    bx, by = float(end[0]), float(end[1])
    dx = bx - ax
    dy = by - ay
    denom = dx * dx + dy * dy
    if denom <= 1e-6:
        return float(np.hypot(px - ax, py - ay))
    t = ((px - ax) * dx + (py - ay) * dy) / denom
    t = max(0.0, min(1.0, t))
    closest_x = ax + t * dx
    closest_y = ay + t * dy
    return float(np.hypot(px - closest_x, py - closest_y))


def point_polyline_distance(point, path_points):
    pts = [safe_int_point(p) for p in path_points or []]
    pts = [p for p in pts if p is not None]
    if not pts:
        return float("inf")
    if len(pts) == 1:
        return float(np.hypot(float(point[0]) - pts[0][0], float(point[1]) - pts[0][1]))
    return min(
        point_segment_distance(point, pts[idx], pts[idx + 1])
        for idx in range(len(pts) - 1)
    )


def gold_track_support_distance(center, tracking):
    if not tracking or not tracking.get("has_valid_path"):
        return float("inf")
    guide_points = tracking.get("guide_points") or tracking.get("selected_range_points") or []
    return point_polyline_distance(center, guide_points)


def gold_line_start(frame, tracking):
    height, width = frame.shape[:2]
    if tracking and tracking.get("has_valid_path"):
        startline_point = safe_int_point(tracking.get("startline_point"))
        if startline_point is not None:
            return startline_point
    return (width // 2, height - 1)


def evaluate_gold_reachability(frame, detections, obstacle_summary, tracking, args):
    start = gold_line_start(frame, tracking)
    polygons = obstacle_summary.get("forbidden_polygons", [])
    results = []

    for det in detections or []:
        if det.get("label") != "gold":
            continue

        center = safe_int_point((det.get("points") or {}).get("center"))
        if center is None:
            results.append(
                {
                    "detection": det,
                    "start": start,
                    "end": None,
                    "reachable": False,
                    "reason": "bad_gold_center",
                }
            )
            continue

        action = det.get("avoidance_action", "")
        planner_reserved = action == "reserved_gold"
        blocked = line_hits_polygons(
            start,
            center,
            polygons,
            samples=args.gold_line_samples,
        )
        track_dist = gold_track_support_distance(center, tracking)
        max_track_dist = max(
            0.0,
            float(
                getattr(
                    args,
                    "gold_track_support_max_distance",
                    GOLD_TRACK_SUPPORT_MAX_DISTANCE_DEFAULT,
                )
            ),
        )
        lacks_track_support = (
            gold_require_track_support(args)
            and (not np.isfinite(track_dist) or track_dist > max_track_dist)
        )

        if blocked:
            reachable = False
            reason = "blocked_by_obstacle"
        elif lacks_track_support:
            reachable = False
            if np.isfinite(track_dist):
                reason = f"far_from_track {track_dist:.0f}>{max_track_dist:.0f}"
            else:
                reason = "no_track_support"
        elif planner_reserved or args.gold_reach_ignore_band:
            reachable = True
            reason = "reachable"
        else:
            reachable = False
            reason = action or "not_reserved_by_planner"

        results.append(
            {
                "detection": det,
                "start": start,
                "end": center,
                "reachable": reachable,
                "reason": reason,
                "track_distance": track_dist,
            }
        )
    return results


def best_reachable_gold(reachability, base_target_x, args):
    candidates = []
    for item in reachability or []:
        if not item.get("reachable"):
            continue

        end = safe_int_point(item.get("end"))
        if end is None:
            continue

        detection = item.get("detection") or {}
        score = float(detection.get("score", 0.0))
        if score < float(args.gold_min_score):
            continue

        offset = abs(float(end[0]) - float(base_target_x))
        if offset > float(args.gold_max_offset):
            continue

        # Prefer targets close to the current line target, then closer to the car.
        candidates.append((offset, -float(end[1]), -score, item))

    if not candidates:
        return None
    candidates.sort(key=lambda row: row[:3])
    return candidates[0][3]


def update_gold_stability(candidate, state, args):
    if candidate is None:
        state["gold_seen_frames"] = 0
        state["gold_candidate"] = None
        return 0

    end = safe_int_point(candidate.get("end"))
    last = state.get("gold_candidate")
    if last is not None:
        dist = float(np.hypot(end[0] - last[0], end[1] - last[1]))
    else:
        dist = float("inf")

    if last is not None and dist <= float(args.gold_lock_radius):
        state["gold_seen_frames"] = int(state.get("gold_seen_frames", 0)) + 1
    else:
        state["gold_seen_frames"] = 1
    state["gold_candidate"] = end
    return int(state["gold_seen_frames"])


# ---------------------------------------------------------------------------
# Steering target and obstacle-avoidance state
# ---------------------------------------------------------------------------
# TC264 only receives one x target. These helpers decide the legal output band
# and keep a short avoidance mode alive long enough to recover if the line is
# temporarily lost while going around an obstacle.

def target_x_limits(frame, args):
    width = int(frame.shape[1]) if frame is not None else 640
    low = clamp_float(getattr(args, "target_x_min", 0), 0.0, float(width))
    high = clamp_float(getattr(args, "target_x_max", width), 0.0, float(width))
    if high < low:
        low, high = high, low
    return low, high


def clamp_target_x(frame, args, target_x):
    low, high = target_x_limits(frame, args)
    return max(float(low), min(float(high), float(target_x)))


def start_target_chain(state, tracking, raw_x=None):
    prospect_x = None
    center_error = None
    if tracking:
        prospect_x = tracking.get("prospect_x")
        center_error = tracking.get("center_error")
    state["target_chain"] = {
        "raw_x": None if raw_x is None else float(raw_x),
        "prospect_x": None if prospect_x is None else float(prospect_x),
        "center_error": None if center_error is None else float(center_error),
        "clipped_x": None,
        "filtered_x": None,
        "final_target_x": None,
        "sent_target_x": None,
        "tc264_send_value": None,
        "tx_before_stop": None,
        "tx_after_stop": None,
        "traffic_stop_state": "",
        "traffic_stop_label": "",
        "traffic_stop_score": None,
        "reason": "",
    }
    return state["target_chain"]


def update_target_chain(state, **items):
    chain = state.get("target_chain")
    if not isinstance(chain, dict):
        return
    for key, value in items.items():
        if value is None:
            chain[key] = None
        elif key in ("reason", "traffic_stop_state", "traffic_stop_label"):
            chain[key] = str(value)
        else:
            chain[key] = float(value)


def format_target_chain_value(value):
    if value is None:
        return "None"
    try:
        return f"{float(value):.1f}"
    except (TypeError, ValueError):
        return str(value)


def target_chain_log_text(state):
    chain = state.get("target_chain")
    if not isinstance(chain, dict):
        return ""
    return (
        "[TARGET_CHAIN] "
        f"raw_x={format_target_chain_value(chain.get('raw_x'))} "
        f"prospect_x={format_target_chain_value(chain.get('prospect_x'))} "
        f"clipped_x={format_target_chain_value(chain.get('clipped_x'))} "
        f"filtered_x={format_target_chain_value(chain.get('filtered_x'))} "
        f"final_target_x={format_target_chain_value(chain.get('final_target_x'))} "
        f"sent_target_x={format_target_chain_value(chain.get('sent_target_x'))} "
        f"tc264_send_value={format_target_chain_value(chain.get('tc264_send_value'))} "
        f"traffic_stop={chain.get('traffic_stop_state', '')} "
        f"traffic_label={chain.get('traffic_stop_label', '')} "
        f"traffic_score={format_target_chain_value(chain.get('traffic_stop_score'))} "
        f"tx_before_stop={format_target_chain_value(chain.get('tx_before_stop'))} "
        f"tx_after_stop={format_target_chain_value(chain.get('tx_after_stop'))} "
        f"reason={chain.get('reason', '')}"
    )


def best_detection_for_labels(detections, labels, min_score):
    labels = set(labels)
    candidates = [
        det
        for det in detections or []
        if det.get("label") in labels and float(det.get("score", 0.0)) >= float(min_score)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda det: float(det.get("score", 0.0)))


def traffic_stop_state_from_label(label):
    if label == "light_red":
        return "STOP_RED"
    if label == "light_yellow":
        return "STOP_YELLOW"
    return "IDLE"


def apply_traffic_stop_override(args, state, detections, tx_before):
    """Final TC264 target override for traffic lights.

    Green only releases/permits movement. Red/yellow replace the already chosen
    target with traffic_stop_command.
    """
    now = time.time()
    tx_before = int(tx_before)
    tx_after = tx_before
    min_score = float(getattr(args, "traffic_stop_min_score", TRAFFIC_STOP_MIN_SCORE_DEFAULT))
    hold_seconds = max(
        0.0,
        float(getattr(args, "traffic_stop_hold_seconds", TRAFFIC_STOP_HOLD_SECONDS_DEFAULT)),
    )
    command = int(getattr(args, "traffic_stop_command", TRAFFIC_STOP_COMMAND_DEFAULT))
    release_on_green = int(
        getattr(args, "traffic_stop_release_on_green", TRAFFIC_STOP_RELEASE_ON_GREEN_DEFAULT)
    ) == 1

    info = {
        "enabled": traffic_stop_enabled(args),
        "active": False,
        "state": "OFF",
        "label": "",
        "score": None,
        "box": None,
        "tx_before": tx_before,
        "tx_after": tx_after,
    }

    if not traffic_stop_enabled(args):
        state["traffic_stop_until_t"] = 0.0
        state["traffic_stop_last_label"] = ""
        state["traffic_stop_last_score"] = None
        update_target_chain(
            state,
            tx_before_stop=tx_before,
            tx_after_stop=tx_after,
            traffic_stop_state="OFF",
            traffic_stop_label="",
            traffic_stop_score=None,
        )
        return tx_after, info

    stop_det = best_detection_for_labels(
        detections, ("light_red", "light_yellow"), min_score
    )
    green_det = best_detection_for_labels(detections, ("light_green",), min_score)

    if stop_det is not None:
        label = str(stop_det.get("label", ""))
        score = float(stop_det.get("score", 0.0))
        state_name = traffic_stop_state_from_label(label)
        until_t = now + hold_seconds
        state["traffic_stop_until_t"] = max(
            float(state.get("traffic_stop_until_t", 0.0) or 0.0), until_t
        )
        state["traffic_stop_last_label"] = label
        state["traffic_stop_last_score"] = score
        tx_after = command
        info.update(
            active=True,
            state=state_name,
            label=label,
            score=score,
            box=tuple(stop_det.get("box", ())),
            tx_after=tx_after,
        )
    elif green_det is not None and release_on_green:
        label = str(green_det.get("label", "light_green"))
        score = float(green_det.get("score", 0.0))
        state["traffic_stop_until_t"] = 0.0
        state["traffic_stop_last_label"] = label
        state["traffic_stop_last_score"] = score
        info.update(
            active=False,
            state="GREEN_RELEASE",
            label=label,
            score=score,
            box=tuple(green_det.get("box", ())),
            tx_after=tx_after,
        )
    elif now < float(state.get("traffic_stop_until_t", 0.0) or 0.0):
        label = str(state.get("traffic_stop_last_label", "") or "light_red")
        score = state.get("traffic_stop_last_score", None)
        tx_after = command
        info.update(
            active=True,
            state="HOLD",
            label=label,
            score=None if score is None else float(score),
            box=None,
            tx_after=tx_after,
        )
    else:
        state["traffic_stop_until_t"] = 0.0
        state["traffic_stop_last_label"] = ""
        state["traffic_stop_last_score"] = None
        info.update(active=False, state="IDLE", tx_after=tx_after)

    update_target_chain(
        state,
        sent_target_x=tx_after,
        tc264_send_value=tx_after,
        tx_before_stop=tx_before,
        tx_after_stop=tx_after,
        traffic_stop_state=str(info.get("state", "")),
        traffic_stop_label=str(info.get("label", "")),
        traffic_stop_score=info.get("score"),
    )
    return tx_after, info


def update_obstacle_priority_debug(args, state, final_target_x, traffic_stop_info):
    plan = getattr(args, "latest_lattice_plan", None) or {}
    lattice_mode = str(plan.get("mode", "NORMAL") or "NORMAL")
    lattice_owns = bool(
        plan.get("active", False)
        or plan.get("owns_control", False)
        or lattice_mode
        in ("AVOID", "CHAIN_AVOID", "HOLD", "RECOVER", "BOUNDARY_RECOVER")
    )
    if bool((traffic_stop_info or {}).get("active", False)):
        override_source = "traffic_stop"
    elif lattice_owns:
        override_source = "lattice"
    else:
        override_source = "line"

    info = {
        "priority_trigger": bool(plan.get("priority_trigger", False)),
        "priority_latched": bool(plan.get("priority_latched", False)),
        "priority_label": str(plan.get("priority_label", "") or ""),
        "y2_ratio": float(plan.get("y2_ratio", 0.0) or 0.0),
        "threshold": float(plan.get("threshold", 0.0) or 0.0),
        "lattice_mode": lattice_mode,
        "lattice_target_x": plan.get("target_x"),
        "line_target_x": state.get("priority_line_target_x"),
        "final_target_x": int(final_target_x),
        "override_source": override_source,
    }
    args.latest_obstacle_priority_debug = info
    return info


def obstacle_priority_log_text(args):
    info = getattr(args, "latest_obstacle_priority_debug", None) or {}
    return (
        "[OBSTACLE_PRIORITY] "
        f"priority_trigger={int(bool(info.get('priority_trigger', False)))} "
        f"priority_latched={int(bool(info.get('priority_latched', False)))} "
        f"priority_label={info.get('priority_label') or 'None'} "
        f"y2_ratio={float(info.get('y2_ratio', 0.0) or 0.0):.3f} "
        f"threshold={float(info.get('threshold', 0.0) or 0.0):.3f} "
        f"lattice_mode={info.get('lattice_mode', 'NORMAL')} "
        f"lattice_target_x={format_target_chain_value(info.get('lattice_target_x'))} "
        f"line_target_x={format_target_chain_value(info.get('line_target_x'))} "
        f"final_target_x={format_target_chain_value(info.get('final_target_x'))} "
        f"override_source={info.get('override_source', 'line')}"
    )


def line_emergency_target(frame, tracking, raw_target_x, args):
    if not line_emergency_enabled(args):
        return None, ""
    center_x = float(frame.shape[1]) * 0.5
    prospect_x = float((tracking or {}).get("prospect_x", raw_target_x))
    center_error = float((tracking or {}).get("center_error", prospect_x - center_x))
    abs_err_min = max(0.0, float(getattr(args, "line_emergency_center_error", 0.0)))
    right_emergency_x = float(
        getattr(args, "line_emergency_right_prospect_x", LINE_EMERGENCY_RIGHT_PROSPECT_X_DEFAULT)
    )
    right_warning_x = float(
        getattr(args, "line_warning_right_prospect_x", LINE_WARNING_RIGHT_PROSPECT_X_DEFAULT)
    )
    left_emergency_x = float(
        getattr(args, "line_emergency_left_prospect_x", LINE_EMERGENCY_LEFT_PROSPECT_X_DEFAULT)
    )
    right_ok = center_error >= abs_err_min or prospect_x >= right_emergency_x
    left_ok = center_error <= -abs_err_min or prospect_x <= left_emergency_x
    if prospect_x >= right_emergency_x and right_ok:
        target_x = clamp_target_x(
            frame,
            args,
            getattr(args, "line_emergency_right_target_x", LINE_EMERGENCY_RIGHT_TARGET_X_DEFAULT),
        )
        return target_x, f"emergency_right prospect={prospect_x:.1f} err={center_error:+.1f}"
    if prospect_x >= right_warning_x and center_error > 0.0:
        target_x = clamp_target_x(
            frame,
            args,
            getattr(args, "line_warning_right_target_x", LINE_WARNING_RIGHT_TARGET_X_DEFAULT),
        )
        return target_x, f"warning_right prospect={prospect_x:.1f} err={center_error:+.1f}"
    if prospect_x > 0.0 and prospect_x <= left_emergency_x and left_ok:
        target_x = clamp_target_x(
            frame,
            args,
            getattr(args, "line_emergency_left_target_x", LINE_EMERGENCY_LEFT_TARGET_X_DEFAULT),
        )
        return target_x, f"emergency_left prospect={prospect_x:.1f} err={center_error:+.1f}"
    return None, ""


def avoidance_safe_limits(frame, args):
    output_low, output_high = target_x_limits(frame, args)
    safe_low = clamp_float(
        getattr(args, "avoidance_safe_min_x", AVOIDANCE_SAFE_MIN_X_DEFAULT),
        output_low,
        output_high,
    )
    safe_high = clamp_float(
        getattr(args, "avoidance_safe_max_x", AVOIDANCE_SAFE_MAX_X_DEFAULT),
        output_low,
        output_high,
    )
    if safe_high < safe_low:
        safe_low, safe_high = safe_high, safe_low
    return safe_low, safe_high


def avoidance_shift_direction(detection):
    action = str(detection.get("avoidance_action", ""))
    if "shift_right" in action:
        return "right"
    if "shift_left" in action:
        return "left"

    points = detection.get("points") or {}
    shifted = detection.get("avoidance_points") or {}
    center = safe_int_point(points.get("center"))
    shifted_center = safe_int_point(shifted.get("center"))
    if center is None or shifted_center is None:
        return None
    if shifted_center[0] > center[0]:
        return "right"
    if shifted_center[0] < center[0]:
        return "left"
    return None


def avoidance_recovery_target(frame, args, direction):
    output_low, output_high = target_x_limits(frame, args)
    safe_low, safe_high = avoidance_safe_limits(frame, args)
    center = (safe_low + safe_high) * 0.5
    margin = max(0.0, float(getattr(args, "avoidance_escape_margin", 0.0)))
    if direction == "right":
        return max(output_low, min(output_high, safe_high + margin))
    if direction == "left":
        return max(output_low, min(output_high, safe_low - margin))
    return center


def avoidance_return_target(frame, args, direction):
    output_low, output_high = target_x_limits(frame, args)
    safe_low, safe_high = avoidance_safe_limits(frame, args)
    center = (safe_low + safe_high) * 0.5
    margin = max(0.0, float(getattr(args, "avoidance_return_margin", 0.0)))
    # direction 是“绕障时往哪边躲”。回线阶段要往相反方向拉回来。
    if direction == "right":
        return max(output_low, min(output_high, safe_low - margin))
    if direction == "left":
        return max(output_low, min(output_high, safe_high + margin))
    return center


def lost_line_recovery_target(frame, state, args):
    output_low, output_high = target_x_limits(frame, args)
    center_x = float(frame.shape[1]) * 0.5
    target = state.get("last_valid_line_target_x")
    if target is None:
        target = state.get("line_target_good_x")
    if target is None:
        target = state.get("last_sent_target_x")
    if target is None:
        target = center_x
    return max(output_low, min(output_high, float(target)))


def apply_lost_line_recovery_compensation(target_x, frame, args, lost_elapsed):
    """Pull a stale lost-line target gently back toward the image center."""
    if not lost_line_recovery_compensation_enabled(args):
        return float(target_x), 0.0, 0.0
    center_x = float(frame.shape[1]) * 0.5
    gain = max(0.0, float(getattr(args, "lost_line_recovery_comp_gain", 0.0)))
    max_comp = max(0.0, float(getattr(args, "lost_line_recovery_comp_max", 0.0)))
    ramp_seconds = max(
        0.0,
        float(getattr(args, "lost_line_recovery_comp_ramp_seconds", 0.0)),
    )
    if ramp_seconds <= 1e-6:
        ramp = 1.0
    else:
        ramp = max(0.0, min(1.0, float(lost_elapsed) / ramp_seconds))
    comp = (center_x - float(target_x)) * gain * ramp
    if max_comp > 0.0:
        comp = max(-max_comp, min(max_comp, comp))
    output_low, output_high = target_x_limits(frame, args)
    target_x = max(output_low, min(output_high, float(target_x) + comp))
    return target_x, comp, ramp


def apply_gold_pull_target(line_target_x, gold_point, args):
    gold = safe_int_point(gold_point)
    if gold is None:
        return float(line_target_x), 0.0
    gain = max(0.0, float(getattr(args, "gold_pull_gain", GOLD_PULL_GAIN_DEFAULT)))
    max_pull = max(0.0, float(getattr(args, "gold_pull_max", GOLD_PULL_MAX_DEFAULT)))
    pull = (float(gold[0]) - float(line_target_x)) * gain
    if max_pull > 0.0:
        pull = max(-max_pull, min(max_pull, pull))
    return float(line_target_x) + pull, pull


def detection_overlaps_avoidance_zone(detection, frame, args):
    safe_low, safe_high = avoidance_safe_limits(frame, args)
    box = detection_box(detection)
    if box is not None:
        left, _, right, _ = box
        return right >= safe_low and left <= safe_high

    points = detection.get("points") or {}
    center = safe_int_point(points.get("center"))
    if center is None:
        return False
    return safe_low <= float(center[0]) <= safe_high


def evaluate_lattice_obstacle_priority(detections, frame, args, detection_stale):
    """Return the nearest fresh car/human request for the existing planner."""
    result = {
        "priority_trigger": False,
        "priority_label": "",
        "y2_ratio": 0.0,
        "threshold": 0.0,
    }
    if (
        int(getattr(args, "lattice_obstacle_priority_enabled", 1)) != 1
        or detection_stale
        or frame is None
    ):
        return result

    frame_height = max(1.0, float(frame.shape[0]))
    safe_low, safe_high = avoidance_safe_limits(frame, args)
    best = None
    for detection in detections or []:
        label = str(detection.get("label", ""))
        if label not in ("car", "human"):
            continue
        box = detection_box(detection)
        if box is None:
            continue
        left, _top, right, bottom = box
        if float(right) < float(safe_low) or float(left) > float(safe_high):
            continue
        threshold = float(
            getattr(
                args,
                "lattice_car_priority_y_ratio"
                if label == "car"
                else "lattice_human_priority_y_ratio",
                0.30 if label == "car" else 0.27,
            )
        )
        threshold = max(0.0, min(1.0, threshold))
        y2_ratio = max(0.0, min(1.0, float(bottom) / frame_height))
        candidate = {
            "priority_trigger": bool(y2_ratio >= threshold),
            "priority_label": label,
            "y2_ratio": float(y2_ratio),
            "threshold": float(threshold),
            "margin": float(y2_ratio - threshold),
        }
        if best is None or (
            int(candidate["priority_trigger"]),
            candidate["margin"],
            candidate["y2_ratio"],
        ) > (
            int(best["priority_trigger"]),
            best["margin"],
            best["y2_ratio"],
        ):
            best = candidate

    if best is not None:
        best.pop("margin", None)
        result.update(best)
    return result


def filter_avoidance_by_safe_zone(detections, frame, args):
    """Only obstacles overlapping the 200..440 safety zone affect planning."""
    for det in detections or []:
        label = det.get("label")
        if label not in ("car", "human"):
            continue
        if not det.get("avoidance_points"):
            continue
        if detection_overlaps_avoidance_zone(det, frame, args):
            continue
        det["avoidance_action"] = (
            str(det.get("avoidance_action", "")) + "_outside_safe_x"
        ).strip("_")
        det.pop("avoidance_points", None)
        det.pop("avoidance_polygon", None)
        det["avoidance_distance"] = 0
    return detections


def strip_obstacle_collision_polygons(detections):
    """Use shifted waypoints for avoidance, but do not install car/human boxes."""
    for det in detections or []:
        if det.get("label") not in ("car", "human"):
            continue
        det.pop("avoidance_polygon", None)
        det.pop("car_collision_polygon", None)
        det.pop("raw_avoidance_polygon", None)
    return detections


def active_avoidance_detections(detections):
    active = []
    for det in detections or []:
        if det.get("label") not in ("car", "human"):
            continue
        if not det.get("avoidance_points"):
            continue
        active.append(det)
    return active


def update_avoidance_mode(args, state, detections, tracking):
    if not avoidance_enabled(args):
        state["avoidance_active"] = False
        state["avoidance_direction"] = None
        state["avoidance_phase"] = None
        state["avoidance_lost_since_t"] = None
        state["avoidance_exit_since_t"] = None
        return "avoid=off"

    now = time.time()
    active_dets = active_avoidance_detections(detections)
    if active_dets:
        # Prefer the nearest/lower obstacle because it has the most immediate
        # effect on steering.
        def obstacle_key(det):
            box = detection_box(det)
            bottom = box[3] if box else 0
            return (bottom, float(det.get("score", 0.0)))

        chosen = max(active_dets, key=obstacle_key)
        direction = avoidance_shift_direction(chosen) or state.get("avoidance_direction")
        state["avoidance_active"] = True
        state["avoidance_direction"] = direction or "center"
        state["avoidance_phase"] = "active"
        state["avoidance_last_seen_t"] = now
        state["avoidance_lost_since_t"] = None
        state["avoidance_exit_since_t"] = None
        return f"avoid=active {state['avoidance_direction']}"

    if not state.get("avoidance_active"):
        state["avoidance_phase"] = None
        return "avoid=idle"

    has_valid_path = bool((tracking or {}).get("has_valid_path"))
    if not has_valid_path:
        if state.get("avoidance_lost_since_t") is None:
            state["avoidance_lost_since_t"] = now
        state["avoidance_phase"] = "return_lost"
        state["avoidance_exit_since_t"] = None
        elapsed = now - float(state.get("avoidance_lost_since_t", now))
        timeout = max(0.0, float(getattr(args, "avoidance_lost_recovery_seconds", 0.0)))
        if timeout > 0.0 and elapsed >= timeout:
            state["avoidance_active"] = False
            state["avoidance_direction"] = None
            state["avoidance_phase"] = None
            state["avoidance_lost_since_t"] = None
            return f"avoid=lost_timeout {elapsed:.1f}/{timeout:.1f}"
        return f"avoid=recover {elapsed:.1f}s dir={state.get('avoidance_direction', 'center')}"

    state["avoidance_lost_since_t"] = None
    last_seen = float(state.get("avoidance_last_seen_t", now))
    hold_seconds = max(0.0, float(getattr(args, "avoidance_hold_seconds", 0.0)))
    if now - last_seen <= hold_seconds:
        state["avoidance_phase"] = "return_hold"
        state["avoidance_exit_since_t"] = None
        return f"avoid=hold {now - last_seen:.1f}/{hold_seconds:.1f}"

    if state.get("avoidance_exit_since_t") is None:
        state["avoidance_exit_since_t"] = now
    state["avoidance_phase"] = "return_exit"
    elapsed = now - float(state["avoidance_exit_since_t"])
    stable_seconds = max(
        0.0,
        float(getattr(args, "avoidance_exit_stable_seconds", 0.0)),
    )
    if elapsed >= stable_seconds:
        state["avoidance_active"] = False
        state["avoidance_direction"] = None
        state["avoidance_phase"] = None
        state["avoidance_exit_since_t"] = None
        return "avoid=release"
    return f"avoid=exit_wait {elapsed:.1f}/{stable_seconds:.1f}"


def choose_line_target_x(frame, tracking, args):
    center_x = frame.shape[1] // 2
    if not tracking.get("has_valid_path"):
        return float(center_x), "center_fallback"

    original_target = float(tracking.get("prospect_x", center_x))
    if args.line_target_mode == "average":
        return original_target, "line_avg"

    points = [
        point
        for point in (
            safe_int_point(point)
            for point in (
                tracking.get("selected_range_points")
                or tracking.get("guide_points")
                or []
            )
        )
        if point is not None
    ]
    if not points:
        return original_target, "line_no_points"

    # Very short or almost horizontal paths are usually partial ROI hits. Using
    # them as a lookahead target causes the turn-side twitch seen in debug logs.
    if len(points) < 3:
        return original_target, f"line_bad_points n={len(points)}"

    y_span = max(point[1] for point in points) - min(point[1] for point in points)
    min_span = max(0, int(args.line_lookahead_y))
    if min_span > 0 and y_span < min_span:
        return original_target, f"line_bad_span dy={y_span}"

    points = sorted(points, key=lambda point: (-point[1], point[0]))
    bottom_y = max(point[1] for point in points)
    lookahead_y = max(0, int(args.line_lookahead_y))
    target_y = max(0, bottom_y - lookahead_y)
    target_idx = min(
        range(len(points)),
        key=lambda idx: (abs(points[idx][1] - target_y), abs(points[idx][0] - center_x)),
    )

    window = max(1, int(args.line_lookahead_window))
    half_window = window // 2
    start_idx = max(0, target_idx - half_window)
    end_idx = min(len(points), target_idx + half_window + 1)
    selected = points[start_idx:end_idx]
    target_x = sum(float(point[0]) for point in selected) / float(len(selected))
    reason = f"line_lookahead y={lookahead_y} idx={target_idx}"
    return target_x, reason


def smooth_line_target_x(raw_target_x, frame, state, args, reason):
    center_x = frame.shape[1] / 2.0
    target_x = float(raw_target_x)
    bad_line = str(reason).startswith(
        ("line_no_points", "line_bad_points", "line_bad_span")
    )
    if bad_line:
        hold_target = state.get("line_target_good_x")
        if hold_target is None:
            hold_target = state.get("line_target_filtered_x")
        if hold_target is None:
            hold_target = center_x
        hold_target = float(hold_target)
        state["line_target_filtered_x"] = hold_target
        state["line_bad_frames"] = int(state.get("line_bad_frames", 0)) + 1
        update_target_chain(
            state,
            clipped_x=target_x,
            filtered_x=hold_target,
            reason=f"{reason} hold->{hold_target:.0f}",
        )
        return hold_target, f"{reason} hold->{hold_target:.0f}"

    max_offset = int(getattr(args, "line_target_max_offset", 0))
    if max_offset > 0:
        low = center_x - float(max_offset)
        high = center_x + float(max_offset)
        clamped = max(low, min(high, target_x))
        if abs(clamped - target_x) >= 0.5:
            reason += f" clamp->{clamped:.0f}"
        target_x = clamped
    update_target_chain(state, clipped_x=target_x)

    previous = state.get("line_target_filtered_x")
    if previous is None:
        state["line_target_filtered_x"] = target_x
        state["line_target_good_x"] = target_x
        state["line_bad_frames"] = 0
        update_target_chain(state, filtered_x=target_x, reason=reason)
        return target_x, reason

    jump_limit = int(getattr(args, "line_target_jump_reject_px", 0))
    if jump_limit > 0:
        delta = target_x - float(previous)
        if delta > jump_limit:
            target_x = float(previous) + float(jump_limit)
            reason += f" jump_clip->{target_x:.0f}"
        elif delta < -jump_limit:
            target_x = float(previous) - float(jump_limit)
            reason += f" jump_clip->{target_x:.0f}"
        update_target_chain(state, clipped_x=target_x)

    alpha = max(0.0, min(1.0, float(getattr(args, "line_target_filter_alpha", 1.0))))
    filtered = float(previous) * (1.0 - alpha) + target_x * alpha
    state["line_target_filtered_x"] = filtered
    state["line_target_good_x"] = filtered
    state["line_bad_frames"] = 0
    update_target_chain(state, filtered_x=filtered, reason=reason)
    if abs(filtered - target_x) >= 0.5:
        reason += f" filt->{filtered:.0f}"
        update_target_chain(state, reason=reason)
    return filtered, reason


def slew_limited_target(
    target_x,
    state,
    args,
    low,
    high,
    avoidance_active=False,
    lost_line_active=False,
    direct_target_active=False,
):
    target_x = max(low, min(high, float(target_x)))
    if direct_target_active:
        state["last_target_x"] = target_x
        return target_x
    max_step = int(args.target_slew_px)
    if avoidance_active:
        max_step = max(
            max_step,
            int(getattr(args, "avoidance_target_slew_px", AVOIDANCE_TARGET_SLEW_PX_DEFAULT)),
        )
    if lost_line_active:
        max_step = max(
            max_step,
            int(
                getattr(
                    args,
                    "lost_line_recovery_target_slew_px",
                    LOST_LINE_RECOVERY_TARGET_SLEW_PX_DEFAULT,
                )
            ),
        )
    previous = state.get("last_target_x")
    if previous is None or max_step <= 0:
        state["last_target_x"] = target_x
        return target_x

    delta = target_x - float(previous)
    if delta > max_step:
        target_x = float(previous) + max_step
    elif delta < -max_step:
        target_x = float(previous) - max_step
    target_x = max(low, min(high, target_x))
    state["last_target_x"] = target_x
    return target_x


def detector_worker_enabled(args):
    return int(getattr(args, "detector_worker_enabled", 1)) == 1


def detector_worker_active(args):
    return detector_worker_enabled(args) and not bool(getattr(args, "no_model", False))


def ocr_worker_enabled(args):
    return int(getattr(args, "ocr_worker_enabled", 1)) == 1


def detector_core_ids(args):
    """Return unique RK3588 detector cores in the configured order."""
    core_mask = str(getattr(args, "detector_rknn_core_mask", "") or "").strip()
    core_ids = []
    for item in core_mask.replace("，", ",").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            core_id = int(item)
        except ValueError:
            continue
        if core_id in (0, 1, 2) and core_id not in core_ids:
            core_ids.append(core_id)

    if not core_ids:
        base_core = int(
            getattr(args, "detector_rknn_core", getattr(args, "model_core", 0))
        )
        if base_core not in (0, 1, 2):
            base_core = 0
        requested = max(1, min(3, int(getattr(args, "model_tpes", 1))))
        core_ids = [((base_core + idx) % 3) for idx in range(requested)]
    return core_ids


def apply_async_core_settings(args):
    """Map detector/OCR worker core choices back to the existing model args."""
    core_ids = detector_core_ids(args)
    args.detector_rknn_cores = tuple(core_ids)
    args.model_core = int(core_ids[0])
    args.model_tpes = len(core_ids)
    args._detector_core_mask_notice = (
        f"detector runtimes={len(core_ids)} cores={','.join(str(v) for v in core_ids)}"
    )
    if ocr_worker_enabled(args) and hasattr(args, "ocr_rknn_core"):
        args.board_ocr_rknn_core = int(getattr(args, "ocr_rknn_core", args.board_ocr_rknn_core))
        if board_ocr_enabled(args) and args.board_ocr_rknn_core in core_ids:
            args._detector_core_mask_notice += (
                f" [WARN: OCR core {args.board_ocr_rknn_core} overlaps detector]"
            )


def lattice_planner_enabled(args):
    return (
        avoidance_enabled(args)
        and str(getattr(args, "avoidance_planner", "legacy")) == "lattice"
        and int(getattr(args, "lattice_enabled", 1)) == 1
    )


def parse_lattice_offsets(args):
    text = str(getattr(args, "lattice_offsets", "") or "").strip()
    offsets = []
    for item in text.replace("，", ",").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            offsets.append(float(item))
        except ValueError:
            continue
    return offsets or [-220.0, -180.0, -140.0, -100.0, -60.0, -20.0, 0.0, 80.0, 140.0]


def get_centerline_points(tracking):
    if not tracking:
        return None
    for key in ("selected_range_points", "guide_points", "path_points", "points"):
        pts = tracking.get(key)
        if pts is not None and len(pts) >= 4:
            valid = []
            for point in pts:
                point_xy = safe_int_point(point)
                if point_xy is not None:
                    valid.append((float(point_xy[0]), float(point_xy[1])))
            if len(valid) >= 4:
                return valid
    return None


def resample_polyline_by_y_or_arclength(points, n):
    """Stable reference-line resampling. Direction is vehicle-near to forward."""
    n = max(2, int(n))
    pts = [safe_int_point(point) for point in points or []]
    pts = [point for point in pts if point is not None]
    if len(pts) < 2:
        return []

    # Image y grows downward; vehicle-near points should come first.
    pts = sorted(pts, key=lambda item: float(item[1]), reverse=True)
    deduped = []
    for point in pts:
        if not deduped or np.hypot(point[0] - deduped[-1][0], point[1] - deduped[-1][1]) >= 1.0:
            deduped.append((float(point[0]), float(point[1])))
    if len(deduped) < 2:
        return deduped

    distances = [0.0]
    for idx in range(1, len(deduped)):
        px, py = deduped[idx - 1]
        x, y = deduped[idx]
        distances.append(distances[-1] + float(np.hypot(x - px, y - py)))
    total = distances[-1]
    if total <= 1e-6:
        return deduped[:1] * n

    result = []
    sample_s = np.linspace(0.0, total, n)
    seg_idx = 0
    for s in sample_s:
        while seg_idx + 1 < len(distances) and distances[seg_idx + 1] < s:
            seg_idx += 1
        if seg_idx + 1 >= len(deduped):
            result.append(deduped[-1])
            continue
        s0 = distances[seg_idx]
        s1 = distances[seg_idx + 1]
        ratio = 0.0 if s1 <= s0 else (float(s) - s0) / (s1 - s0)
        x0, y0 = deduped[seg_idx]
        x1, y1 = deduped[seg_idx + 1]
        result.append((x0 + (x1 - x0) * ratio, y0 + (y1 - y0) * ratio))
    return result


class AsyncDetectionWorker:
    """Latest-only multi-core RKNN pool; callers never wait for inference."""

    def __init__(self, args, create_recognizer_fn):
        self.args = args
        self.create_recognizer_fn = create_recognizer_fn
        self._condition = threading.Condition()
        self.core_ids = list(
            getattr(args, "detector_rknn_cores", detector_core_ids(args))
        )
        if not self.core_ids:
            self.core_ids = [0]
        self.queue_size = max(
            1, int(getattr(args, "detector_input_queue_size", 1))
        )
        self._pending = deque(maxlen=self.queue_size)
        self._latest = {
            "fid": 0,
            "timestamp": 0.0,
            "elapsed_ms": 0,
            "detections": [],
            "raw_detections": [],
            "source_frame": None,
            "core_id": None,
            "worker_count": len(self.core_ids),
            "ready_workers": 0,
            "dropped_frames": 0,
            "detector_fps": 0.0,
            "stale": True,
            "ok": False,
            "message": "not_started",
        }
        self._stop = False
        self._threads = []
        self._last_submitted_fid = None
        self._last_enqueued_fid = None
        self._dropped_frames = 0
        self._copy_failures = 0
        self._completed_since_fps = 0
        self._completed_total = 0
        self._fps_t = time.monotonic()
        self._detector_fps = 0.0
        self._ready_workers = 0
        self._init_done_workers = 0
        self._init_errors = []

    def start(self):
        with self._condition:
            if self._threads:
                return self._ready_workers
            self._stop = False
            self._latest["message"] = "initializing"

        for worker_index, core_id in enumerate(self.core_ids):
            thread = threading.Thread(
                target=self._run,
                args=(worker_index, core_id),
                name=f"AsyncDetectionCore{core_id}",
                daemon=True,
            )
            self._threads.append(thread)
            thread.start()

        timeout = max(
            0.0,
            float(getattr(self.args, "detector_init_timeout_seconds", 30.0)),
        )
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._init_done_workers < len(self.core_ids):
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._condition.wait(timeout=min(0.2, remaining))
            ready = self._ready_workers
            init_done = self._init_done_workers
            errors = list(self._init_errors)

        if ready <= 0 and init_done >= len(self.core_ids):
            self.stop(timeout=1.0)
            details = "; ".join(errors) if errors else "unknown initialization error"
            raise RuntimeError(f"all detector RKNN workers failed: {details}")
        if ready <= 0 and init_done < len(self.core_ids):
            # Initialization may still complete after the timeout. Keep the
            # threads alive, but report the condition instead of pretending the
            # detector is ready.
            with self._condition:
                self._latest.update(
                    {
                        "message": (
                            "detector initialization still pending after "
                            f"{timeout:.1f}s"
                        ),
                        "stale": True,
                        "ok": False,
                    }
                )
        return ready

    def stop(self, timeout=None):
        if timeout is None:
            timeout = float(
                getattr(self.args, "detector_stop_timeout_seconds", 5.0)
            )
        timeout = max(0.0, float(timeout))
        with self._condition:
            self._stop = True
            self._pending.clear()
            self._condition.notify_all()
            threads = list(self._threads)

        deadline = time.monotonic() + timeout
        for thread in threads:
            remaining = max(0.0, deadline - time.monotonic())
            thread.join(timeout=remaining)

        alive = [thread for thread in threads if thread.is_alive()]
        with self._condition:
            self._threads = alive
            if alive:
                self._latest.update(
                    {
                        "message": f"shutdown pending: {len(alive)} worker(s) still alive",
                        "stale": True,
                    }
                )
        return not alive

    def is_alive(self):
        with self._condition:
            return any(thread.is_alive() for thread in self._threads)

    def is_accepting(self):
        with self._condition:
            return not self._stop and any(thread.is_alive() for thread in self._threads)

    def submit(self, frame, fid, timestamp):
        if frame is None:
            return False
        fid = int(fid)
        with self._condition:
            if self._stop:
                return False
            if (
                self._last_submitted_fid is not None
                and fid <= int(self._last_submitted_fid)
            ):
                return False
            # Reserve the monotonic fid before copying so accidental duplicate
            # submitters cannot copy the same full-resolution frame twice.
            self._last_submitted_fid = fid

        try:
            # SharedMemoryFrameSource replaces its latest ndarray rather than
            # mutating it. Copying here makes the NPU task independently owned,
            # and deliberately happens outside the worker condition lock.
            owned_frame = frame.copy()
        except Exception:
            with self._condition:
                self._copy_failures += 1
            raise

        with self._condition:
            if self._stop:
                return False
            # A second submitter could finish copying a newer frame first. Do
            # not enqueue an older frame behind it.
            if (
                self._last_enqueued_fid is not None
                and fid <= int(self._last_enqueued_fid)
            ):
                return False
            if len(self._pending) >= self.queue_size:
                self._pending.popleft()
                self._dropped_frames += 1
            self._pending.append((owned_frame, fid, float(timestamp)))
            self._last_enqueued_fid = fid
            self._condition.notify_all()
        return True

    def get_latest(self, max_age_ms=180):
        now = time.time()
        with self._condition:
            result = dict(self._latest)
            result.update(
                {
                    "worker_count": len(self.core_ids),
                    "ready_workers": self._ready_workers,
                    "dropped_frames": self._dropped_frames,
                    "copy_failures": self._copy_failures,
                    "detector_fps": self._detector_fps,
                    "completed_frames": self._completed_total,
                    "init_errors": list(self._init_errors),
                    "worker_alive": any(
                        thread.is_alive() for thread in self._threads
                    ),
                }
            )
        age_ms = (now - float(result.get("timestamp", 0.0) or 0.0)) * 1000.0
        result["age_ms"] = int(max(0.0, age_ms))
        result["stale"] = bool((not result.get("ok")) or age_ms > float(max_age_ms))
        return result

    def _record_init_failure(self, core_id, exc):
        message = f"core {core_id} init failed: {exc}"
        with self._condition:
            self._init_done_workers += 1
            self._init_errors.append(message)
            if not self._latest.get("ok"):
                self._latest.update(
                    {
                        "core_id": int(core_id),
                        "worker_count": len(self.core_ids),
                        "ready_workers": self._ready_workers,
                        "message": message,
                        "stale": True,
                        "ok": False,
                    }
                )
            self._condition.notify_all()

    def _run(self, worker_index, core_id):
        recognizer = None
        initialized = False
        try:
            try:
                # Runtime creation touches shared RKNN driver/model resources.
                # Load contexts serially, then run inference concurrently.
                with _RKNN_INIT_LOCK:
                    with quiet_process_output(self.args):
                        recognizer = self.create_recognizer_fn(
                            self.args,
                            core_id=int(core_id),
                            tpes=1,
                        )
                initialized = True
                with self._condition:
                    self._ready_workers += 1
                    self._init_done_workers += 1
                    self._latest.update(
                        {
                            "worker_count": len(self.core_ids),
                            "ready_workers": self._ready_workers,
                            "message": "ready",
                        }
                    )
                    self._condition.notify_all()
            except Exception as exc:
                self._record_init_failure(core_id, exc)
                return

            while True:
                with self._condition:
                    while not self._pending and not self._stop:
                        self._condition.wait(timeout=0.2)
                    if self._stop:
                        break
                    frame, fid, timestamp = self._pending.popleft()

                start_t = time.monotonic()
                try:
                    detections = recognizer.detect(frame) or []
                    latest = {
                        "fid": int(fid),
                        "timestamp": float(timestamp),
                        "elapsed_ms": int(
                            (time.monotonic() - start_t) * 1000.0
                        ),
                        "detections": detections,
                        "raw_detections": list(detections),
                        "source_frame": frame,
                        "core_id": int(core_id),
                        "worker_count": len(self.core_ids),
                        "ready_workers": self._ready_workers,
                        "stale": False,
                        "ok": True,
                        "message": "ok",
                    }
                except Exception as exc:
                    latest = {
                        "fid": int(fid),
                        "timestamp": float(timestamp),
                        "elapsed_ms": int(
                            (time.monotonic() - start_t) * 1000.0
                        ),
                        "detections": [],
                        "raw_detections": [],
                        "source_frame": frame,
                        "core_id": int(core_id),
                        "worker_count": len(self.core_ids),
                        "ready_workers": self._ready_workers,
                        "stale": True,
                        "ok": False,
                        "message": str(exc),
                    }

                # Core 0 and Core 1 may finish out of order. An older frame is
                # never allowed to overwrite a newer completed result.
                with self._condition:
                    self._completed_total += 1
                    self._completed_since_fps += 1
                    fps_now = time.monotonic()
                    fps_elapsed = fps_now - self._fps_t
                    if fps_elapsed >= 1.0:
                        self._detector_fps = (
                            self._completed_since_fps / fps_elapsed
                        )
                        self._completed_since_fps = 0
                        self._fps_t = fps_now
                    latest.update(
                        {
                            "detector_fps": self._detector_fps,
                            "completed_frames": self._completed_total,
                            "dropped_frames": self._dropped_frames,
                            "copy_failures": self._copy_failures,
                        }
                    )
                    if int(fid) >= int(self._latest.get("fid", 0)):
                        self._latest = latest
        finally:
            release_recognizer(recognizer)
            if initialized:
                with self._condition:
                    self._ready_workers = max(0, self._ready_workers - 1)
                    self._condition.notify_all()


class IndependentDetectionFeeder:
    """Submit each new captured frame independently of the CPU main loop."""

    def __init__(self, source, detector_worker, args):
        self.source = source
        self.detector_worker = detector_worker
        self.args = args
        self._stop_event = threading.Event()
        self._thread = None
        self._last_fid = None
        self._seen_frames = 0
        self._submitted_frames = 0
        self._input_since_fps = 0
        self._submitted_since_fps = 0
        self._fps_t = time.monotonic()
        self._last_input_t = 0.0
        self._last_submit_t = 0.0
        self._input_fps = 0.0
        self._feed_fps = 0.0
        self._errors = 0
        self._last_error = ""
        self._running = False
        self._lock = threading.Lock()

    def start(self):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True
            self._stop_event.clear()
            self._running = True
            self._thread = threading.Thread(
                target=self._run,
                name="IndependentDetectionFeeder",
                daemon=True,
            )
            thread = self._thread
        thread.start()
        return True

    def stop(self, timeout=None):
        if timeout is None:
            timeout = float(
                getattr(self.args, "detector_stop_timeout_seconds", 5.0)
            )
        self._stop_event.set()
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout=max(0.0, float(timeout)))
        alive = bool(thread is not None and thread.is_alive())
        with self._lock:
            self._running = alive
            if not alive:
                self._thread = None
        return not alive

    def is_alive(self):
        with self._lock:
            return bool(self._thread is not None and self._thread.is_alive())

    def get_stats(self):
        now = time.monotonic()
        with self._lock:
            input_fps = self._input_fps
            feed_fps = self._feed_fps
            if self._last_input_t <= 0.0 or now - self._last_input_t >= 1.5:
                input_fps = 0.0
            if self._last_submit_t <= 0.0 or now - self._last_submit_t >= 1.5:
                feed_fps = 0.0
            return {
                "last_fid": self._last_fid,
                "seen_frames": self._seen_frames,
                "submitted_frames": self._submitted_frames,
                "input_fps": input_fps,
                "feed_fps": feed_fps,
                "errors": self._errors,
                "last_error": self._last_error,
                "alive": bool(
                    self._thread is not None and self._thread.is_alive()
                ),
            }

    def _record_error(self, exc):
        with self._lock:
            self._errors += 1
            self._last_error = str(exc)

    def _update_fps_locked(self, now):
        elapsed = now - self._fps_t
        if elapsed >= 1.0:
            self._input_fps = self._input_since_fps / elapsed
            self._feed_fps = self._submitted_since_fps / elapsed
            self._input_since_fps = 0
            self._submitted_since_fps = 0
            self._fps_t = now

    def _update_idle_fps(self, now):
        with self._lock:
            self._update_fps_locked(now)

    def _run(self):
        poll_seconds = max(
            0.0001,
            float(getattr(self.args, "detector_feed_poll_ms", 0.5)) / 1000.0,
        )
        try:
            while not self._stop_event.is_set():
                try:
                    ok, fid, frame = self.source.get_frame(copy_frame=False)
                except Exception as exc:
                    self._record_error(exc)
                    self._update_idle_fps(time.monotonic())
                    self._stop_event.wait(poll_seconds)
                    continue

                if not ok or frame is None:
                    self._update_idle_fps(time.monotonic())
                    self._stop_event.wait(poll_seconds)
                    continue

                try:
                    fid = int(fid)
                except Exception as exc:
                    self._record_error(exc)
                    self._stop_event.wait(poll_seconds)
                    continue

                input_now = time.monotonic()
                with self._lock:
                    if fid == self._last_fid:
                        is_new = False
                        seen_index = self._seen_frames
                    else:
                        is_new = True
                        self._last_fid = fid
                        self._seen_frames += 1
                        self._input_since_fps += 1
                        self._last_input_t = input_now
                        seen_index = self._seen_frames
                    self._update_fps_locked(input_now)
                if not is_new:
                    self._update_idle_fps(time.monotonic())
                    self._stop_event.wait(poll_seconds)
                    continue

                stride = max(1, int(getattr(self.args, "detector_stride", 1)))
                if seen_index % stride != 0:
                    self._update_idle_fps(time.monotonic())
                    continue

                try:
                    submitted = self.detector_worker.submit(
                        frame,
                        fid,
                        time.time(),
                    )
                except Exception as exc:
                    self._record_error(exc)
                    submitted = False

                now = time.monotonic()
                with self._lock:
                    if submitted:
                        self._submitted_frames += 1
                        self._submitted_since_fps += 1
                        self._last_submit_t = now
                    self._update_fps_locked(now)
        finally:
            with self._lock:
                self._running = False


class DetectionPipelineController:
    """Own the asynchronous detector and enforce feeder-before-worker stop."""

    def __init__(self, source, args, create_recognizer_fn):
        self.source = source
        self.args = args
        self.create_recognizer_fn = create_recognizer_fn
        self.worker = None
        self.feeder = None
        self.signature = None
        self.last_error = ""
        self.next_retry_t = 0.0

    def desired_signature(self):
        return (
            tuple(detector_core_ids(self.args)),
            max(1, int(getattr(self.args, "detector_input_queue_size", 1))),
        )

    def is_running(self):
        return bool(
            self.worker is not None
            and self.feeder is not None
            and self.worker.is_accepting()
            and self.feeder.is_alive()
        )

    def ensure_running(self):
        desired = self.desired_signature()
        if self.is_running() and self.signature == desired:
            return True

        if self.worker is not None or self.feeder is not None:
            if not self.stop():
                return False

        now = time.monotonic()
        if now < self.next_retry_t:
            return False

        apply_async_core_settings(self.args)
        worker = AsyncDetectionWorker(self.args, self.create_recognizer_fn)
        try:
            worker.start()
            feeder = IndependentDetectionFeeder(self.source, worker, self.args)
            feeder.start()
        except Exception as exc:
            try:
                worker.stop(timeout=1.0)
            except Exception:
                pass
            self.last_error = str(exc)
            retry = max(
                0.0,
                float(getattr(self.args, "detector_retry_seconds", 2.0)),
            )
            self.next_retry_t = time.monotonic() + retry
            return False

        self.worker = worker
        self.feeder = feeder
        self.signature = desired
        self.last_error = ""
        self.next_retry_t = 0.0
        return True

    def stop(self):
        feeder_stopped = True
        worker_stopped = True
        if self.feeder is not None:
            feeder_stopped = self.feeder.stop()
            if feeder_stopped:
                self.feeder = None
            else:
                # Never stop or replace the worker while a feeder may still
                # submit into it. Retry shutdown on the next control cycle.
                self.last_error = "detector feeder shutdown timeout"
                return False
        # This ordering is intentional: after the feeder exits, no new frame
        # can enter the worker while its queues/runtimes are shutting down.
        if self.worker is not None:
            worker_stopped = self.worker.stop()
            if worker_stopped:
                self.worker = None
        if feeder_stopped and worker_stopped:
            self.signature = None
            return True
        self.last_error = (
            "detector shutdown timeout: "
            f"feeder_stopped={int(feeder_stopped)} "
            f"worker_stopped={int(worker_stopped)}"
        )
        return False

    def get_latest(self, max_age_ms=180):
        if self.worker is None:
            return {
                "fid": 0,
                "timestamp": 0.0,
                "elapsed_ms": 0,
                "detections": [],
                "raw_detections": [],
                "source_frame": None,
                "core_id": None,
                "worker_count": 0,
                "ready_workers": 0,
                "dropped_frames": 0,
                "detector_fps": 0.0,
                "age_ms": 0,
                "stale": True,
                "ok": False,
                "message": self.last_error or "detector_off",
            }
        return self.worker.get_latest(max_age_ms=max_age_ms)

    def get_feeder_stats(self):
        if self.feeder is None:
            return {
                "input_fps": 0.0,
                "feed_fps": 0.0,
                "submitted_frames": 0,
                "errors": 0,
                "last_error": self.last_error,
                "alive": False,
            }
        return self.feeder.get_stats()


class EventRateMeter:
    """Measure successful event frequency over rolling one-second windows."""

    def __init__(self, window_seconds=1.0, stale_seconds=1.5):
        self.window_seconds = max(0.05, float(window_seconds))
        self.stale_seconds = max(self.window_seconds, float(stale_seconds))
        self._window_start = None
        self._events_in_window = 0
        self._last_event_t = None
        self._fps = 0.0

    def _roll(self, now):
        now = float(now)
        if self._window_start is None:
            self._window_start = now
            return
        elapsed = now - self._window_start
        if elapsed >= self.window_seconds:
            self._fps = self._events_in_window / max(elapsed, 1e-9)
            self._events_in_window = 0
            self._window_start = now

    def mark(self, now=None):
        if now is None:
            now = time.monotonic()
        now = float(now)
        self._roll(now)
        self._events_in_window += 1
        self._last_event_t = now
        return self.get(now)

    def get(self, now=None):
        if now is None:
            now = time.monotonic()
        now = float(now)
        self._roll(now)
        if self._last_event_t is None or now - self._last_event_t >= self.stale_seconds:
            return 0.0
        return float(self._fps)


class _ReferenceLineFrenetLatticePlannerV2:
    """
    Reference-line based simplified Frenet/Lattice local planner.

    V2 adds four protections for junction avoidance:
    1) screen-space left/right costs use the actual candidate follow point;
    2) candidates can be hard-invalidated by image-edge/vehicle-footprint checks;
    3) the reference line is continuity-limited while avoidance owns control;
    4) the returned plan explicitly reports whether a safe candidate exists.
    """

    OBSTACLE_LABELS = {"human", "car", "stone"}
    CONTROL_MODES = {"AVOID", "HOLD", "RECOVER", "CHAIN_AVOID", "STOP", "BOUNDARY_RECOVER"}

    def __init__(self):
        self.tracks = {}
        self.next_track_id = 1
        self.mode = "NORMAL"
        self.locked_side = None
        self.prev_best_d_end = 0.0
        self.prev_follow_x = None
        self.prev_target_x = None
        self.hold_count = 0
        self.safe_count = 0
        self.locked_reference = None
        self.reference_jump_px = 0.0
        self.frame_center_x = 320.0

    def owns_control(self):
        return self.mode in self.CONTROL_MODES

    def update(self, frame, tracking, detections, detection_stale, base_line_target_x, args, state):
        height, width = frame.shape[:2]
        self.frame_center_x = float(width) * 0.5
        timestamp = time.time()
        if not detection_stale:
            self._update_tracks(detections, timestamp)
        self._prune_tracks(timestamp)

        live_reference = self._reference_line(tracking, width, height, base_line_target_x, args)
        if len(live_reference) < 2:
            return self._empty_plan(base_line_target_x, detection_stale)
        reference = self._stabilize_reference(live_reference, args)

        normals = self._normals(reference)
        danger_regions = self._build_danger_regions(width, height, args)
        candidates = self._generate_candidates(reference, normals, width, height, args)
        scored = [self._score_candidate(item, danger_regions, width, height, args) for item in candidates]
        valid = [item for item in scored if item["valid"]]

        # Never silently re-enable a hard-invalid path. If every path violates the
        # hard boundary, return a bounded recovery command instead of selecting an
        # out-of-frame candidate merely because it has the lowest soft cost.
        if not valid:
            return self._boundary_recovery_plan(
                scored=scored,
                width=width,
                base_line_target_x=base_line_target_x,
                danger_regions=danger_regions,
                detection_stale=detection_stale,
                reference=reference,
                args=args,
            )

        best = min(valid, key=lambda item: item["cost"])
        obstacle_present = any(region.get("source") != "stale_keepalive" for region in danger_regions)
        center_blocked = self._centerline_blocked(scored)
        all_dangerous = all(
            item["obs_cost"] >= float(getattr(args, "lattice_stop_cost", 8.0))
            for item in valid
        )
        near_emergency = any(
            float(region["box"][3]) / max(1.0, float(height))
            >= float(getattr(args, "lattice_emergency_y_ratio", 0.90))
            for region in danger_regions
        )
        stop = bool(obstacle_present and near_emergency and all_dangerous)

        active_request = bool(
            obstacle_present
            and (
                center_blocked
                or abs(best["follow_x"] - float(width) * 0.5) >= 10.0
                or self.mode != "NORMAL"
            )
        )
        self._update_mode(active_request, stop, best, args)
        active = bool(active_request or self.owns_control())

        raw_target_x = float(best["follow_x"])
        target_x = self._slew(raw_target_x, args) if active else raw_target_x

        self.prev_best_d_end = float(best["d_end"])
        self.prev_follow_x = float(best["follow_x"])
        self._update_reference_memory(reference)
        if self.mode == "NORMAL":
            self.locked_reference = None

        debug_paths = []
        for item in scored:
            debug_paths.append(
                {
                    "path": item["path"],
                    "d_end": item["d_end"],
                    "follow_x": item["follow_x"],
                    "cost": item["cost"],
                    "obs_cost": item["obs_cost"],
                    "valid": item["valid"],
                    "hard_invalid_reason": item.get("hard_invalid_reason", ""),
                    "best": item is best,
                }
            )
        return {
            "active": active,
            "owns_control": active,
            "has_safe_path": True,
            "hard_boundary_fallback": False,
            "target_x": target_x,
            "mode": self.mode,
            "locked_side": self.locked_side,
            "best_path": best["path"],
            "best_d_end": float(best["d_end"]),
            "best_follow_x": float(best["follow_x"]),
            "best_cost": float(best["cost"]),
            "obs_cost": float(best["obs_cost"]),
            "line_cost": float(best["line_cost"]),
            "smooth_cost": float(best["smooth_cost"]),
            "edge_cost": float(best["edge_cost"]),
            "right_bias_cost": float(best["right_bias_cost"]),
            "left_preference_cost": float(best["left_preference_cost"]),
            "switch_cost": float(best["switch_cost"]),
            "recover_cost": float(best["recover_cost"]),
            "reference_jump_px": float(self.reference_jump_px),
            "stop": stop,
            "debug_paths": debug_paths,
            "debug_regions": danger_regions,
            "detection_stale": bool(detection_stale),
        }

    def _empty_plan(self, target_x, detection_stale):
        return {
            "active": False,
            "owns_control": False,
            "has_safe_path": False,
            "hard_boundary_fallback": False,
            "target_x": float(target_x),
            "mode": self.mode,
            "locked_side": self.locked_side,
            "best_path": [],
            "best_d_end": 0.0,
            "best_follow_x": float(target_x),
            "best_cost": 0.0,
            "obs_cost": 0.0,
            "line_cost": 0.0,
            "smooth_cost": 0.0,
            "edge_cost": 0.0,
            "right_bias_cost": 0.0,
            "left_preference_cost": 0.0,
            "switch_cost": 0.0,
            "recover_cost": 0.0,
            "reference_jump_px": float(self.reference_jump_px),
            "stop": False,
            "debug_paths": [],
            "debug_regions": [],
            "detection_stale": bool(detection_stale),
        }

    def _reference_line(self, tracking, width, height, base_target_x, args):
        n = max(2, int(getattr(args, "lattice_path_points", 18)))
        points = get_centerline_points(tracking)
        if points is not None:
            resampled = resample_polyline_by_y_or_arclength(points, n)
            if len(resampled) >= 2:
                return resampled
        lookahead_y = float(height) * float(getattr(args, "lattice_lookahead_ratio", 0.55))
        return [
            (
                float(width) * 0.5 + (float(base_target_x) - float(width) * 0.5) * t,
                float(height - 1) + (lookahead_y - float(height - 1)) * t,
            )
            for t in np.linspace(0.0, 1.0, n)
        ]

    def _stabilize_reference(self, live_reference, args):
        enabled = int(getattr(args, "lattice_reference_lock_enabled", 1)) == 1
        should_lock = enabled and self.owns_control()
        if not should_lock or self.locked_reference is None:
            self.reference_jump_px = 0.0
            return [(float(x), float(y)) for x, y in live_reference]
        if len(self.locked_reference) != len(live_reference):
            self.locked_reference = resample_polyline_by_y_or_arclength(
                self.locked_reference, len(live_reference)
            )
        if len(self.locked_reference) != len(live_reference):
            return [(float(x), float(y)) for x, y in live_reference]

        alpha = max(0.01, min(1.0, float(getattr(args, "lattice_reference_lock_alpha", 0.50))))
        max_shift = max(1.0, float(getattr(args, "lattice_reference_max_shift_px", 18.0)))
        jumps = []
        stabilized = []
        for old, live in zip(self.locked_reference, live_reference):
            old_x, _old_y = old
            live_x, live_y = live
            delta_x = float(live_x) - float(old_x)
            jumps.append(abs(delta_x))
            delta_x = max(-max_shift, min(max_shift, delta_x))
            new_x = float(old_x) + alpha * delta_x
            stabilized.append((new_x, float(live_y)))
        self.reference_jump_px = float(sum(jumps) / max(1, len(jumps)))
        return stabilized

    def _update_reference_memory(self, reference):
        if self.owns_control():
            self.locked_reference = [(float(x), float(y)) for x, y in reference]

    def _normals(self, reference):
        normals = []
        prev_normal = None
        for idx, point in enumerate(reference):
            prev_pt = reference[max(0, idx - 1)]
            next_pt = reference[min(len(reference) - 1, idx + 1)]
            dx = float(next_pt[0] - prev_pt[0])
            dy = float(next_pt[1] - prev_pt[1])
            norm = float(np.hypot(dx, dy)) + 1e-6
            tx = dx / norm
            ty = dy / norm
            nx = -ty
            ny = tx
            if prev_normal is None and nx < 0:
                nx = -nx
                ny = -ny
            elif prev_normal is not None and nx * prev_normal[0] + ny * prev_normal[1] < 0:
                nx = -nx
                ny = -ny
            normals.append((nx, ny))
            prev_normal = (nx, ny)
        return normals

    def _generate_candidates(self, reference, normals, width, height, args):
        offsets = parse_lattice_offsets(args)
        candidates = []
        n = len(reference)
        vehicle_half_width = max(0.0, float(getattr(args, "lattice_vehicle_half_width", 30.0)))
        hard_margin = max(0.0, float(getattr(args, "lattice_edge_hard_margin", 20.0)))
        effective_margin = vehicle_half_width + hard_margin
        max_out_ratio = max(0.0, min(1.0, float(getattr(args, "lattice_max_out_ratio", 0.05))))
        near_ratio = max(0.1, min(1.0, float(getattr(args, "lattice_near_hard_ratio", 0.55))))
        near_count = max(1, int(np.ceil(float(n) * near_ratio)))

        for d_end in offsets:
            path = []
            out_count = 0
            footprint_out_count = 0
            near_hard_violation = False
            min_vehicle_edge_clearance = float("inf")
            for idx, center in enumerate(reference):
                u = idx / float(max(1, n - 1))
                smooth = 3.0 * u * u - 2.0 * u * u * u
                d = float(d_end) * smooth
                nx, ny = normals[idx]
                x = float(center[0]) + d * nx
                y = float(center[1]) + d * ny
                if x < 0 or x >= width or y < 0 or y >= height:
                    out_count += 1
                footprint_out = (
                    x - vehicle_half_width < 0.0
                    or x + vehicle_half_width >= float(width)
                    or y < 0.0
                    or y >= float(height)
                )
                if footprint_out:
                    footprint_out_count += 1
                vehicle_edge_clearance = min(
                    x - vehicle_half_width,
                    float(width - 1) - (x + vehicle_half_width),
                )
                min_vehicle_edge_clearance = min(min_vehicle_edge_clearance, vehicle_edge_clearance)
                if idx < near_count and vehicle_edge_clearance < hard_margin:
                    near_hard_violation = True
                path.append((x, y))

            out_ratio = footprint_out_count / max(1.0, float(n))
            valid = (not near_hard_violation) and out_ratio <= max_out_ratio
            reasons = []
            if near_hard_violation:
                reasons.append("near_edge")
            if out_ratio > max_out_ratio:
                reasons.append(f"out_ratio={out_ratio:.2f}")
            hard_violation = (
                (1.0 if near_hard_violation else 0.0)
                + max(0.0, out_ratio - max_out_ratio)
                + max(0.0, hard_margin - min_vehicle_edge_clearance) / max(1.0, hard_margin)
            )
            candidates.append(
                {
                    "d_end": float(d_end),
                    "path": path,
                    "out_count": out_count,
                    "footprint_out_count": footprint_out_count,
                    "out_ratio": float(out_ratio),
                    "min_vehicle_edge_clearance": float(min_vehicle_edge_clearance),
                    "hard_violation": float(hard_violation),
                    "hard_invalid_reason": ",".join(reasons),
                    "valid": bool(valid),
                }
            )
        return candidates

    def _update_tracks(self, detections, timestamp):
        seen_track_ids = set()
        obstacles = []
        for det in detections or []:
            label = str(det.get("label", ""))
            if label not in self.OBSTACLE_LABELS:
                continue
            box = detection_box(det)
            if box is None:
                continue
            left, top, right, bottom = box
            obstacles.append(
                {
                    "label": label,
                    "box": tuple(map(float, box)),
                    "cx": (left + right) * 0.5,
                    "cy": (top + bottom) * 0.5,
                    "score": float(det.get("score", 0.0)),
                }
            )

        for obs in obstacles:
            best_id = None
            best_dist = 1e9
            for track_id, track in self.tracks.items():
                if track["label"] != obs["label"] or track_id in seen_track_ids:
                    continue
                dist = float(np.hypot(obs["cx"] - track["cx"], obs["cy"] - track["cy"]))
                if dist < best_dist:
                    best_dist = dist
                    best_id = track_id
            if best_id is not None and best_dist <= 120.0:
                track = self.tracks[best_id]
                measured_vx = obs["cx"] - track["cx"]
                measured_vy = obs["cy"] - track["cy"]
                track["vx"] = 0.6 * track.get("vx", 0.0) + 0.4 * measured_vx
                track["vy"] = 0.6 * track.get("vy", 0.0) + 0.4 * measured_vy
                track.update(obs)
                track["last_seen_t"] = timestamp
                track["missed_frames"] = 0
                seen_track_ids.add(best_id)
            else:
                track_id = self.next_track_id
                self.next_track_id += 1
                self.tracks[track_id] = {
                    **obs,
                    "track_id": track_id,
                    "vx": 0.0,
                    "vy": 0.0,
                    "last_seen_t": timestamp,
                    "missed_frames": 0,
                }
                seen_track_ids.add(track_id)

        for track_id in list(self.tracks.keys()):
            if track_id not in seen_track_ids:
                self.tracks[track_id]["missed_frames"] = int(
                    self.tracks[track_id].get("missed_frames", 0)
                ) + 1

    def _prune_tracks(self, timestamp):
        keepalive_seconds = 0.8
        delete_seconds = 1.5
        for track_id in list(self.tracks.keys()):
            track = self.tracks.get(track_id)
            if not track:
                continue
            age = max(0.0, float(timestamp) - float(track.get("last_seen_t", timestamp)))
            if age > delete_seconds:
                self.tracks.pop(track_id, None)
                continue
            track["stale_keepalive"] = age > keepalive_seconds

    def _build_danger_regions(self, width, height, args):
        regions = []
        steps = max(1, int(getattr(args, "lattice_horizon_steps", 6)))
        for track in self.tracks.values():
            label = track["label"]
            x1, y1, x2, y2 = track["box"]
            vx = float(track.get("vx", 0.0))
            vy = float(track.get("vy", 0.0))
            if label == "human":
                base_expand = float(getattr(args, "lattice_human_base_expand", 75.0))
                uncertainty = float(getattr(args, "lattice_human_uncertainty", 12.0))
            elif label == "stone":
                base_expand = float(getattr(args, "lattice_stone_base_expand", 65.0))
                uncertainty = float(getattr(args, "lattice_stone_uncertainty", 2.0))
            else:
                base_expand = float(getattr(args, "lattice_car_base_expand", 60.0))
                uncertainty = float(getattr(args, "lattice_car_uncertainty", 4.0))
            for step in range(steps):
                expand = base_expand + abs(vx) * step * 1.2 + uncertainty * step
                box = (
                    max(0.0, x1 + vx * step - expand),
                    max(0.0, y1 + vy * step - expand),
                    min(float(width - 1), x2 + vx * step + expand),
                    min(float(height - 1), y2 + vy * step + expand),
                )
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                regions.append(
                    {
                        "box": box,
                        "label": label,
                        "track_id": track.get("track_id"),
                        "step": step,
                        "source": "stale_keepalive" if track.get("stale_keepalive") else "track",
                    }
                )
        return self._merge_regions(regions, args)

    def _merge_regions(self, regions, args):
        gap_limit = float(getattr(args, "lattice_min_merge_gap", 120.0))
        merged = []
        for region in sorted(regions, key=lambda item: (item["step"], item["box"][0])):
            if not merged or merged[-1]["step"] != region["step"]:
                merged.append(dict(region))
                continue
            last = merged[-1]
            lx1, ly1, lx2, ly2 = last["box"]
            x1, y1, x2, y2 = region["box"]
            gap = x1 - lx2
            y_overlap = min(ly2, y2) >= max(ly1, y1)
            if y_overlap and gap < gap_limit:
                last["box"] = (min(lx1, x1), min(ly1, y1), max(lx2, x2), max(ly2, y2))
                last["label"] = f"{last['label']}+{region['label']}"
            else:
                merged.append(dict(region))
        return merged

    def _score_candidate(self, candidate, regions, width, height, args):
        path = candidate["path"]
        risks = []
        for point in path:
            px, py = point
            for region in regions:
                x1, y1, x2, y2 = region["box"]
                if x1 <= px <= x2 and y1 <= py <= y2:
                    y2_ratio = y2 / max(1.0, float(height))
                    if y2_ratio < 0.45:
                        distance_weight = 0.35
                    elif y2_ratio < 0.75:
                        distance_weight = 1.0
                    else:
                        distance_weight = 2.0
                    near = y2_ratio * y2_ratio
                    risks.append(distance_weight * (1.0 + 2.0 * near))
        obs_cost = (max(risks) if risks else 0.0) + 0.25 * sum(risks)

        d_end = float(candidate["d_end"])
        max_abs_offset = max(1.0, max(abs(v) for v in parse_lattice_offsets(args)))
        follow_index = int(getattr(args, "lattice_follow_index", 8))
        follow_index = max(0, min(len(path) - 1, follow_index))
        follow_x = float(path[follow_index][0])
        center_x = float(width) * 0.5
        half_width = max(1.0, center_x)

        line_cost = abs(d_end) / max(1.0, float(width))
        if self.prev_follow_x is None:
            smooth_cost = 0.0
        else:
            smooth_cost = abs(follow_x - float(self.prev_follow_x)) / half_width

        edge_margin = 50.0
        min_edge = min(min(point[0], width - point[0]) for point in path)
        edge_cost = max(0.0, edge_margin - min_edge) / edge_margin
        edge_cost += float(candidate.get("out_count", 0)) / max(1.0, float(len(path)))

        # Absolute screen-space preference. This remains correct even when a
        # junction changes the Frenet reference branch.
        right_bias_cost = max(0.0, follow_x - center_x) / half_width
        preferred_x = center_x - max(0.0, float(getattr(args, "lattice_left_preference_px", 45.0)))
        left_preference_cost = max(0.0, follow_x - preferred_x) / half_width
        if self.mode == "RECOVER":
            left_preference_cost = 0.0

        if follow_x < center_x - 10.0:
            screen_side = "left"
        elif follow_x > center_x + 10.0:
            screen_side = "right"
        else:
            screen_side = "center"

        switch_cost = 0.0
        if self.locked_side == "left":
            if screen_side == "right":
                switch_cost = 1.0
            elif screen_side == "center":
                switch_cost = 0.25
        elif self.locked_side == "right":
            if screen_side == "left":
                switch_cost = 1.0
            elif screen_side == "center":
                switch_cost = 0.25

        # Recover in absolute screen coordinates, not only d_end relative to a
        # potentially shifted junction reference.
        d_recover = abs(d_end) / max_abs_offset
        screen_recover = abs(follow_x - center_x) / half_width
        recover_cost = 0.35 * d_recover + 0.65 * screen_recover if self.mode == "RECOVER" else 0.0

        smooth_weight = float(getattr(args, "lattice_w_smooth", 2.0))
        recover_weight = float(getattr(args, "lattice_w_recover", 1.5))
        if self.mode == "RECOVER":
            smooth_weight *= 0.15
            recover_weight = max(recover_weight * 4.0, 8.0)

        cost = (
            float(getattr(args, "lattice_w_obs", 10.0)) * obs_cost
            + float(getattr(args, "lattice_w_line", 1.0)) * line_cost
            + smooth_weight * smooth_cost
            + float(getattr(args, "lattice_w_edge", 3.0)) * edge_cost
            + float(getattr(args, "lattice_w_right_bias", 1.2)) * right_bias_cost
            + float(getattr(args, "lattice_w_left_preference", 2.5)) * left_preference_cost
            + float(getattr(args, "lattice_w_switch", 4.0)) * switch_cost
            + recover_weight * recover_cost
        )
        return {
            **candidate,
            "follow_x": float(follow_x),
            "screen_side": screen_side,
            "cost": float(cost),
            "obs_cost": float(obs_cost),
            "line_cost": float(line_cost),
            "smooth_cost": float(smooth_cost),
            "edge_cost": float(edge_cost),
            "right_bias_cost": float(right_bias_cost),
            "left_preference_cost": float(left_preference_cost),
            "switch_cost": float(switch_cost),
            "recover_cost": float(recover_cost),
        }

    def _centerline_blocked(self, scored):
        if not scored:
            return False
        center = min(scored, key=lambda item: abs(float(item["d_end"])))
        return float(center.get("obs_cost", 0.0)) > 0.0

    def _boundary_recovery_plan(
        self, scored, width, base_line_target_x, danger_regions, detection_stale, reference, args
    ):
        self.mode = "BOUNDARY_RECOVER"
        self.locked_reference = [(float(x), float(y)) for x, y in reference]
        self.safe_count = 0
        least_bad = min(
            scored,
            key=lambda item: (float(item.get("hard_violation", 0.0)), float(item.get("cost", 0.0))),
        ) if scored else None
        vehicle_half_width = max(0.0, float(getattr(args, "lattice_vehicle_half_width", 30.0)))
        hard_margin = max(0.0, float(getattr(args, "lattice_edge_hard_margin", 20.0)))
        safe_low = vehicle_half_width + hard_margin
        safe_high = float(width - 1) - safe_low
        if safe_high < safe_low:
            safe_low, safe_high = 0.0, float(width - 1)
        raw_target = float(base_line_target_x)
        if least_bad is not None:
            raw_target = float(least_bad.get("follow_x", raw_target))
        raw_target = max(safe_low, min(safe_high, raw_target))
        target_x = self._slew(raw_target, args)
        self.prev_follow_x = float(target_x)
        debug_paths = []
        for item in scored:
            debug_paths.append(
                {
                    "path": item["path"],
                    "d_end": item["d_end"],
                    "follow_x": item.get("follow_x", 0.0),
                    "cost": item.get("cost", 0.0),
                    "obs_cost": item.get("obs_cost", 0.0),
                    "valid": False,
                    "hard_invalid_reason": item.get("hard_invalid_reason", "hard_boundary"),
                    "best": item is least_bad,
                }
            )
        return {
            "active": True,
            "owns_control": True,
            "has_safe_path": False,
            "hard_boundary_fallback": True,
            "target_x": float(target_x),
            "mode": self.mode,
            "locked_side": self.locked_side,
            "best_path": [] if least_bad is None else least_bad.get("path", []),
            "best_d_end": 0.0 if least_bad is None else float(least_bad.get("d_end", 0.0)),
            "best_follow_x": float(target_x),
            "best_cost": 0.0 if least_bad is None else float(least_bad.get("cost", 0.0)),
            "obs_cost": 0.0 if least_bad is None else float(least_bad.get("obs_cost", 0.0)),
            "line_cost": 0.0 if least_bad is None else float(least_bad.get("line_cost", 0.0)),
            "smooth_cost": 0.0 if least_bad is None else float(least_bad.get("smooth_cost", 0.0)),
            "edge_cost": 0.0 if least_bad is None else float(least_bad.get("edge_cost", 0.0)),
            "right_bias_cost": 0.0 if least_bad is None else float(least_bad.get("right_bias_cost", 0.0)),
            "left_preference_cost": 0.0 if least_bad is None else float(least_bad.get("left_preference_cost", 0.0)),
            "switch_cost": 0.0 if least_bad is None else float(least_bad.get("switch_cost", 0.0)),
            "recover_cost": 0.0 if least_bad is None else float(least_bad.get("recover_cost", 0.0)),
            "reference_jump_px": float(self.reference_jump_px),
            "stop": False,
            "debug_paths": debug_paths,
            "debug_regions": danger_regions,
            "detection_stale": bool(detection_stale),
        }

    def _update_mode(self, active, stop, best, args):
        if stop:
            self.mode = "STOP"
            self.safe_count = 0
        elif active:
            self.safe_count = 0
            if self.mode in self.CONTROL_MODES:
                self.mode = "CHAIN_AVOID" if self.mode in ("HOLD", "RECOVER", "BOUNDARY_RECOVER") else "AVOID"
            else:
                self.mode = "AVOID"
            screen_side = str(best.get("screen_side", "center"))
            if screen_side in ("left", "right"):
                self.locked_side = screen_side
            self.hold_count = max(self.hold_count, int(getattr(args, "lattice_hold_frames", 10)))
        else:
            self.safe_count += 1
            if self.mode in ("AVOID", "CHAIN_AVOID") and self.hold_count > 0:
                self.mode = "HOLD"
                self.hold_count -= 1
            elif self.mode in ("HOLD", "AVOID", "CHAIN_AVOID", "BOUNDARY_RECOVER") and self.hold_count <= 0:
                self.mode = "RECOVER"
            elif self.mode == "STOP":
                if self.safe_count >= int(getattr(args, "lattice_safe_frames", 4)):
                    self.mode = "RECOVER"
            elif self.mode == "RECOVER":
                if self.prev_follow_x is not None and abs(float(self.prev_follow_x) - float(self.frame_center_x)) <= 25.0:
                    self.mode = "NORMAL"
                    self.locked_side = None
            else:
                self.mode = "NORMAL"
                self.locked_side = None

    def _slew(self, target_x, args):
        max_step = float(getattr(args, "lattice_target_slew_px", 45.0))
        if self.prev_target_x is None or max_step <= 0:
            self.prev_target_x = float(target_x)
            return float(target_x)
        delta = float(target_x) - float(self.prev_target_x)
        if delta > max_step:
            target_x = float(self.prev_target_x) + max_step
        elif delta < -max_step:
            target_x = float(self.prev_target_x) - max_step
        self.prev_target_x = float(target_x)
        return float(target_x)


class ReferenceLineFrenetLatticePlanner(_ReferenceLineFrenetLatticePlannerV2):
    """
    V3 planner.

    The V2 planner mixed all candidates in one weighted score and used fixed
    screen coordinates for left/right preference. V3 keeps cost scoring inside
    each tier, but performs the side decision hierarchically in Frenet space:

        safe LEFT -> safe CENTER -> safe RIGHT fallback -> least-risk fallback

    Negative d_end is the travel-relative left side because candidate normals
    are kept consistently oriented by _normals(). The selected left path is the
    smallest-magnitude safe left offset, not the maximum left offset.
    """

    CONTROL_MODES = {"AVOID", "HOLD", "RECOVER", "CHAIN_AVOID", "BOUNDARY_RECOVER"}

    def __init__(self):
        super().__init__()
        self.stable_reference = None
        self.entry_reference = None
        self.selection_tier = "NORMAL"
        self.left_safe_count = 0
        self.center_safe_count = 0
        self.right_safe_count = 0
        self.reference_seed = "live"
        self.obstacle_priority_latched = False
        self.obstacle_priority_info = {
            "priority_trigger": False,
            "priority_label": "",
            "y2_ratio": 0.0,
            "threshold": 0.0,
        }

    def update(self, frame, tracking, detections, detection_stale, base_line_target_x, args, state):
        height, width = frame.shape[:2]
        self.frame_center_x = float(width) * 0.5
        timestamp = time.time()
        priority_info = state.get("_lattice_priority_probe")
        if not isinstance(priority_info, dict):
            priority_info = evaluate_lattice_obstacle_priority(
                detections,
                frame,
                args,
                detection_stale,
            )
        priority_info = dict(priority_info)
        priority_trigger = bool(priority_info.get("priority_trigger", False))
        if priority_trigger:
            self.obstacle_priority_latched = True
            self.obstacle_priority_info = priority_info
        elif self.obstacle_priority_latched:
            self.obstacle_priority_info["priority_trigger"] = False
        else:
            self.obstacle_priority_info = priority_info
        if not detection_stale:
            self._update_tracks(detections, timestamp)
        self._prune_tracks(timestamp, args)

        danger_regions = self._build_danger_regions(width, height, args)
        obstacle_present = any(
            region.get("source") != "stale_keepalive" for region in danger_regions
        )

        live_reference = self._reference_line(
            tracking, width, height, base_line_target_x, args
        )
        if len(live_reference) < 2:
            return self._empty_plan_v3(base_line_target_x, detection_stale)
        reference = self._prepare_reference(live_reference, obstacle_present, args)

        normals = self._normals(reference)
        candidates = self._generate_candidates(reference, normals, width, height, args)
        scored = [
            self._score_candidate(item, danger_regions, width, height, args)
            for item in candidates
        ]
        valid = [item for item in scored if item["valid"]]

        if not valid:
            result = self._boundary_recovery_plan(
                scored=scored,
                width=width,
                base_line_target_x=base_line_target_x,
                danger_regions=danger_regions,
                detection_stale=detection_stale,
                reference=reference,
                args=args,
            )
            result.update(self._v3_debug_fields())
            return result

        center_blocked = self._centerline_blocked(scored)
        avoidance_needed = bool(
            priority_trigger or center_blocked or self.owns_control()
        )
        best = self._select_candidate(
            valid=valid,
            obstacle_present=obstacle_present,
            avoidance_needed=avoidance_needed,
            args=args,
        )

        all_dangerous = all(
            item["obs_cost"] >= float(getattr(args, "lattice_stop_cost", 8.0))
            for item in valid
        )
        near_emergency = any(
            float(region["box"][3]) / max(1.0, float(height))
            >= float(getattr(args, "lattice_emergency_y_ratio", 0.90))
            for region in danger_regions
        )
        internal_stop_enabled = int(getattr(args, "lattice_stop_enabled", 1)) == 1
        stop = bool(
            internal_stop_enabled
            and obstacle_present
            and near_emergency
            and all_dangerous
        )

        active_request = bool(
            priority_trigger
            or (
                obstacle_present
                and (center_blocked or self.mode != "NORMAL")
            )
        )
        self._update_mode(active_request, stop, best, args)
        if self.mode == "NORMAL" and not priority_trigger:
            self.obstacle_priority_latched = False
            self.obstacle_priority_info = priority_info
        active = bool(active_request or self.owns_control())

        raw_target_x = float(best["follow_x"])
        target_x = self._slew(raw_target_x, args) if active else raw_target_x

        self.prev_best_d_end = float(best["d_end"])
        self.prev_follow_x = float(best["follow_x"])
        if self.mode == "NORMAL" and not obstacle_present:
            self.locked_reference = None
            self.entry_reference = None

        debug_paths = []
        for item in scored:
            debug_paths.append(
                {
                    "path": item["path"],
                    "d_end": item["d_end"],
                    "follow_x": item["follow_x"],
                    "cost": item["cost"],
                    "obs_cost": item["obs_cost"],
                    "obstacle_safe": item.get("obstacle_safe", False),
                    "frenet_side": item.get("frenet_side", "center"),
                    "valid": item["valid"],
                    "hard_invalid_reason": item.get("hard_invalid_reason", ""),
                    "best": item is best,
                }
            )

        return {
            "active": active,
            "owns_control": active,
            "has_safe_path": bool(best.get("obstacle_safe", False)),
            "hard_boundary_fallback": False,
            "target_x": target_x,
            "mode": self.mode,
            "locked_side": self.locked_side,
            "best_path": best["path"],
            "best_d_end": float(best["d_end"]),
            "best_follow_x": float(best["follow_x"]),
            "best_cost": float(best["cost"]),
            "obs_cost": float(best["obs_cost"]),
            "line_cost": float(best["line_cost"]),
            "smooth_cost": float(best["smooth_cost"]),
            "edge_cost": float(best["edge_cost"]),
            "right_bias_cost": 0.0,
            "left_preference_cost": 0.0,
            "switch_cost": float(best["switch_cost"]),
            "recover_cost": float(best["recover_cost"]),
            "reference_jump_px": float(self.reference_jump_px),
            "stop": stop,
            "debug_paths": debug_paths,
            "debug_regions": danger_regions,
            "detection_stale": bool(detection_stale),
            **self._v3_debug_fields(),
        }

    def _empty_plan_v3(self, target_x, detection_stale):
        result = super()._empty_plan(target_x, detection_stale)
        result.update(self._v3_debug_fields())
        return result

    def _v3_debug_fields(self):
        priority = self.obstacle_priority_info or {}
        return {
            "selection_tier": self.selection_tier,
            "left_safe_count": int(self.left_safe_count),
            "center_safe_count": int(self.center_safe_count),
            "right_safe_count": int(self.right_safe_count),
            "reference_seed": self.reference_seed,
            "priority_trigger": bool(priority.get("priority_trigger", False)),
            "priority_latched": bool(self.obstacle_priority_latched),
            "priority_label": str(priority.get("priority_label", "") or ""),
            "y2_ratio": float(priority.get("y2_ratio", 0.0) or 0.0),
            "threshold": float(priority.get("threshold", 0.0) or 0.0),
        }

    def _prune_tracks(self, timestamp, args=None):
        keepalive_seconds = max(
            0.0, float(getattr(args, "lattice_track_keepalive_seconds", 0.60))
        )
        delete_seconds = max(
            keepalive_seconds + 0.05,
            float(getattr(args, "lattice_track_delete_seconds", 1.10)),
        )
        for track_id in list(self.tracks.keys()):
            track = self.tracks.get(track_id)
            if not track:
                continue
            age = max(
                0.0,
                float(timestamp) - float(track.get("last_seen_t", timestamp)),
            )
            if age > delete_seconds:
                self.tracks.pop(track_id, None)
                continue
            track["stale_keepalive"] = age > keepalive_seconds

    def _prepare_reference(self, live_reference, obstacle_present, args):
        live = [(float(x), float(y)) for x, y in live_reference]
        use_preentry = int(getattr(args, "lattice_preentry_reference_enabled", 1)) == 1

        if self.mode == "NORMAL" and not obstacle_present:
            self._update_stable_reference(live, args)
            self.entry_reference = None
            self.locked_reference = None
            self.reference_jump_px = 0.0
            self.reference_seed = "live_normal"
            return live

        if not use_preentry:
            self.reference_seed = "live_unlocked"
            return self._stabilize_reference(live, args)

        if self.entry_reference is None:
            seed = self.stable_reference if self.stable_reference else live
            seed = resample_polyline_by_y_or_arclength(seed, len(live))
            if len(seed) != len(live):
                seed = live
            self.entry_reference = [(float(x), float(y)) for x, y in seed]
            self.locked_reference = [(float(x), float(y)) for x, y in seed]
            self.reference_seed = "preentry"

        if self.locked_reference is None:
            self.locked_reference = [
                (float(x), float(y)) for x, y in self.entry_reference
            ]

        # Follow camera/vehicle motion slowly while preventing a one-frame
        # junction branch jump. This lock is seeded before the obstacle frame.
        if len(self.locked_reference) != len(live):
            self.locked_reference = resample_polyline_by_y_or_arclength(
                self.locked_reference, len(live)
            )
        if len(self.locked_reference) != len(live):
            self.reference_seed = "live_resample_fallback"
            return live

        alpha = max(
            0.01,
            min(1.0, float(getattr(args, "lattice_reference_lock_alpha", 0.50))),
        )
        max_shift = max(
            1.0, float(getattr(args, "lattice_reference_max_shift_px", 18.0))
        )
        jumps = []
        stabilized = []
        for old, current in zip(self.locked_reference, live):
            old_x, _old_y = old
            live_x, live_y = current
            dx = float(live_x) - float(old_x)
            jumps.append(abs(dx))
            dx = max(-max_shift, min(max_shift, dx))
            stabilized.append((float(old_x) + alpha * dx, float(live_y)))
        self.reference_jump_px = float(sum(jumps) / max(1, len(jumps)))
        self.locked_reference = stabilized
        self.reference_seed = "preentry_locked"
        return stabilized

    def _update_stable_reference(self, live, args):
        alpha = max(
            0.01,
            min(1.0, float(getattr(args, "lattice_stable_reference_alpha", 0.35))),
        )
        if self.stable_reference is None:
            self.stable_reference = [(float(x), float(y)) for x, y in live]
            return
        old = resample_polyline_by_y_or_arclength(self.stable_reference, len(live))
        if len(old) != len(live):
            self.stable_reference = [(float(x), float(y)) for x, y in live]
            return
        self.stable_reference = [
            (
                (1.0 - alpha) * float(old_pt[0]) + alpha * float(new_pt[0]),
                float(new_pt[1]),
            )
            for old_pt, new_pt in zip(old, live)
        ]

    def _score_candidate(self, candidate, regions, width, height, args):
        item = super()._score_candidate(candidate, regions, width, height, args)
        hit_count = 0
        for px, py in item["path"]:
            for region in regions:
                x1, y1, x2, y2 = region["box"]
                if x1 <= px <= x2 and y1 <= py <= y2:
                    hit_count += 1
                    break
        item["obstacle_hit_count"] = int(hit_count)
        item["obstacle_safe"] = bool(hit_count == 0)

        epsilon = max(
            0.0, float(getattr(args, "lattice_side_center_epsilon_px", 12.0))
        )
        d_end = float(item["d_end"])
        if d_end < -epsilon:
            side = "left"
        elif d_end > epsilon:
            side = "right"
        else:
            side = "center"
        item["frenet_side"] = side

        switch_cost = 0.0
        if self.locked_side == "left":
            if side == "right":
                switch_cost = 1.0
            elif side == "center":
                switch_cost = 0.25
        elif self.locked_side == "right":
            if side == "left":
                switch_cost = 1.0
            elif side == "center":
                switch_cost = 0.25
        item["switch_cost"] = float(switch_cost)

        max_abs_offset = max(1.0, max(abs(v) for v in parse_lattice_offsets(args)))
        recover_cost = (
            abs(d_end) / max_abs_offset if self.mode == "RECOVER" else 0.0
        )
        item["recover_cost"] = float(recover_cost)

        smooth_weight = float(getattr(args, "lattice_w_smooth", 2.0))
        recover_weight = float(getattr(args, "lattice_w_recover", 1.5))
        if self.mode == "RECOVER":
            smooth_weight *= 0.15
            recover_weight = max(recover_weight * 4.0, 8.0)

        # Side selection is hierarchical, so fixed screen-left/right terms are
        # deliberately removed from the numeric cost.
        item["right_bias_cost"] = 0.0
        item["left_preference_cost"] = 0.0
        item["cost"] = float(
            float(getattr(args, "lattice_w_obs", 10.0)) * item["obs_cost"]
            + float(getattr(args, "lattice_w_line", 1.0)) * item["line_cost"]
            + smooth_weight * item["smooth_cost"]
            + float(getattr(args, "lattice_w_edge", 3.0)) * item["edge_cost"]
            + float(getattr(args, "lattice_w_switch", 4.0)) * switch_cost
            + recover_weight * recover_cost
        )
        return item

    def _select_candidate(self, valid, obstacle_present, avoidance_needed, args):
        if not valid:
            raise ValueError("_select_candidate requires at least one valid candidate")

        left = [item for item in valid if item.get("frenet_side") == "left"]
        center = [item for item in valid if item.get("frenet_side") == "center"]
        right = [item for item in valid if item.get("frenet_side") == "right"]
        safe_left = [item for item in left if item.get("obstacle_safe")]
        safe_center = [item for item in center if item.get("obstacle_safe")]
        safe_right = [item for item in right if item.get("obstacle_safe")]

        self.left_safe_count = len(safe_left)
        self.center_safe_count = len(safe_center)
        self.right_safe_count = len(safe_right)

        # With no center obstruction, follow the normal reference instead of
        # drifting left merely because an obstacle exists elsewhere in frame.
        if not obstacle_present or (not avoidance_needed and self.mode == "NORMAL"):
            self.selection_tier = "NORMAL_COST"
            return min(valid, key=lambda item: item["cost"])

        if self.mode == "RECOVER" and not obstacle_present:
            self.selection_tier = "RECOVER_CENTER"
            return min(valid, key=lambda item: (abs(float(item["d_end"])), item["cost"]))

        left_first = int(getattr(args, "lattice_left_first_enabled", 1)) == 1
        min_left = max(0.0, float(getattr(args, "lattice_left_min_offset_px", 25.0)))

        if left_first:
            usable_left = [
                item for item in safe_left if abs(float(item["d_end"])) >= min_left
            ]
            if not usable_left:
                usable_left = safe_left
            if usable_left:
                # Minimal sufficient left offset: closest safe negative d to 0.
                self.selection_tier = "LEFT_MIN_SAFE"
                return min(
                    usable_left,
                    key=lambda item: (abs(float(item["d_end"])), item["cost"]),
                )
            if safe_center:
                self.selection_tier = "CENTER_FALLBACK"
                return min(
                    safe_center,
                    key=lambda item: (abs(float(item["d_end"])), item["cost"]),
                )
            if safe_right:
                self.selection_tier = "RIGHT_EMERGENCY"
                return min(
                    safe_right,
                    key=lambda item: (abs(float(item["d_end"])), item["cost"]),
                )

        safe_any = [item for item in valid if item.get("obstacle_safe")]
        if safe_any:
            self.selection_tier = "SAFE_COST_FALLBACK"
            return min(safe_any, key=lambda item: item["cost"])

        # No collision-free discrete candidate exists. Prefer the least-risk
        # left/center path, and use right only when it is objectively safer.
        non_right = left + center
        pool = non_right if non_right else valid
        best_non_right = min(
            pool,
            key=lambda item: (
                float(item.get("obs_cost", 0.0)),
                int(item.get("obstacle_hit_count", 0)),
                item["cost"],
            ),
        )
        best_all = min(
            valid,
            key=lambda item: (
                float(item.get("obs_cost", 0.0)),
                int(item.get("obstacle_hit_count", 0)),
                item["cost"],
            ),
        )
        if (
            best_all.get("frenet_side") == "right"
            and float(best_all.get("obs_cost", 0.0)) + 0.25
            < float(best_non_right.get("obs_cost", 0.0))
        ):
            self.selection_tier = "RIGHT_RISK_ESCAPE"
            return best_all
        self.selection_tier = "NO_CLEAR_LEFT_LEAST_RISK"
        return best_non_right

    def _update_mode(self, active, stop, best, args):
        # When stop output is disabled, STOP is disabled as a planner state too.
        if int(getattr(args, "lattice_stop_enabled", 1)) != 1:
            stop = False
            if self.mode == "STOP":
                self.mode = "RECOVER"

        if stop:
            self.mode = "STOP"
            self.safe_count = 0
        elif active:
            self.safe_count = 0
            if self.mode in self.CONTROL_MODES:
                self.mode = (
                    "CHAIN_AVOID"
                    if self.mode in ("HOLD", "RECOVER", "BOUNDARY_RECOVER")
                    else "AVOID"
                )
            else:
                self.mode = "AVOID"
            side = str(best.get("frenet_side", "center"))
            if side in ("left", "right"):
                self.locked_side = side
            self.hold_count = max(
                self.hold_count, int(getattr(args, "lattice_hold_frames", 10))
            )
        else:
            self.safe_count += 1
            if self.mode in ("AVOID", "CHAIN_AVOID") and self.hold_count > 0:
                self.mode = "HOLD"
                self.hold_count -= 1
            elif self.mode in (
                "HOLD",
                "AVOID",
                "CHAIN_AVOID",
                "BOUNDARY_RECOVER",
            ) and self.hold_count <= 0:
                self.mode = "RECOVER"
            elif self.mode == "RECOVER":
                if self.prev_best_d_end is not None and abs(float(self.prev_best_d_end)) <= 15.0:
                    self.mode = "NORMAL"
                    self.locked_side = None
                    self.entry_reference = None
                    self.locked_reference = None
            else:
                self.mode = "NORMAL"
                self.locked_side = None

    def _slew(self, target_x, args):
        fallback = float(getattr(args, "lattice_target_slew_px", 45.0))
        if self.mode in ("AVOID", "CHAIN_AVOID"):
            max_step = float(getattr(args, "lattice_avoid_slew_px", fallback))
        elif self.mode == "HOLD":
            max_step = float(getattr(args, "lattice_hold_slew_px", fallback))
        elif self.mode in ("RECOVER", "BOUNDARY_RECOVER"):
            max_step = float(getattr(args, "lattice_recover_slew_px", fallback))
        else:
            max_step = fallback
        if self.prev_target_x is None or max_step <= 0:
            self.prev_target_x = float(target_x)
            return float(target_x)
        delta = float(target_x) - float(self.prev_target_x)
        if delta > max_step:
            target_x = float(self.prev_target_x) + max_step
        elif delta < -max_step:
            target_x = float(self.prev_target_x) - max_step
        self.prev_target_x = float(target_x)
        return float(target_x)


def draw_lattice_debug(image, args):
    plan = getattr(args, "latest_lattice_plan", None) or {}
    if not plan:
        return
    debug_enabled = int(getattr(args, "lattice_debug", 1)) == 1
    regions = plan.get("debug_regions", []) if debug_enabled else []
    for region in regions:
        box = region.get("box")
        if not box:
            continue
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 80, 255), 2, cv2.LINE_AA)
    paths = plan.get("debug_paths", []) if debug_enabled else [
        {"path": plan.get("best_path", []), "best": True, "obs_cost": plan.get("obs_cost", 0.0)}
    ]
    for item in paths:
        path = [safe_int_point(point) for point in item.get("path", [])]
        path = [point for point in path if point is not None]
        if len(path) < 2:
            continue
        if item.get("best"):
            color = (0, 255, 0)
            thickness = 3
        elif float(item.get("obs_cost", 0.0)) > float(getattr(args, "lattice_stop_cost", 8.0)) * 0.5:
            color = (0, 0, 255)
            thickness = 1
        else:
            color = (120, 120, 120)
            thickness = 1
        for idx in range(len(path) - 1):
            cv2.line(image, path[idx], path[idx + 1], color, thickness, cv2.LINE_AA)
    mode = plan.get("mode", "NONE")
    txt = (
        f"Lattice {mode} d={float(plan.get('best_d_end', 0.0)):.0f} "
        f"fx={float(plan.get('best_follow_x', 0.0)):.0f} "
        f"cost={float(plan.get('best_cost', 0.0)):.1f} "
        f"obs={float(plan.get('obs_cost', 0.0)):.1f} "
        f"safe={int(bool(plan.get('has_safe_path', False)))} "
        f"tier={str(plan.get('selection_tier', '-'))} "
        f"L/C/R={int(plan.get('left_safe_count', 0))}/"
        f"{int(plan.get('center_safe_count', 0))}/"
        f"{int(plan.get('right_safe_count', 0))} "
        f"ref={str(plan.get('reference_seed', '-'))} "
        f"refJ={float(plan.get('reference_jump_px', 0.0)):.0f} "
        f"stale={int(bool(plan.get('detection_stale', False)))}"
    )
    put_text(image, txt, (8, max(18, image.shape[0] - 44)), color=(0, 255, 180), scale=0.45)


def choose_steering_command(frame, tracking, gold_reachability, detections, detection_stale, args, state):
    center_x = frame.shape[1] // 2
    steering_min, steering_max = target_x_limits(frame, args)
    avoidance_active = bool(state.get("avoidance_active"))
    avoidance_phase = str(state.get("avoidance_phase") or ("active" if avoidance_active else ""))
    avoidance_return_phase = avoidance_phase.startswith("return")
    gold_enabled = gold_chase_enabled(args)
    lost_line_active = False
    line_emergency_active = False
    lost_force_active = False
    previous_last_target_x = state.get("last_target_x")
    planner_base_target_x = float(center_x)
    start_target_chain(state, tracking)
    state["latest_avoid_target_x"] = None
    state["latest_avoid_assist_target_x"] = None
    state["latest_avoid_gain"] = None

    if tracking.get("has_valid_path"):
        command_mode = 1
        raw_target_x, base_reason = choose_line_target_x(frame, tracking, args)
        planner_base_target_x = float(raw_target_x)
        update_target_chain(state, raw_x=raw_target_x)
        emergency_target, emergency_reason = line_emergency_target(
            frame,
            tracking,
            raw_target_x,
            args,
        )
        if emergency_target is not None:
            line_emergency_active = True
            target_x = float(emergency_target)
            state["line_target_filtered_x"] = target_x
            state["line_target_good_x"] = target_x
            state["line_bad_frames"] = 0
            state["last_target_x"] = target_x
            base_reason = f"{base_reason} {emergency_reason} direct->{target_x:.0f}"
            update_target_chain(
                state,
                clipped_x=target_x,
                filtered_x=target_x,
                reason=base_reason,
            )
        else:
            target_x, base_reason = smooth_line_target_x(
                raw_target_x,
                frame,
                state,
                args,
                base_reason,
            )
        state["last_valid_line_target_x"] = float(target_x)
        state["lost_line_since_t"] = None
    elif line_lost_force_enabled(args):
        command_mode = 1
        lost_line_active = True
        lost_force_active = True
        now = time.time()
        if state.get("lost_line_since_t") is None:
            state["lost_line_since_t"] = now
        lost_elapsed = max(0.0, now - float(state.get("lost_line_since_t", now)))
        target_x = clamp_target_x(
            frame,
            args,
            getattr(args, "line_lost_force_target_x", LINE_LOST_FORCE_TARGET_X_DEFAULT),
        )
        state["line_target_filtered_x"] = target_x
        state["last_target_x"] = target_x
        lost_note = "lost_force_direct"
        base_reason = f"lost_force->{target_x:.0f} {lost_note} t={lost_elapsed:.1f}s"
        update_target_chain(state, raw_x=0.0, clipped_x=target_x, filtered_x=target_x, reason=base_reason)
    elif avoidance_active:
        command_mode = 1
        direction = state.get("avoidance_direction")
        if avoidance_return_phase and avoidance_return_enabled(args):
            target_x = avoidance_return_target(frame, args, direction)
            base_reason = f"avoid_return dir={direction or 'center'} phase={avoidance_phase}"
        else:
            target_x = avoidance_recovery_target(frame, args, direction)
            base_reason = f"avoid_recovery dir={direction or 'center'} phase={avoidance_phase}"
        state["latest_avoid_target_x"] = float(target_x)
        state["line_target_filtered_x"] = target_x
        update_target_chain(
            state,
            raw_x=target_x,
            clipped_x=target_x,
            filtered_x=target_x,
            reason=base_reason,
        )
        state["lost_line_since_t"] = None
    elif lost_line_recovery_enabled(args):
        command_mode = 1
        lost_line_active = True
        now = time.time()
        if state.get("lost_line_since_t") is None:
            state["lost_line_since_t"] = now
        lost_elapsed = max(0.0, now - float(state.get("lost_line_since_t", now)))
        target_x = lost_line_recovery_target(frame, state, args)
        suppress_lost_comp = (
            board_ocr_path_assist_enabled(args)
            and board_ocr_path_active(state)
            and int(
                getattr(
                    args,
                    "board_ocr_suppress_lost_comp",
                    BOARD_OCR_SUPPRESS_LOST_COMP_DEFAULT,
                )
            )
            == 1
        )
        force_center_seconds = max(
            0.0,
            float(
                getattr(
                    args,
                    "lost_line_recovery_force_center_seconds",
                    LOST_LINE_RECOVERY_FORCE_CENTER_SECONDS_DEFAULT,
                )
            ),
        )
        if force_center_seconds > 0.0 and lost_elapsed >= force_center_seconds:
            target_x = float(center_x)
            lost_comp = 0.0
            lost_ramp = 1.0
            lost_note = f"lost_force_center after={force_center_seconds:.2f}s"
        elif suppress_lost_comp:
            lost_comp = 0.0
            lost_ramp = 0.0
            lost_note = "lost_comp=ocr_hold"
        else:
            target_x, lost_comp, lost_ramp = apply_lost_line_recovery_compensation(
                target_x,
                frame,
                args,
                lost_elapsed,
            )
            lost_note = f"lost_comp={lost_comp:+.0f} ramp={lost_ramp:.2f}"
        base_reason = f"lost_recovery->{target_x:.0f} {lost_note} t={lost_elapsed:.1f}s"
        state["line_target_filtered_x"] = target_x
        update_target_chain(
            state,
            raw_x=0.0,
            clipped_x=target_x,
            filtered_x=target_x,
            reason=base_reason,
        )
    else:
        command_mode = 0
        target_x = float(center_x)
        base_reason = "center_fallback"
        state["line_target_filtered_x"] = target_x
        state["lost_line_since_t"] = None
        update_target_chain(
            state,
            raw_x=target_x,
            clipped_x=target_x,
            filtered_x=target_x,
            reason=base_reason,
        )
    if not tracking.get("has_valid_path"):
        planner_base_target_x = float(state.get("last_valid_line_target_x", center_x))
    state["lost_line_active"] = lost_line_active
    state["priority_line_target_x"] = float(target_x)
    state["line_target_x"] = target_x
    lattice_plan = None
    lattice_active = False
    lattice_stop_active = False
    if lattice_planner_enabled(args):
        planner = state.get("reference_line_frenet_lattice_planner")
        if planner is None:
            planner = ReferenceLineFrenetLatticePlanner()
            state["reference_line_frenet_lattice_planner"] = planner
        planner_hz = max(0.0, float(getattr(args, "planner_hz_limit", 40.0)))
        planner_now = time.time()
        priority_probe = evaluate_lattice_obstacle_priority(
            detections,
            frame,
            args,
            detection_stale,
        )
        state["_lattice_priority_probe"] = priority_probe
        cached_plan = state.get("_lattice_last_plan")
        last_plan_t = float(state.get("_lattice_last_update_t", 0.0) or 0.0)
        min_interval = 0.0 if planner_hz <= 0.0 else 1.0 / planner_hz
        force_priority_update = bool(priority_probe.get("priority_trigger", False))
        if (
            cached_plan is not None
            and planner_now - last_plan_t < min_interval
            and not force_priority_update
        ):
            lattice_plan = dict(cached_plan)
            lattice_plan["rate_limited"] = True
            priority_latched = bool(
                getattr(planner, "obstacle_priority_latched", False)
            )
            priority_debug = (
                getattr(planner, "obstacle_priority_info", priority_probe)
                if priority_latched
                else priority_probe
            )
            lattice_plan.update(dict(priority_debug))
            lattice_plan["priority_trigger"] = bool(
                priority_probe.get("priority_trigger", False)
            )
            lattice_plan["priority_latched"] = priority_latched
        else:
            lattice_plan = planner.update(
                frame=frame,
                tracking=tracking,
                detections=detections,
                detection_stale=detection_stale,
                base_line_target_x=float(planner_base_target_x),
                args=args,
                state=state,
            )
            lattice_plan["rate_limited"] = False
            state["_lattice_last_update_t"] = planner_now
            state["_lattice_last_plan"] = dict(lattice_plan)
        args.latest_lattice_plan = lattice_plan
        if lattice_plan.get("stop") and int(getattr(args, "lattice_stop_enabled", 1)) == 1:
            lattice_stop_active = True
            command_mode = 1
            data1 = int(getattr(args, "lattice_stop_command", 700))
            state["last_sent_target_x"] = data1
            state["last_target_x"] = float(data1)
            state["line_target_x"] = float(data1)
            update_target_chain(
                state,
                final_target_x=float(data1),
                sent_target_x=data1,
                tc264_send_value=data1,
                reason=(
                    f"{base_reason} lattice_stop mode={lattice_plan.get('mode')} "
                    f"d={float(lattice_plan.get('best_d_end', 0.0)):.0f} "
                    f"cost={float(lattice_plan.get('best_cost', 0.0)):.1f}"
                ),
            )
            status = (
                f"{base_reason} lattice_stop mode={lattice_plan.get('mode')} "
                f"target={data1} obs={float(lattice_plan.get('obs_cost', 0.0)):.1f}"
            )
            return command_mode, data1, status
        if lattice_plan.get("active"):
            lattice_active = True
            command_mode = 1
            if int(getattr(args, "lattice_control_priority", 1)) == 1:
                if line_emergency_active or lost_force_active:
                    base_reason += " lattice_suppress_line_direct"
                line_emergency_active = False
                lost_force_active = False
                lost_line_active = False
                state["lost_line_active"] = False
                if previous_last_target_x is not None:
                    state["last_target_x"] = float(previous_last_target_x)
                elif state.get("last_sent_target_x") is not None:
                    state["last_target_x"] = float(state.get("last_sent_target_x"))
            target_x = float(lattice_plan.get("target_x", target_x))
            state["line_target_filtered_x"] = target_x
            state["line_target_x"] = target_x
            base_reason += (
                f" lattice_{lattice_plan.get('mode')} "
                f"d={float(lattice_plan.get('best_d_end', 0.0)):.0f} "
                f"fx={float(lattice_plan.get('best_follow_x', target_x)):.0f} "
                f"safe={int(bool(lattice_plan.get('has_safe_path', False)))} "
                f"tier={str(lattice_plan.get('selection_tier', '-'))} "
                f"cost={float(lattice_plan.get('best_cost', 0.0)):.1f}"
            )
            update_target_chain(state, filtered_x=target_x, reason=base_reason)
    else:
        args.latest_lattice_plan = {}

    if (
        avoidance_active
        and avoidance_target_assist_enabled(args)
        and str(getattr(args, "avoidance_planner", "legacy")) == "legacy"
        and not line_emergency_active
        and not lost_force_active
    ):
        direction = state.get("avoidance_direction")
        if avoidance_return_phase and avoidance_return_enabled(args):
            assist_target = avoidance_return_target(frame, args, direction)
            gain = max(
                0.0,
                min(
                    1.0,
                    float(
                        getattr(
                            args,
                            "avoidance_return_gain",
                            AVOIDANCE_RETURN_GAIN_DEFAULT,
                        )
                    ),
                ),
            )
            assist_name = "return_target"
        else:
            assist_target = avoidance_recovery_target(frame, args, direction)
            gain = max(
                0.0,
                min(
                    1.0,
                    float(
                        getattr(
                            args,
                            "avoidance_target_assist_gain",
                            AVOIDANCE_TARGET_ASSIST_GAIN_DEFAULT,
                        )
                    ),
                ),
            )
            assist_name = "avoid_target"
        state["latest_avoid_assist_target_x"] = float(assist_target)
        state["latest_avoid_gain"] = float(gain)
        target_x = float(target_x) * (1.0 - gain) + float(assist_target) * gain
        state["line_target_filtered_x"] = target_x
        update_target_chain(state, filtered_x=target_x)
        base_reason += (
            f" {assist_name}={assist_target:.0f} "
            f"avoid_gain={gain:.2f} dir={direction or 'center'}"
        )

    gold_reason = "none" if gold_enabled else "gold_off"
    candidate = None
    if not gold_enabled:
        gold_reachability = []
        update_gold_stability(None, state, args)
    elif avoidance_active or lattice_active:
        gold_reachability = []
        update_gold_stability(None, state, args)
        gold_reason = "gold_skip_lattice" if lattice_active else "gold_skip_avoid"
    elif line_emergency_active or lost_force_active:
        gold_reachability = []
        update_gold_stability(None, state, args)
        gold_reason = "gold_skip_emergency"
    elif not tracking.get("has_valid_path"):
        gold_reachability = []
        update_gold_stability(None, state, args)
        gold_reason = "gold_skip_no_line"
    elif args.gold_strategy == "direct":
        for gold in gold_reachability or []:
            if gold.get("reachable") and safe_int_point(gold.get("end")) is not None:
                candidate = gold
                break
        if candidate is not None:
            end = safe_int_point(candidate.get("end"))
            command_mode = 2
            target_x, pull = apply_gold_pull_target(target_x, end, args)
            gold_reason = f"direct_pull {pull:+.0f}"
    else:
        candidate = best_reachable_gold(gold_reachability, target_x, args)
        seen_frames = update_gold_stability(candidate, state, args)
        required_frames = max(1, int(args.gold_stable_frames))
        if candidate is not None:
            end = safe_int_point(candidate.get("end"))
            if seen_frames >= required_frames:
                command_mode = 2
                target_x, pull = apply_gold_pull_target(target_x, end, args)
                gold_reason = (
                    f"gold_stable {seen_frames}/{required_frames} pull={pull:+.0f}"
                )
            else:
                gold_reason = f"gold_wait {seen_frames}/{required_frames}"
        elif gold_reachability:
            gold_reason = "gold_filtered"
    if args.gold_strategy == "direct" and candidate is None:
        update_gold_stability(None, state, args)

    suppress_ocr_bias = (
        (lost_line_active and lost_line_recovery_suppress_ocr_bias_enabled(args))
        or line_emergency_active
        or lost_force_active
        or lattice_active
    )
    if board_ocr_path_assist_enabled(args) and board_ocr_right_active(state) and not suppress_ocr_bias:
        right_bias = float(
            getattr(args, "board_ocr_right_target_bias", BOARD_OCR_RIGHT_TARGET_BIAS_DEFAULT)
        )
        if abs(right_bias) >= 0.5:
            target_x += right_bias
            gold_reason += f" ocr_right_bias={right_bias:+.0f}"
    elif suppress_ocr_bias and board_ocr_right_active(state):
        gold_reason += " ocr_bias_suppressed"

    suppress_quadratic = (
        (lost_line_active and lost_line_recovery_suppress_quadratic_enabled(args))
        or line_emergency_active
        or lost_force_active
        or lattice_active
    )
    if suppress_quadratic:
        quadratic_error = float(state.get("last_sent_target_x", target_x)) - float(center_x)
        quadratic_offset = 0.0
        gold_reason += " quad_suppressed"
    else:
        quadratic_source_x = float(state.get("last_sent_target_x", target_x))
        quadratic_error = quadratic_source_x - float(center_x)
        quadratic_offset = (
            float(getattr(args, "target_x_quadratic_offset_a", 0.5))
            * quadratic_error
            * quadratic_error
            + float(getattr(args, "target_x_quadratic_offset_bias", 10.0))
        )
        quadratic_limit = int(getattr(args, "target_x_quadratic_offset_limit", 0))
        if quadratic_limit > 0:
            quadratic_offset = max(
                -float(quadratic_limit),
                min(float(quadratic_limit), quadratic_offset),
            )
        target_x += quadratic_offset
    gold_reason += (
        f" quad_err={quadratic_error:+.0f} quad_off={quadratic_offset:+.0f}"
    )
    update_target_chain(state, final_target_x=target_x, reason=f"{base_reason} {gold_reason}")

    limited_target_x = slew_limited_target(
        target_x,
        state,
        args,
        steering_min,
        steering_max,
        avoidance_active=avoidance_active or lattice_active,
        lost_line_active=lost_line_active,
        direct_target_active=line_emergency_active or lost_force_active,
    )
    if abs(limited_target_x - target_x) >= 0.5:
        gold_reason += f" slew->{limited_target_x:.0f}"

    data1 = int(round(limited_target_x))
    state["last_sent_target_x"] = data1
    update_target_chain(state, sent_target_x=data1, tc264_send_value=data1)
    status = f"{base_reason} mode={command_mode} target={data1} {gold_reason}"
    return command_mode, data1, status


def draw_gold_reachability(image, reachability):
    for item in reachability or []:
        start = safe_int_point(item.get("start"))
        end = safe_int_point(item.get("end"))
        if start is None or end is None:
            continue

        reachable = bool(item.get("reachable"))
        reason = str(item.get("reason") or "")
        color = (0, 215, 255) if reachable else (0, 165, 255)

        if reachable:
            cv2.line(image, start, end, color, 3, cv2.LINE_AA)
        else:
            draw_dashed_line(image, start, end, color, thickness=2)

        cv2.circle(image, start, 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(image, end, 10, color, 2, cv2.LINE_AA)
        mid = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
        label = "gold:go" if reachable else f"gold:no {reason}"
        put_text(image, label, (mid[0] + 6, mid[1] - 6), color=color, scale=0.45)


def draw_tc264_send_panel(image, args):
    height, width = image.shape[:2]
    panel_w = min(300, max(230, width // 3))
    panel_h = 174
    x0 = 8
    y0 = min(max(58, height // 5), max(8, height - panel_h - 8))
    x1 = min(width - 8, x0 + panel_w)
    y1 = min(height - 8, y0 + panel_h)

    overlay = image.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (8, 12, 18), -1, cv2.LINE_AA)
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 210, 255), 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.68, image, 0.32, 0, image)

    tx_target = getattr(args, "latest_tc264_tx_target", None)
    if getattr(args, "tc264_rx_only", False):
        tx_text = "rx_only" if tx_target is None else f"{int(tx_target)} (rx_only)"
    elif tx_target is None:
        tx_text = "None"
    else:
        tx_text = str(int(tx_target))

    line_target = getattr(args, "latest_line_target_x", None)
    line_text = "None" if line_target is None else str(int(round(float(line_target))))
    uart_text = "rx_only" if getattr(args, "tc264_rx_only", False) else (
        "ON" if getattr(args, "latest_tc264_uart_connected", False) else "OFF"
    )
    rx_text = str(getattr(args, "latest_tc264_feedback", "") or "None")
    strategy = str(getattr(args, "latest_strategy_status", "") or "None")
    stop_info = getattr(args, "latest_traffic_stop_info", {}) or {}
    stop_state = str(stop_info.get("state", "OFF"))
    stop_label = str(stop_info.get("label", "") or "None")
    stop_score = stop_info.get("score", None)
    stop_score_text = "None" if stop_score is None else f"{float(stop_score):.2f}"
    tx_before = stop_info.get("tx_before", None)
    tx_after = stop_info.get("tx_after", tx_target)
    tx_before_text = "None" if tx_before is None else str(int(tx_before))
    tx_after_text = "None" if tx_after is None else str(int(tx_after))

    put_unicode_text(image, "下位机发送", (x0 + 10, y0 + 8), color=(0, 255, 255), size=17)
    put_text(image, f"TX target_x={tx_text}", (x0 + 10, y0 + 44), color=(255, 255, 255), scale=0.48)
    put_text(image, f"line_target_x={line_text}", (x0 + 10, y0 + 64), color=(180, 230, 255), scale=0.43)
    put_text(image, f"UART={uart_text}  RX={rx_text[:26]}", (x0 + 10, y0 + 84), color=(255, 210, 120), scale=0.43)
    put_text(image, f"traffic_stop={stop_state}", (x0 + 10, y0 + 104), color=(80, 255, 255), scale=0.42)
    put_text(image, f"light={stop_label[:16]} score={stop_score_text}", (x0 + 10, y0 + 124), color=(150, 220, 255), scale=0.40)
    put_text(image, f"tx_before={tx_before_text} tx_after={tx_after_text}", (x0 + 10, y0 + 144), color=(255, 190, 120), scale=0.40)
    put_text(image, f"strategy={strategy[:34]}", (x0 + 10, y0 + 164), color=(120, 255, 180), scale=0.40)


def draw_obstacle_priority_panel(image, args):
    info = getattr(args, "latest_obstacle_priority_debug", None) or {}
    height, width = image.shape[:2]
    panel_w = min(318, max(250, width // 2 - 12))
    panel_h = 190
    x0 = max(8, width - panel_w - 8)
    y0 = min(max(58, height // 5), max(8, height - panel_h - 8))
    x1 = min(width - 8, x0 + panel_w)
    y1 = min(height - 8, y0 + panel_h)

    overlay = image.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (8, 12, 18), -1, cv2.LINE_AA)
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (80, 220, 120), 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.68, image, 0.32, 0, image)

    trigger = int(bool(info.get("priority_trigger", False)))
    latched = int(bool(info.get("priority_latched", False)))
    label = str(info.get("priority_label", "") or "None")
    y2_ratio = float(info.get("y2_ratio", 0.0) or 0.0)
    threshold = float(info.get("threshold", 0.0) or 0.0)
    mode = str(info.get("lattice_mode", "NORMAL") or "NORMAL")
    lattice_x = format_target_chain_value(info.get("lattice_target_x"))
    line_x = format_target_chain_value(info.get("line_target_x"))
    final_x = format_target_chain_value(info.get("final_target_x"))
    source = str(info.get("override_source", "line") or "line")

    put_text(image, "Obstacle priority", (x0 + 10, y0 + 22), color=(120, 255, 180), scale=0.48)
    put_text(image, f"priority_trigger={trigger} priority_latched={latched}", (x0 + 10, y0 + 46), color=(255, 255, 255), scale=0.38)
    put_text(image, f"priority_label={label[:18]}", (x0 + 10, y0 + 66), color=(180, 230, 255), scale=0.40)
    put_text(image, f"y2_ratio={y2_ratio:.3f} threshold={threshold:.3f}", (x0 + 10, y0 + 86), color=(255, 210, 120), scale=0.38)
    put_text(image, f"lattice_mode={mode}", (x0 + 10, y0 + 106), color=(120, 255, 180), scale=0.40)
    put_text(image, f"lattice_target_x={lattice_x}", (x0 + 10, y0 + 126), color=(120, 255, 180), scale=0.40)
    put_text(image, f"line_target_x={line_x}", (x0 + 10, y0 + 146), color=(180, 230, 255), scale=0.40)
    put_text(image, f"final_target_x={final_x}", (x0 + 10, y0 + 166), color=(255, 255, 255), scale=0.40)
    put_text(image, f"override_source={source}", (x0 + 10, y0 + 186), color=(80, 255, 255), scale=0.40)


def build_display_frame(frame, binary_result, topology, tracking, detections, args, fps):
    if args.display_mode == "binary":
        mask = binary_result.get("mask")
        if mask is None:
            display = frame.copy()
        else:
            display = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    elif args.display_mode == "original":
        display = frame.copy()
    else:
        display = frame.copy()

    if args.display_mode == "overlay" and not args.hide_path:
        # Reuse project drawing first so MST/centerline match the main program.
        draw_centerline_overlay = args.modules["draw_centerline_overlay"]
        display = draw_centerline_overlay(
            display,
            binary_result,
            topology,
            tracking,
            show_centers=True,
            show_mst=True,
            show_centerline=True,
            show_text=True,
        )

    if args.display_mode != "binary":
        draw_recognition_roi(display, binary_result.get("recognition_roi_polygon", []))
        draw_ignore_polygons(display, binary_result.get("ignore_polygons", []))
        draw_forbidden_polygons(display, binary_result.get("forbidden_polygons", []))
        draw_detections(display, detections)

        # Draw injected strategy points more loudly than ordinary centers.
        for point in binary_result.get("extra_centers", []):
            point_xy = safe_int_point(point)
            if point_xy is not None:
                cv2.circle(display, point_xy, 7, (0, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(display, point_xy, 10, (0, 0, 0), 1, cv2.LINE_AA)

        draw_gold_reachability(display, binary_result.get("gold_reachability", []))
        draw_lattice_debug(display, args)

    height, width = display.shape[:2]
    center_x = width // 2
    cv2.line(display, (center_x, 0), (center_x, height - 1), (220, 220, 220), 1, cv2.LINE_AA)

    if tracking.get("has_valid_path"):
        prospect_x = int(round(float(tracking.get("prospect_x", center_x))))
        cv2.line(display, (prospect_x, 0), (prospect_x, height - 1), (0, 255, 0), 2, cv2.LINE_AA)
    line_target_x = getattr(args, "latest_line_target_x", None)
    if line_target_x is not None:
        line_target_x = int(round(float(line_target_x)))
        cv2.line(display, (line_target_x, 0), (line_target_x, height - 1), (255, 180, 40), 2, cv2.LINE_AA)

    draw_tc264_send_panel(display, args)
    draw_obstacle_priority_panel(display, args)

    line_output_fps = float(
        getattr(args, "latest_line_output_fps", 0.0) or 0.0
    )
    input_fps = float(getattr(args, "latest_input_fps", 0.0) or 0.0)
    ppyoloe_fps = float(getattr(args, "latest_ppyoloe_fps", 0.0) or 0.0)
    fps_status = (
        f"FPS line_tx={line_output_fps:.1f} | input={input_fps:.1f} | "
        f"ppyoloe={ppyoloe_fps:.1f}"
    )
    status = (
        f"mode={args.display_mode} "
        f"model={'ON' if args.model_enabled else 'OFF'} "
        f"gold_chase={'ON' if gold_chase_enabled(args) else 'OFF'} "
        f"avoid={'ON' if avoidance_enabled(args) else 'OFF'} "
        f"roi={'ON' if recognition_roi_enabled(args) else 'OFF'} "
        f"dets={len(detections)} centers={len(binary_result.get('centers', []))} "
        f"path={topology.get('selected_path_role', 'normal')} "
        f"err={float(tracking.get('center_error', 0.0)):+.1f} "
        f"px={float(tracking.get('prospect_x', 0.0)):.1f}"
    )
    detector_status = str(getattr(args, "latest_detector_status", ""))
    put_text(display, fps_status, (10, height - 18), color=(255, 255, 255), scale=0.52)
    put_text(display, status[:150], (10, height - 42), color=(255, 255, 255), scale=0.43)
    if detector_status:
        put_text(display, detector_status[:150], (10, height - 66), color=(120, 255, 180), scale=0.43)
    put_text(display, "keys: q/ESC quit | m async/sync | p pause | s save | 1/2/3 view", (10, height - 90), color=(0, 255, 255), scale=0.45)
    strategy_status = getattr(args, "latest_strategy_status", "")
    if strategy_status:
        put_text(display, f"strategy: {strategy_status[:110]}", (10, height - 114), color=(80, 220, 255), scale=0.43)
    obstacle_status = getattr(args, "latest_obstacle_debug_status", "")
    if obstacle_status:
        put_text(display, f"obstacles: {obstacle_status[:135]}", (10, height - 138), color=(255, 220, 120), scale=0.43)
    return display


def tracking_band_y(previous_tracking, frame_height):
    if previous_tracking and previous_tracking.get("has_valid_path"):
        startline_point = previous_tracking.get("startline_point")
        endline_point = previous_tracking.get("endline_point")
        if startline_point is not None and endline_point is not None:
            return int(startline_point[1]), int(endline_point[1])
    return int(frame_height) - 1, 0


def create_recognizer(args, core_id=None, tpes=None):
    recognizer_cls = args.modules["ObstacleRecognizer"]
    selected_core = args.model_core if core_id is None else int(core_id)
    selected_tpes = args.model_tpes if tpes is None else max(1, int(tpes))
    log_verbose(
        args,
        f"[INFO] Loading RKNN obstacle model threshold={args.model_threshold} "
        f"core={selected_core} tpes={selected_tpes}",
    )
    return recognizer_cls(
        threshold=args.model_threshold,
        core_id=selected_core,
        tpes=selected_tpes,
    )


def release_recognizer(recognizer):
    if recognizer is not None and hasattr(recognizer, "release"):
        recognizer.release()


def print_debug_line(
    fid,
    fps,
    binary_result,
    topology,
    tracking,
    detections,
    sent_target_x=None,
    line_target_x=None,
    strategy_status="",
    obstacle_status="",
):
    labels = [det.get("label", "?") for det in detections]
    sent_text = "None" if sent_target_x is None else str(int(sent_target_x))
    line_target_text = "None" if line_target_x is None else "{:.2f}".format(float(line_target_x))
    print(
        "fid={} fps={:.1f} labels={} centers={} extra={} removed={} "
        "roi_removed={} forbidden={} path_role={} selected_path={} prospect_x={:.2f} center_error={:.2f} "
        "line_target_x={} sent_target_x={} strategy={} obstacles={}".format(
            fid,
            fps,
            labels,
            binary_result.get("centers", []),
            binary_result.get("extra_centers", []),
            binary_result.get("removed_centers", []),
            binary_result.get("roi_removed_centers", []),
            binary_result.get("forbidden_polygons", []),
            topology.get("selected_path_role", "normal"),
            topology.get("selected_path", []),
            float(tracking.get("prospect_x", 0.0)),
            float(tracking.get("center_error", 0.0)),
            line_target_text,
            sent_text,
            strategy_status,
            obstacle_status,
        ),
        flush=True,
    )


def ocr_selected_main_path(args, board_ocr):
    if board_ocr is None:
        return args.main_path, "off"

    curve_hold_enabled = int(
        getattr(args, "board_ocr_curve_hold_enabled", BOARD_OCR_CURVE_HOLD_ENABLED_DEFAULT)
    ) == 1
    board_active = board_ocr.is_board_active()
    live_direction = board_ocr.latest_direction() if board_active else -1
    direction = live_direction
    now = time.time()
    trust_seconds = max(
        0.0,
        float(
            getattr(
                args,
                "board_ocr_direction_trust_seconds",
                BOARD_OCR_DIRECTION_TRUST_SECONDS_DEFAULT,
            )
        ),
    )
    trust_active = False

    if live_direction in (0, 1):
        args._board_ocr_trusted_direction = int(live_direction)
        args._board_ocr_trusted_until_t = now + trust_seconds
    elif trust_seconds > 0.0:
        trusted_until = float(getattr(args, "_board_ocr_trusted_until_t", 0.0))
        trusted_direction = int(getattr(args, "_board_ocr_trusted_direction", -1))
        if trusted_direction in (0, 1) and now <= trusted_until:
            direction = trusted_direction
            trust_active = True

    if curve_hold_enabled and direction in (0, 1):
        if (
            not getattr(args, "_board_ocr_curve_hold_active", False)
            or getattr(args, "_board_ocr_curve_hold_direction", -1) != direction
        ):
            args._board_ocr_curve_exit_since_t = None
        args._board_ocr_curve_hold_active = True
        args._board_ocr_curve_hold_direction = int(direction)

    if direction not in (0, 1) and curve_hold_enabled:
        if getattr(args, "_board_ocr_curve_hold_active", False):
            direction = int(getattr(args, "_board_ocr_curve_hold_direction", -1))

    if direction not in (0, 1):
        return args.main_path, "board_unknown" if board_active else "no_board"

    if board_active and live_direction in (0, 1):
        source = "board_visible"
    elif trust_active:
        source = "trust"
    else:
        source = "curve_hold"
    if direction == 0:
        return str(getattr(args, "board_ocr_right_main_path", "loop")), f"right_{source}"
    return args.main_path, f"left_{source}"


def update_ocr_curve_hold_exit(args, board_ocr, tracking, line_target_x, frame_width):
    if int(getattr(args, "board_ocr_curve_hold_enabled", BOARD_OCR_CURVE_HOLD_ENABLED_DEFAULT)) != 1:
        args._board_ocr_curve_hold_active = False
        args._board_ocr_curve_exit_since_t = None
        return ""
    if not getattr(args, "_board_ocr_curve_hold_active", False):
        return ""
    if board_ocr is not None and board_ocr.is_board_active():
        args._board_ocr_curve_exit_since_t = None
        return "curve_hold=board"
    trusted_until = float(getattr(args, "_board_ocr_trusted_until_t", 0.0))
    trusted_direction = int(getattr(args, "_board_ocr_trusted_direction", -1))
    if trusted_direction in (0, 1) and time.time() <= trusted_until:
        args._board_ocr_curve_exit_since_t = None
        return "curve_hold=trust"
    if line_target_x is None:
        args._board_ocr_curve_exit_since_t = None
        return "curve_hold=no_target"

    center_error = abs(float((tracking or {}).get("center_error", 9999.0)))
    image_center_x = float(frame_width) * 0.5
    target_error = abs(float(line_target_x) - image_center_x)
    center_limit = float(
        getattr(
            args,
            "board_ocr_curve_exit_center_error",
            BOARD_OCR_CURVE_EXIT_CENTER_ERROR_DEFAULT,
        )
    )
    target_limit = float(
        getattr(
            args,
            "board_ocr_curve_exit_target_error",
            BOARD_OCR_CURVE_EXIT_TARGET_ERROR_DEFAULT,
        )
    )
    stable_seconds = max(
        0.0,
        float(
            getattr(
                args,
                "board_ocr_curve_exit_stable_seconds",
                BOARD_OCR_CURVE_EXIT_STABLE_SECONDS_DEFAULT,
            )
        ),
    )

    now = time.time()
    out_of_curve = center_error <= center_limit and target_error <= target_limit
    if out_of_curve:
        if getattr(args, "_board_ocr_curve_exit_since_t", None) is None:
            args._board_ocr_curve_exit_since_t = now
        elapsed = max(0.0, now - float(args._board_ocr_curve_exit_since_t))
        if elapsed >= stable_seconds:
            args._board_ocr_curve_hold_active = False
            args._board_ocr_curve_hold_direction = -1
            args._board_ocr_curve_exit_since_t = None
            return f"curve_release ce={center_error:.1f} te={target_error:.1f}"
        return f"curve_exit_wait {elapsed:.1f}/{stable_seconds:.1f} ce={center_error:.1f} te={target_error:.1f}"

    args._board_ocr_curve_exit_since_t = None
    return f"curve_hold ce={center_error:.1f}/{center_limit:.1f} te={target_error:.1f}/{target_limit:.1f}"


def main():
    args = parse_args()
    def print(*items, **kwargs):
        if verbose_enabled(args):
            builtins.print(*items, **kwargs)

    apply_gold_conservative_level(args)
    apply_async_core_settings(args)
    project_dir = ensure_project_path(args.project_dir)
    args.modules = import_pipeline(project_dir)

    if args.shm_name is None:
        args.shm_name = args.modules["SHM_NAME"]

    source_cls = args.modules["SharedMemoryFrameSource"]
    extract_binary_centers = args.modules["extract_binary_centers"]
    build_mst_topology = args.modules["build_mst_topology"]
    centerline_tracker_cls = args.modules["CenterlineTracker"]
    process_avoidance_detections = args.modules["process_avoidance_detections"]

    tracker = centerline_tracker_cls(startline=args.startline, endline=args.endline)
    recognizer = None
    detector_controller = None
    planner_needs_model = (
        gold_chase_enabled(args)
        or board_ocr_enabled(args)
        or avoidance_enabled(args)
        or traffic_stop_enabled(args)
    )
    args.model_enabled = (not args.no_model) and planner_needs_model
    if not planner_needs_model and not args.no_model:
        print(
            "[INFO] RKNN model skipped because gold chase, board OCR, avoidance, and traffic stop are OFF",
            flush=True,
        )
    if board_ocr_enabled(args) and args.no_model:
        print("[WARN] Board OCR needs RKNN board detection, but --no-model is set", flush=True)
    if avoidance_enabled(args) and args.no_model:
        print("[WARN] Avoidance needs RKNN car/human detection, but --no-model is set", flush=True)
    if traffic_stop_enabled(args) and args.no_model:
        print("[WARN] Traffic stop needs RKNN light detection, but --no-model is set", flush=True)
    if args.model_enabled and not detector_worker_active(args):
        try:
            with quiet_process_output(args):
                recognizer = create_recognizer(args, tpes=1)
        except Exception as exc:
            print(f"[WARN] Model disabled because initialization failed: {exc}", flush=True)
            recognizer = None
            args.model_enabled = False

    previous_tracking = None
    paused = False
    last_display = None
    last_frame = None
    last_fid = 0
    fps_t = time.time()
    fps_n = 0
    cur_fps = 0.0
    processed_frames = 0
    line_output_rate = EventRateMeter(window_seconds=1.0, stale_seconds=1.5)
    sync_ppyoloe_rate = EventRateMeter(window_seconds=1.0, stale_seconds=1.5)
    args.latest_line_output_fps = 0.0
    args.latest_input_fps = 0.0
    args.latest_feed_fps = 0.0
    args.latest_ppyoloe_fps = 0.0
    command_state = {}
    last_no_frame_warning_t = 0.0

    print(f"[INFO] Project: {project_dir}", flush=True)
    print(f"[INFO] Waiting for shared memory: {args.shm_name}", flush=True)
    print(
        f"[INFO] Gold chase: {'ON' if gold_chase_enabled(args) else 'OFF'} "
        f"(gold_enabled={int(args.gold_enabled)})",
        flush=True,
    )
    print(
        f"[INFO] Board OCR: {'ON' if board_ocr_enabled(args) else 'OFF'} "
        f"(board_ocr_enabled={int(args.board_ocr_enabled)})",
        flush=True,
    )
    print(
        f"[INFO] Obstacle avoidance: {'ON' if avoidance_enabled(args) else 'OFF'} "
        f"(safe_x={int(args.avoidance_safe_min_x)}..{int(args.avoidance_safe_max_x)})",
        flush=True,
    )
    print(
        "[INFO] Traffic stop: "
        f"{'ON' if traffic_stop_enabled(args) else 'OFF'} "
        f"score>={float(args.traffic_stop_min_score):.2f} "
        f"hold={float(args.traffic_stop_hold_seconds):.2f}s "
        f"green_release={int(args.traffic_stop_release_on_green)} "
        f"command={int(args.traffic_stop_command)}",
        flush=True,
    )
    print(
        "[INFO] Obstacle detection range: "
        f"car_distance={int(args.car_distance)} "
        f"human_distance={int(args.human_distance)} "
        f"band_margin={int(args.obstacle_band_margin)} "
        f"car_margin=({int(args.car_collision_margin_x)},{int(args.car_collision_margin_y)})",
        flush=True,
    )
    print(
        "[INFO] Obstacle avoidance assist: "
        f"{'ON' if avoidance_target_assist_enabled(args) else 'OFF'} "
        f"gain={float(args.avoidance_target_assist_gain):.2f} "
        f"margin={float(args.avoidance_escape_margin):.0f}px "
        f"slew={int(args.avoidance_target_slew_px)}px/frame",
        flush=True,
    )
    print(
        "[INFO] Obstacle avoidance return: "
        f"{'ON' if avoidance_return_enabled(args) else 'OFF'} "
        f"gain={float(args.avoidance_return_gain):.2f} "
        f"margin={float(args.avoidance_return_margin):.0f}px",
        flush=True,
    )
    print(
        f"[INFO] Lost-line recovery: {'ON' if lost_line_recovery_enabled(args) else 'OFF'}",
        flush=True,
    )
    print(
        "[INFO] Lost-line recovery compensation: "
        f"{'ON' if lost_line_recovery_compensation_enabled(args) else 'OFF'} "
        f"gain={float(args.lost_line_recovery_comp_gain):.2f} "
        f"max={float(args.lost_line_recovery_comp_max):.0f}px "
        f"ramp={float(args.lost_line_recovery_comp_ramp_seconds):.2f}s",
        flush=True,
    )
    print(
        "[INFO] Lost-line hard recovery: "
        f"force_center={float(args.lost_line_recovery_force_center_seconds):.2f}s "
        f"slew={int(args.lost_line_recovery_target_slew_px)}px/frame "
        f"suppress_quad={int(args.lost_line_recovery_suppress_quadratic)} "
        f"suppress_ocr_bias={int(args.lost_line_recovery_suppress_ocr_bias)}",
        flush=True,
    )
    print(
        f"[INFO] Gold pull: gain={float(args.gold_pull_gain):.2f} "
        f"max={int(args.gold_pull_max)} level={int(args.gold_conservative_level)}",
        flush=True,
    )
    print(
        "[INFO] Gold track support: "
        f"{'ON' if gold_require_track_support(args) else 'OFF'} "
        f"max_dist={float(args.gold_track_support_max_distance):.0f}px "
        f"mst_injection={int(args.gold_mst_injection_enabled)}",
        flush=True,
    )
    print(
        f"[INFO] TC264 target limit: {int(args.target_x_min)}..{int(args.target_x_max)}; "
        f"line pre-clamp offset={int(args.line_target_max_offset)}",
        flush=True,
    )
    print(
        "[INFO] Line emergency: "
        f"{'ON' if line_emergency_enabled(args) else 'OFF'} "
        f"right_warn>{float(args.line_warning_right_prospect_x):.0f}->"
        f"{float(args.line_warning_right_target_x):.0f} "
        f"right_emg>{float(args.line_emergency_right_prospect_x):.0f}->"
        f"{float(args.line_emergency_right_target_x):.0f} "
        f"lost_force={'ON' if line_lost_force_enabled(args) else 'OFF'}->"
        f"{float(args.line_lost_force_target_x):.0f}",
        flush=True,
    )
    print(
        f"[INFO] Board OCR continuous RKNN: score>={float(args.board_ocr_min_score):.2f} "
        f"stride={int(args.board_ocr_stride)} "
        f"core={int(args.board_ocr_rknn_core)} "
        f"worker={'ON' if ocr_worker_enabled(args) else 'OFF'}",
        flush=True,
    )
    if getattr(args, "_detector_core_mask_notice", ""):
        builtins.print(f"[INFO] {args._detector_core_mask_notice}", flush=True)
    print(
        "[INFO] Board OCR path assist: "
        f"{'ON' if board_ocr_path_assist_enabled(args) else 'OFF'} "
        f"trust={float(args.board_ocr_direction_trust_seconds):.2f}s "
        f"right_bias={float(args.board_ocr_right_target_bias):+.0f}px "
        f"reset_filter={int(args.board_ocr_reset_filter_on_path_change)} "
        f"suppress_lost_comp={int(args.board_ocr_suppress_lost_comp)}",
        flush=True,
    )
    print(
        "[INFO] Board OCR path rule: board visible + OCR right -> alternate path; "
        "board gone/left/unknown -> normal path",
        flush=True,
    )
    web_preview = None
    if args.web_preview:
        web_preview = MjpegPreviewServer(
            host=args.web_host,
            port=args.web_port,
            path=args.web_path,
            quality=args.web_quality,
            runtime_args=args,
        )
        web_preview.start()
        tuning_url = web_preview.public_url(root=True)
        builtins.print(f"调参网页: {tuning_url}", flush=True)
        try_open_browser(tuning_url, args)

    board_ocr = None
    if board_ocr_enabled(args) and ocr_worker_enabled(args):
        try:
            board_ocr = BoardOcrAutoServer(args)
            board_ocr.start()
            print(f"[INFO] Board OCR web: {board_ocr.public_url()}", flush=True)
            print(f"[INFO] Board OCR RKNN dir: {board_ocr.rknn_dir}", flush=True)
        except Exception as exc:
            print(f"[WARN] Board OCR web disabled: {exc}", flush=True)
            board_ocr = None
    elif board_ocr_enabled(args):
        log_verbose(args, "[INFO] Board OCR detection is ON, but OCR worker/server is disabled")

    tc264 = None
    if not args.no_tc264_uart:
        try:
            tc264_port = resolve_tc264_port(args)
            args.tc264_port = tc264_port
            tc264 = TC264UartBridge(
                port=tc264_port,
                baudrate=args.tc264_baudrate,
            )
            print(f"[INFO] TC264 UART: {tc264.port} @ {args.tc264_baudrate}", flush=True)
        except Exception as exc:
            print(f"[WARN] TC264 UART disabled: {exc}", flush=True)
    args.latest_tc264_feedback = ""
    args.latest_strategy_status = ""
    args.latest_line_target_x = None
    args.latest_tc264_tx_target = None
    args.latest_tc264_uart_connected = tc264 is not None
    args.latest_obstacle_debug_status = "obstacles=None"
    args.latest_traffic_stop_info = {
        "enabled": traffic_stop_enabled(args),
        "active": False,
        "state": "OFF" if not traffic_stop_enabled(args) else "IDLE",
        "label": "",
        "score": None,
        "tx_before": None,
        "tx_after": None,
    }
    args.latest_obstacle_priority_debug = {
        "priority_trigger": False,
        "priority_latched": False,
        "priority_label": "",
        "y2_ratio": 0.0,
        "threshold": 0.0,
        "lattice_mode": "NORMAL",
        "lattice_target_x": None,
        "line_target_x": None,
        "final_target_x": None,
        "override_source": "line",
    }

    try:
        with source_cls(shm_name=args.shm_name) as source:
            detector_controller = DetectionPipelineController(
                source,
                args,
                create_recognizer,
            )
            # The detector consumes shared-memory frames independently. CPU
            # planning/rendering may run more slowly without starving RKNN.
            if args.model_enabled and detector_worker_active(args):
                if not detector_controller.ensure_running():
                    args.model_enabled = False
                    print(
                        f"[WARN] Async detector unavailable: {detector_controller.last_error}",
                        flush=True,
                    )
            if not args.no_window:
                cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)

            while True:
                if not paused:
                    # SharedMemoryFrameSource replaces its latest array instead
                    # of mutating it, so the main loop can safely borrow the
                    # reference and avoid another full-frame copy.
                    ok, fid, frame = source.get_frame(copy_frame=False)
                    if not ok or frame is None or fid == last_fid:
                        now = time.time()
                        if now - last_no_frame_warning_t >= 2.0:
                            print(
                                f"[WARN] waiting for new shared-memory frame; "
                                f"ok={ok} fid={fid} last_fid={last_fid}",
                                flush=True,
                            )
                            last_no_frame_warning_t = now
                        if not args.no_window:
                            key = cv2.waitKey(1) & 0xFF
                            if key in (27, ord("q")):
                                break
                        time.sleep(0.01)
                        continue
                    last_fid = fid
                    last_frame = frame
                elif last_frame is not None:
                    fid = last_fid
                    frame = last_frame.copy()
                else:
                    time.sleep(0.01)
                    continue

                fps_n += 1
                processed_frames += 1
                now = time.time()
                if now - fps_t >= 1.0:
                    cur_fps = fps_n / (now - fps_t)
                    fps_n = 0
                    fps_t = now

                model_required_now = (
                    gold_chase_enabled(args)
                    or board_ocr_enabled(args)
                    or avoidance_enabled(args)
                    or traffic_stop_enabled(args)
                )
                worker_should_run = model_required_now and detector_worker_active(args)
                if worker_should_run:
                    if recognizer is not None:
                        release_recognizer(recognizer)
                        recognizer = None
                    args.model_enabled = bool(detector_controller.ensure_running())
                    if not args.model_enabled and detector_controller.last_error:
                        args.latest_detector_status = (
                            f"det=error {detector_controller.last_error}"
                        )
                elif model_required_now and not args.no_model:
                    detector_controller.stop()
                    if recognizer is None and detector_controller.worker is None:
                        try:
                            with quiet_process_output(args):
                                recognizer = create_recognizer(args, tpes=1)
                            args.model_enabled = True
                        except Exception as exc:
                            log_verbose(args, f"[WARN] Model init failed: {exc}")
                            args.model_enabled = False
                    elif recognizer is not None:
                        args.model_enabled = True
                    else:
                        args.model_enabled = False
                else:
                    args.model_enabled = False
                    detector_controller.stop()

                ocr_server_should_run = board_ocr_enabled(args) and ocr_worker_enabled(args)
                if ocr_server_should_run and board_ocr is None:
                    if recognizer is None and not detector_controller.is_running() and not args.no_model:
                        try:
                            with quiet_process_output(args):
                                recognizer = create_recognizer(args, tpes=1)
                            args.model_enabled = True
                        except Exception as exc:
                            log_verbose(args, f"[WARN] Model init for Board OCR failed: {exc}")
                    elif (recognizer is not None or detector_controller.is_running()) and not args.no_model:
                        args.model_enabled = True
                    try:
                        board_ocr = BoardOcrAutoServer(args)
                        board_ocr.start()
                        log_verbose(args, f"[INFO] Board OCR web: {board_ocr.public_url()}")
                    except Exception as exc:
                        log_verbose(args, f"[WARN] Board OCR web disabled: {exc}")
                        board_ocr = None
                elif not ocr_server_should_run and board_ocr is not None:
                    board_ocr.stop()
                    board_ocr = None

                detections = []
                raw_detections = []
                detection_stale = False
                detection_source_frame = None
                detection_result_fid = 0
                obstacle_summary = {
                    "board_flag": 0,
                    "extra_centers": [],
                    "forbidden_polygons": [],
                }

                # 1) RKNN detection block: board feeds OCR, gold can be reserved,
                # and car/human can create avoidance waypoints. Car/human collision
                # boxes are intentionally not installed as forbidden polygons.
                if detector_controller.is_running() and args.model_enabled:
                    detector_result = detector_controller.get_latest(
                        max_age_ms=float(getattr(args, "detector_max_age_ms", 180.0))
                    )
                    feeder_stats = detector_controller.get_feeder_stats()
                    detections = list(detector_result.get("detections") or [])
                    raw_detections = list(detector_result.get("raw_detections") or detections)
                    detection_stale = bool(detector_result.get("stale", False))
                    detection_source_frame = detector_result.get("source_frame")
                    detection_result_fid = int(detector_result.get("fid", 0) or 0)
                    args.latest_input_fps = float(
                        feeder_stats.get("input_fps", 0.0) or 0.0
                    )
                    args.latest_feed_fps = float(
                        feeder_stats.get("feed_fps", 0.0) or 0.0
                    )
                    args.latest_ppyoloe_fps = float(
                        detector_result.get("detector_fps", 0.0) or 0.0
                    )
                    args.latest_detector_status = (
                        f"det=worker ready={detector_result.get('ready_workers', 0)}/"
                        f"{detector_result.get('worker_count', 0)} "
                        f"core={detector_result.get('core_id', None)} "
                        f"fid={detection_result_fid} "
                        f"age={detector_result.get('age_ms', 0)}ms "
                        f"dt={detector_result.get('elapsed_ms', 0)}ms "
                        f"feed={args.latest_feed_fps:.1f} "
                        f"drop={detector_result.get('dropped_frames', 0)} "
                        f"feed_err={feeder_stats.get('errors', 0)} "
                        f"stale={int(detection_stale)}"
                    )
                elif recognizer is not None and args.model_enabled:
                    detections = recognizer.detect(frame) or []
                    args.latest_ppyoloe_fps = sync_ppyoloe_rate.mark()
                    raw_detections = detections
                    detection_source_frame = frame
                    detection_result_fid = int(fid)
                    args.latest_input_fps = cur_fps
                    args.latest_feed_fps = 0.0
                    args.latest_ppyoloe_fps = sync_ppyoloe_rate.get()
                    args.latest_detector_status = (
                        f"det=sync ppyoloe_fps={args.latest_ppyoloe_fps:.1f}"
                    )
                else:
                    args.latest_input_fps = cur_fps
                    args.latest_feed_fps = 0.0
                    args.latest_ppyoloe_fps = 0.0
                    args.latest_detector_status = "det=off"

                if detections:
                    use_legacy_avoidance = (
                        avoidance_enabled(args)
                        and str(getattr(args, "avoidance_planner", "legacy")) == "legacy"
                    )
                    if use_legacy_avoidance:
                        startline_y, endline_y = tracking_band_y(previous_tracking, frame.shape[0])
                        detections = process_avoidance_detections(
                            detections,
                            frame_width=frame.shape[1],
                            startline_y=startline_y,
                            endline_y=endline_y,
                            car_distance=args.car_distance,
                            human_distance=args.human_distance,
                        )
                        detections = relax_obstacle_band_filter(
                            detections,
                            frame_width=frame.shape[1],
                            frame_height=frame.shape[0],
                            startline_y=startline_y,
                            endline_y=endline_y,
                            args=args,
                        )
                        detections = filter_avoidance_by_safe_zone(
                            detections,
                            frame,
                            args,
                        )
                        detections = strip_obstacle_collision_polygons(detections)
                        if not gold_chase_enabled(args):
                            detections = disable_gold_planning(detections)
                        obstacle_summary = collect_obstacle_mst_points_with_car_middle_zone(
                            detections,
                            args,
                            frame.shape,
                        )
                    elif gold_chase_enabled(args):
                        obstacle_summary = collect_gold_only_mst_points(detections, args)
                    else:
                        obstacle_summary = collect_display_only_mst_points(detections)
                if board_ocr is not None:
                    # Crop OCR input from the exact frame that produced these
                    # boxes. Reusing an old box on the current moving frame can
                    # cut away the sign completely.
                    if detection_source_frame is not None and detection_result_fid > 0:
                        ocr_frame = detection_source_frame
                        ocr_fid = detection_result_fid
                    else:
                        ocr_frame = frame
                        ocr_fid = int(fid)
                    ocr_detections = [] if detection_stale else detections
                    board_ocr.update(ocr_frame, ocr_detections, ocr_fid)

                # 2) Binary center extraction block: find the blue/white line
                # centers, then apply the orange ROI and bottom ignore zone.
                binary_result = extract_binary_centers(
                    frame,
                    forbidden_polygons=obstacle_summary["forbidden_polygons"],
                    forbidden_area_threshold=args.avoidance_area_threshold,
                    extra_centers=obstacle_summary["extra_centers"],
                    binary_params=args,
                )
                binary_result = apply_recognition_roi(binary_result, frame.shape, args)
                binary_result["board_flag"] = obstacle_summary["board_flag"]
                binary_result["obstacle_detections"] = detections
                binary_result["forbidden_polygons"] = obstacle_summary["forbidden_polygons"]

                # 3) Path topology block: MST picks the normal/loop branch. Board
                # OCR can temporarily choose the alternate branch.
                selected_main_path, ocr_path_reason = ocr_selected_main_path(args, board_ocr)
                if (
                    board_ocr_path_assist_enabled(args)
                    and int(
                        getattr(
                            args,
                            "board_ocr_reset_filter_on_path_change",
                            BOARD_OCR_RESET_FILTER_ON_PATH_CHANGE_DEFAULT,
                        )
                    )
                    == 1
                    and command_state.get("ocr_selected_main_path") not in (None, selected_main_path)
                ):
                    reset_line_target_memory(command_state)
                command_state["ocr_selected_main_path"] = selected_main_path
                command_state["ocr_path_reason"] = ocr_path_reason
                topology = build_mst_topology(
                    binary_result["mst_centers"],
                    frame_width=frame.shape[1],
                    frame_height=frame.shape[0],
                    preferred_branch_idx=args.preferred_branch,
                    main_path=selected_main_path,
                )
                tracking = tracker.update(
                    topology,
                    binary_result["mst_centers"],
                    frame_width=frame.shape[1],
                )
                previous_tracking = tracking
                # 4) Optional target selection add-ons: gold can pull the target
                # toward a reachable pickup, while avoidance mode handles obstacle
                # hold and global lost-line recovery handles any missing track.
                if gold_chase_enabled(args):
                    binary_result["gold_reachability"] = evaluate_gold_reachability(
                        frame,
                        detections,
                        obstacle_summary,
                        tracking,
                        args,
                    )
                else:
                    binary_result["gold_reachability"] = []
                if (
                    avoidance_enabled(args)
                    and str(getattr(args, "avoidance_planner", "legacy")) == "legacy"
                ):
                    avoidance_status = update_avoidance_mode(
                        args,
                        command_state,
                        detections,
                        tracking,
                    )
                else:
                    command_state["avoidance_active"] = False
                    command_state["avoidance_direction"] = None
                    command_state["avoidance_phase"] = None
                    command_state["avoidance_lost_since_t"] = None
                    command_state["avoidance_exit_since_t"] = None
                    avoidance_status = (
                        "avoid=lattice"
                        if lattice_planner_enabled(args)
                        else "avoid=off"
                    )
                command_mode, data1, args.latest_strategy_status = choose_steering_command(
                    frame,
                    tracking,
                    binary_result.get("gold_reachability", []),
                    detections,
                    detection_stale,
                    args,
                    command_state,
                )
                tx_data1 = int(data1)
                args.latest_obstacle_debug_status = format_obstacle_debug_status(
                    detections,
                    command_state,
                )
                args.latest_strategy_status += f" {avoidance_status}"
                if board_ocr is not None:
                    args.latest_strategy_status += (
                        f" ocr_dir={ocr_path_reason} path={selected_main_path}"
                    )
                args.latest_line_target_x = command_state.get("line_target_x")
                if board_ocr is not None:
                    curve_hold_status = update_ocr_curve_hold_exit(
                        args,
                        board_ocr,
                        tracking,
                        args.latest_line_target_x,
                        frame.shape[1],
                    )
                    if curve_hold_status:
                        args.latest_strategy_status += f" {curve_hold_status}"

                tx_before_stop = int(tx_data1)
                tx_data1, traffic_stop_info = apply_traffic_stop_override(
                    args,
                    command_state,
                    detections,
                    tx_before_stop,
                )
                args.latest_traffic_stop_info = traffic_stop_info
                update_obstacle_priority_debug(
                    args,
                    command_state,
                    tx_data1,
                    traffic_stop_info,
                )
                if verbose_enabled(args) and traffic_stop_info.get("state") not in ("OFF", "IDLE"):
                    log_verbose(
                        args,
                        "[TRAFFIC_STOP] "
                        f"label={traffic_stop_info.get('label') or 'None'} "
                        f"score={traffic_stop_info.get('score')} "
                        f"tx_before={traffic_stop_info.get('tx_before')} "
                        f"tx_after={traffic_stop_info.get('tx_after')} "
                        f"state={traffic_stop_info.get('state')}",
                    )
                args.latest_tc264_tx_target = tx_data1
                args.latest_tc264_uart_connected = tc264 is not None

                # line_tx FPS counts only successful send_auto_target() calls.
                # It is intentionally not the CPU/main-loop processing FPS.
                args.latest_line_output_fps = line_output_rate.get()

                # 5) Display/debug block: overlay all intermediate geometry so a
                # bad target can be traced back to detections, MST, or smoothing.
                display_stride = max(1, int(getattr(args, "display_stride", 1)))
                render_display = last_display is None or processed_frames % display_stride == 0
                if render_display:
                    display = build_display_frame(
                        frame,
                        binary_result,
                        topology,
                        tracking,
                        detections,
                        args,
                        cur_fps,
                    )
                    last_display = display
                else:
                    display = last_display

                if verbose_enabled(args) and args.print_every > 0 and processed_frames % args.print_every == 0:
                    print_debug_line(
                        fid,
                        cur_fps,
                        binary_result,
                        topology,
                        tracking,
                        detections,
                        sent_target_x=tx_data1,
                        line_target_x=args.latest_line_target_x,
                        strategy_status=args.latest_strategy_status,
                        obstacle_status=args.latest_obstacle_debug_status,
                    )
                if tc264 is not None:
                    try:
                        # 6) TC264 output block: only one integer target_x is sent.
                        # The bridge formats it as FF 01 high low checksum FE.
                        if verbose_enabled(args) and target_chain_debug_enabled(args):
                            update_target_chain(
                                command_state,
                                tc264_send_value=None if args.tc264_rx_only else tx_data1,
                            )
                            print(target_chain_log_text(command_state), flush=True)
                        if not args.tc264_rx_only:
                            tc264.send_auto_target(tx_data1)
                            args.latest_line_output_fps = line_output_rate.mark()
                        feedback = tc264.read_available()
                        if feedback:
                            latest_feedback = feedback[-1]
                            if latest_feedback.get("type") in ("line", "text"):
                                args.latest_tc264_feedback = str(latest_feedback.get("text", ""))
                            else:
                                args.latest_tc264_feedback = (
                                    f"cmd={latest_feedback.get('cmd')} "
                                    f"value={latest_feedback.get('value')}"
                                )
                        if args.tc264_print_every > 0 and processed_frames % args.tc264_print_every == 0:
                            tx_text = "rx_only" if args.tc264_rx_only else f"target_x={tx_data1}"
                            builtins.print(f"TC264_TX {tx_text}", flush=True)
                            builtins.print(obstacle_priority_log_text(args), flush=True)
                    except Exception as exc:
                        print(f"[WARN] TC264 UART disabled after error: {exc}", flush=True)
                        try:
                            tc264.close()
                        except Exception:
                            pass
                        tc264 = None
                        args.latest_tc264_uart_connected = False
                web_update_stride = max(1, int(getattr(args, "web_update_stride", 1)))
                if web_preview is not None and display is not None and processed_frames % web_update_stride == 0:
                    web_preview.update(display)
                if not args.no_window and display is not None:
                    cv2.imshow(args.window_name, display)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break
                    if key == ord("m"):
                        if detector_worker_enabled(args):
                            args.detector_worker_enabled = 0
                            print(
                                "[INFO] Async detector OFF; switching to synchronous detector",
                                flush=True,
                            )
                        else:
                            args.detector_worker_enabled = 1
                            print(
                                "[INFO] Async detector ON; independent feeder will start",
                                flush=True,
                            )
                    elif key == ord("p"):
                        paused = not paused
                        print(f"[INFO] paused={paused}", flush=True)
                    elif key == ord("a"):
                        args.avoidance_enabled = 0 if avoidance_enabled(args) else 1
                        command_state["avoidance_active"] = False
                        command_state["avoidance_direction"] = None
                        command_state["avoidance_lost_since_t"] = None
                        command_state["avoidance_exit_since_t"] = None
                        print(
                            f"[INFO] avoidance={'ON' if avoidance_enabled(args) else 'OFF'}",
                            flush=True,
                        )
                    elif key == ord("s") and last_display is not None:
                        cv2.imwrite(args.snapshot, last_display)
                        print(f"[INFO] saved snapshot: {args.snapshot}", flush=True)
                    elif key == ord("1"):
                        args.display_mode = "overlay"
                    elif key == ord("2"):
                        args.display_mode = "original"
                    elif key == ord("3"):
                        args.display_mode = "binary"
    finally:
        if detector_controller is not None:
            detector_controller.stop()
        release_recognizer(recognizer)
        if tc264 is not None:
            tc264.close()
        if web_preview is not None:
            web_preview.stop()
        if board_ocr is not None:
            board_ocr.stop()
        if not args.no_window:
            cv2.destroyAllWindows()

    print("[INFO] visual debug stopped", flush=True)


if __name__ == "__main__":
    main()
