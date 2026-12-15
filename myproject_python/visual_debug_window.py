#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OpenCV local debug window for the OrangePi 417work Python vision pipeline.

Recommended location on OrangePi:
    /home/orangepi/Desktop/417work/myproject_python/visual_debug_window.py

Run:
    cd /home/orangepi/Desktop/417work/myproject_python
    python3 visual_debug_window.py

Keys:
    q / ESC : quit
    m       : toggle obstacle model
    p       : pause / resume
    s       : save snapshot
    1       : overlay view
    2       : original view
    3       : binary view
"""

import argparse
import sys
import time
from pathlib import Path

# Prefer system cv2/numpy on OrangePi while keeping user packages available.
for system_pkg_dir in reversed(
    ("/usr/lib/python3/dist-packages", "/usr/lib/python3.10/dist-packages")
):
    if Path(system_pkg_dir).exists():
        while system_pkg_dir in sys.path:
            sys.path.remove(system_pkg_dir)
        sys.path.insert(0, system_pkg_dir)

import cv2
import numpy as np


DEFAULT_PROJECT_DIR = Path("/home/orangepi/Desktop/417work/myproject_python")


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
    from obstacle_recognition import (
        ObstacleRecognizer,
        collect_obstacle_mst_points,
        process_avoidance_detections,
    )
    from shm_frame_source import SHM_NAME, SharedMemoryFrameSource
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
        description="One-file OpenCV debug window for centerline, gold, car/human avoidance."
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
    parser.add_argument("--model-threshold", type=float, default=0.6)
    parser.add_argument("--model-core", type=int, default=0)
    parser.add_argument("--model-tpes", type=int, default=3)
    parser.add_argument("--avoidance-area-threshold", type=float, default=200.0)
    parser.add_argument("--car-distance", type=int, default=100)
    parser.add_argument("--human-distance", type=int, default=100)
    parser.add_argument("--preferred-branch", type=int, default=-1)
    parser.add_argument("--window-name", default="417work visual debug")
    parser.add_argument("--snapshot", default="visual_debug_snapshot.png")
    parser.add_argument("--print-every", type=int, default=10)
    return parser.parse_args()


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
    if label == "board":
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
        draw_forbidden_polygons(display, binary_result.get("forbidden_polygons", []))
        draw_detections(display, detections)

        # Draw injected strategy points more loudly than ordinary centers.
        for point in binary_result.get("extra_centers", []):
            point_xy = safe_int_point(point)
            if point_xy is not None:
                cv2.circle(display, point_xy, 7, (0, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(display, point_xy, 10, (0, 0, 0), 1, cv2.LINE_AA)

    height, width = display.shape[:2]
    center_x = width // 2
    cv2.line(display, (center_x, 0), (center_x, height - 1), (220, 220, 220), 1, cv2.LINE_AA)

    if tracking.get("has_valid_path"):
        prospect_x = int(round(float(tracking.get("prospect_x", center_x))))
        cv2.line(display, (prospect_x, 0), (prospect_x, height - 1), (0, 255, 0), 2, cv2.LINE_AA)

    status = (
        f"fps={fps:.1f} mode={args.display_mode} "
        f"model={'ON' if args.model_enabled else 'OFF'} "
        f"dets={len(detections)} centers={len(binary_result.get('centers', []))} "
        f"extra={len(binary_result.get('extra_centers', []))} "
        f"path={topology.get('selected_path_role', 'normal')} "
        f"err={float(tracking.get('center_error', 0.0)):+.1f} "
        f"px={float(tracking.get('prospect_x', 0.0)):.1f}"
    )
    put_text(display, status, (10, height - 18), color=(255, 255, 255), scale=0.48)
    put_text(display, "keys: q/ESC quit | m model | p pause | s save | 1/2/3 view", (10, height - 42), color=(0, 255, 255), scale=0.45)
    return display


def tracking_band_y(previous_tracking, frame_height):
    if previous_tracking and previous_tracking.get("has_valid_path"):
        startline_point = previous_tracking.get("startline_point")
        endline_point = previous_tracking.get("endline_point")
        if startline_point is not None and endline_point is not None:
            return int(startline_point[1]), int(endline_point[1])
    return int(frame_height) - 1, 0


def create_recognizer(args):
    recognizer_cls = args.modules["ObstacleRecognizer"]
    print(
        f"[INFO] Loading RKNN obstacle model threshold={args.model_threshold} "
        f"core={args.model_core} tpes={args.model_tpes}",
        flush=True,
    )
    return recognizer_cls(
        threshold=args.model_threshold,
        core_id=args.model_core,
        tpes=args.model_tpes,
    )


def release_recognizer(recognizer):
    if recognizer is not None and hasattr(recognizer, "release"):
        recognizer.release()


def print_debug_line(fid, fps, binary_result, topology, tracking, detections):
    labels = [det.get("label", "?") for det in detections]
    print(
        "fid={} fps={:.1f} labels={} centers={} extra={} removed={} "
        "forbidden={} path_role={} selected_path={} prospect_x={:.2f} center_error={:.2f}".format(
            fid,
            fps,
            labels,
            binary_result.get("centers", []),
            binary_result.get("extra_centers", []),
            binary_result.get("removed_centers", []),
            binary_result.get("forbidden_polygons", []),
            topology.get("selected_path_role", "normal"),
            topology.get("selected_path", []),
            float(tracking.get("prospect_x", 0.0)),
            float(tracking.get("center_error", 0.0)),
        ),
        flush=True,
    )


def main():
    args = parse_args()
    project_dir = ensure_project_path(args.project_dir)
    args.modules = import_pipeline(project_dir)

    if args.shm_name is None:
        args.shm_name = args.modules["SHM_NAME"]

    source_cls = args.modules["SharedMemoryFrameSource"]
    extract_binary_centers = args.modules["extract_binary_centers"]
    build_mst_topology = args.modules["build_mst_topology"]
    centerline_tracker_cls = args.modules["CenterlineTracker"]
    process_avoidance_detections = args.modules["process_avoidance_detections"]
    collect_obstacle_mst_points = args.modules["collect_obstacle_mst_points"]

    tracker = centerline_tracker_cls(startline=args.startline, endline=args.endline)
    recognizer = None
    args.model_enabled = not args.no_model
    if args.model_enabled:
        try:
            recognizer = create_recognizer(args)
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

    print(f"[INFO] Project: {project_dir}", flush=True)
    print(f"[INFO] Waiting for shared memory: {args.shm_name}", flush=True)

    try:
        with source_cls(shm_name=args.shm_name) as source:
            cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)

            while True:
                if not paused:
                    ok, fid, frame = source.get_frame()
                    if not ok or frame is None or fid == last_fid:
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

                detections = []
                obstacle_summary = {
                    "board_flag": 0,
                    "extra_centers": [],
                    "forbidden_polygons": [],
                }

                if recognizer is not None and args.model_enabled:
                    startline_y, endline_y = tracking_band_y(previous_tracking, frame.shape[0])
                    detections = recognizer.detect(frame)
                    detections = process_avoidance_detections(
                        detections,
                        frame_width=frame.shape[1],
                        startline_y=startline_y,
                        endline_y=endline_y,
                        car_distance=args.car_distance,
                        human_distance=args.human_distance,
                    )
                    obstacle_summary = collect_obstacle_mst_points(detections)

                binary_result = extract_binary_centers(
                    frame,
                    forbidden_polygons=obstacle_summary["forbidden_polygons"],
                    forbidden_area_threshold=args.avoidance_area_threshold,
                    extra_centers=obstacle_summary["extra_centers"],
                )
                binary_result["board_flag"] = obstacle_summary["board_flag"]
                binary_result["obstacle_detections"] = detections
                binary_result["forbidden_polygons"] = obstacle_summary["forbidden_polygons"]

                topology = build_mst_topology(
                    binary_result["mst_centers"],
                    frame_width=frame.shape[1],
                    frame_height=frame.shape[0],
                    preferred_branch_idx=args.preferred_branch,
                    main_path=args.main_path,
                )
                tracking = tracker.update(
                    topology,
                    binary_result["mst_centers"],
                    frame_width=frame.shape[1],
                )
                previous_tracking = tracking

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

                if args.print_every > 0 and processed_frames % args.print_every == 0:
                    print_debug_line(fid, cur_fps, binary_result, topology, tracking, detections)

                cv2.imshow(args.window_name, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("m"):
                    if args.model_enabled:
                        print("[INFO] Model OFF", flush=True)
                        args.model_enabled = False
                    else:
                        try:
                            if recognizer is None:
                                recognizer = create_recognizer(args)
                            args.model_enabled = True
                            print("[INFO] Model ON", flush=True)
                        except Exception as exc:
                            print(f"[WARN] Model toggle failed: {exc}", flush=True)
                            args.model_enabled = False
                elif key == ord("p"):
                    paused = not paused
                    print(f"[INFO] paused={paused}", flush=True)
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
        release_recognizer(recognizer)
        cv2.destroyAllWindows()

    print("[INFO] visual debug stopped", flush=True)


if __name__ == "__main__":
    main()
