#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Popup viewer for a custom RKNN model.

Default model:
    /home/orangepi/Desktop/417work/myproject_python/model_custom/ppyoloe_board_rk3588.rknn

Run on OrangePi:
    cd /home/orangepi/Desktop/417work/myproject_python
    python3 ppyoloe_board_popup_viewer.py

Keys:
    q / ESC : quit
    m       : toggle model
    p       : pause / resume
    s       : save snapshot
    1       : overlay view
    2       : original view
    3       : binary view
"""

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

from visual_debug_window import (
    DEFAULT_PROJECT_DIR,
    build_display_frame,
    ensure_project_path,
    import_pipeline,
    print_debug_line,
    release_recognizer,
    tracking_band_y,
)

import cv2
import numpy as np


DEFAULT_MODEL_PATH = (
    "/home/orangepi/Desktop/417work/myproject_python/model_custom/"
    "ppyoloe_board_rk3588.rknn"
)


def parse_labels(text):
    labels = [item.strip() for item in str(text or "").split(",") if item.strip()]
    return labels or ["board"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="OpenCV popup viewer for ppyoloe_board_rk3588.rknn."
    )
    parser.add_argument("--project-dir", default=str(DEFAULT_PROJECT_DIR))
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--labels",
        default="car,gold,human,board",
        help="comma-separated labels in class-id order",
    )
    parser.add_argument(
        "--ignore-labels",
        default="board",
        help="comma-separated labels to drop after model detection, e.g. board or board,class_3",
    )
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
    parser.add_argument("--no-model", action="store_true")
    parser.add_argument("--model-threshold", type=float, default=0.4)
    parser.add_argument("--model-core", type=int, default=0)
    parser.add_argument("--model-tpes", type=int, default=1)
    parser.add_argument(
        "--model-every",
        type=int,
        default=1,
        help="run RKNN once every N frames and reuse cached detections between runs",
    )
    parser.add_argument(
        "--async-model",
        action="store_true",
        help="use the old background RKNN queue; default is direct synchronous inference for debugging",
    )
    parser.add_argument("--avoidance-area-threshold", type=float, default=200.0)
    parser.add_argument("--car-distance", type=int, default=100)
    parser.add_argument("--human-distance", type=int, default=100)
    parser.add_argument(
        "--process-band-margin-y",
        type=int,
        default=170,
        help="expand the active startline/endline band upward and downward before obstacle/gold policy",
    )
    parser.add_argument("--preferred-branch", type=int, default=-1)
    parser.add_argument("--window-name", default="ppyoloe board model viewer")
    parser.add_argument("--snapshot", default="ppyoloe_board_snapshot.png")
    parser.add_argument("--print-every", type=int, default=10)
    return parser.parse_args()


def expanded_tracking_band(previous_tracking, frame_height, margin_y):
    startline_y, endline_y = tracking_band_y(previous_tracking, frame_height)
    low_y = max(0, min(startline_y, endline_y) - int(margin_y))
    high_y = min(max(0, int(frame_height) - 1), max(startline_y, endline_y) + int(margin_y))
    return low_y, high_y


def draw_process_band(display, band_y):
    low_y, high_y = [int(value) for value in band_y]
    width = display.shape[1]
    overlay = display.copy()
    cv2.rectangle(overlay, (0, low_y), (width - 1, high_y), (0, 255, 255), -1)
    cv2.addWeighted(overlay, 0.05, display, 0.95, 0, dst=display)
    cv2.line(display, (0, low_y), (width - 1, low_y), (0, 255, 255), 1, cv2.LINE_AA)
    cv2.line(display, (0, high_y), (width - 1, high_y), (0, 255, 255), 1, cv2.LINE_AA)


def filter_ignored_detections(detections, ignore_labels):
    ignored = {label.strip() for label in str(ignore_labels or "").split(",") if label.strip()}
    if not ignored:
        return detections
    return [det for det in detections if det.get("label") not in ignored]


def summarize_labels(detections):
    counts = {}
    for det in detections or []:
        label = str(det.get("label", "?"))
        counts[label] = counts.get(label, 0) + 1
    if not counts:
        return "none"
    return " ".join(f"{label}:{counts[label]}" for label in sorted(counts))


def draw_model_debug_hud(display, model_stats, args):
    lines = [
        f"MODEL {'ON' if args.model_enabled else 'OFF'} calls={model_stats['calls']}",
        f"raw={model_stats['raw']} kept={model_stats['kept']} processed={model_stats['processed']}",
        f"raw_labels={model_stats['raw_labels']}",
        f"kept_labels={model_stats['kept_labels']}",
        f"thr={args.model_threshold:.2f} every={max(1, int(args.model_every))} ignore={args.ignore_labels or 'none'}",
    ]
    y = 70
    for text in lines:
        cv2.putText(
            display,
            text,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            display,
            text,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
        y += 22


class CustomRknnRecognizer:
    def __init__(self, model_path, labels, threshold=0.55, core_id=0, tpes=1):
        self.model_path = str(model_path)
        self.labels = tuple(labels)
        self.threshold = float(threshold)
        self.core_id = int(core_id)
        self.tpes = max(1, int(tpes))

        from model_runtime_config import apply_threshold, import_runtime_func
        from rknnlite.api import RKNNLite

        self.func = import_runtime_func()
        apply_threshold(self.func, self.threshold)
        self.func.CLASSES = tuple(self.labels)

        if not Path(self.model_path).exists():
            raise FileNotFoundError(self.model_path)

        self.rknn_list = []
        self._queue = Queue()
        self._pool = ThreadPoolExecutor(max_workers=self.tpes)
        self._next_runtime = 0
        self._pool_started = False

        try:
            for idx in range(self.tpes):
                self.rknn_list.append(self._create_runtime(RKNNLite, idx))
        except Exception:
            self.release()
            raise

    def _create_runtime(self, rknn_lite_cls, idx):
        rknn = rknn_lite_cls()
        ret = rknn.load_rknn(self.model_path)
        if ret != 0:
            raise RuntimeError(f"load_rknn failed with code {ret}: {self.model_path}")

        core_id = self.core_id if self.tpes == 1 else idx % 3
        ret = rknn.init_runtime(core_mask=self._core_mask(rknn_lite_cls, core_id))
        if ret != 0:
            raise RuntimeError(f"init_runtime failed with code {ret}")
        return rknn

    @staticmethod
    def _core_mask(rknn_lite_cls, core_id):
        if core_id == 0:
            return rknn_lite_cls.NPU_CORE_0
        if core_id == 1:
            return rknn_lite_cls.NPU_CORE_1
        if core_id == 2:
            return rknn_lite_cls.NPU_CORE_2
        if core_id == -1:
            return rknn_lite_cls.NPU_CORE_0_1_2
        return rknn_lite_cls.NPU_CORE_AUTO

    def _submit(self, frame):
        rknn = self.rknn_list[self._next_runtime % self.tpes]
        self._next_runtime += 1
        self._queue.put(self._pool.submit(self._detect_with_runtime, rknn, frame.copy()))

    def _detect_with_runtime(self, rknn, frame):
        from obstacle_recognition import normalize_detections

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_in = cv2.resize(img_rgb, self.func.IMG_SIZE)
        img_in = np.expand_dims(img_in, 0)
        outputs = rknn.inference(inputs=[img_in])
        boxes, classes, scores = self.func.post_process(outputs, frame.shape[:2])
        return normalize_detections(boxes, classes, scores, self.labels)

    def _start_pool(self, frame):
        for _ in range(self.tpes + 1):
            self._submit(frame)
        self._pool_started = True

    def detect(self, frame):
        if not self._pool_started:
            self._start_pool(frame)
        self._submit(frame)
        if self._queue.empty():
            return []
        return self._queue.get().result()

    def detect_sync(self, frame):
        if not self.rknn_list:
            return []
        return self._detect_with_runtime(self.rknn_list[0], frame)

    def release(self):
        while hasattr(self, "_queue") and not self._queue.empty():
            try:
                self._queue.get_nowait().cancel()
            except Exception:
                break
        if getattr(self, "_pool", None) is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        for rknn in getattr(self, "rknn_list", []):
            if rknn is not None:
                rknn.release()
        self.rknn_list = []
        self._pool_started = False


def create_custom_recognizer(args):
    labels = parse_labels(args.labels)
    print(
        "[INFO] Loading custom RKNN model={} labels={} threshold={} core={} tpes={}".format(
            args.model_path,
            labels,
            args.model_threshold,
            args.model_core,
            args.model_tpes,
        ),
        flush=True,
    )
    return CustomRknnRecognizer(
        model_path=args.model_path,
        labels=labels,
        threshold=args.model_threshold,
        core_id=args.model_core,
        tpes=args.model_tpes,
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
            recognizer = create_custom_recognizer(args)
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
    cached_detections = []
    cached_summary = {"board_flag": 0, "extra_centers": [], "forbidden_polygons": []}
    model_stats = {
        "calls": 0,
        "raw": 0,
        "kept": 0,
        "processed": 0,
        "raw_labels": "none",
        "kept_labels": "none",
    }

    print(f"[INFO] Project: {project_dir}", flush=True)
    print(f"[INFO] Waiting for shared memory: {args.shm_name}", flush=True)
    print(f"[INFO] Model every {max(1, int(args.model_every))} frame(s)", flush=True)
    print(f"[INFO] Model mode: {'async queue' if args.async_model else 'sync direct'}", flush=True)
    print(
        f"[INFO] Active process band margin_y={int(args.process_band_margin_y)} "
        f"threshold={args.model_threshold} ignore_labels={args.ignore_labels}",
        flush=True,
    )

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

                active_band_y = expanded_tracking_band(
                    previous_tracking,
                    frame.shape[0],
                    args.process_band_margin_y,
                )
                obstacle_summary = cached_summary
                detections = cached_detections
                model_interval = max(1, int(args.model_every))
                run_model = (
                    recognizer is not None
                    and args.model_enabled
                    and ((processed_frames - 1) % model_interval == 0)
                )
                if run_model:
                    raw_detections = (
                        recognizer.detect(frame)
                        if args.async_model
                        else recognizer.detect_sync(frame)
                    )
                    model_stats["calls"] += 1
                    model_stats["raw"] = len(raw_detections)
                    model_stats["raw_labels"] = summarize_labels(raw_detections)
                    detections = filter_ignored_detections(raw_detections, args.ignore_labels)
                    model_stats["kept"] = len(detections)
                    model_stats["kept_labels"] = summarize_labels(detections)
                    detections = process_avoidance_detections(
                        detections,
                        frame_width=frame.shape[1],
                        startline_y=active_band_y[0],
                        endline_y=active_band_y[1],
                        car_distance=args.car_distance,
                        human_distance=args.human_distance,
                    )
                    model_stats["processed"] = len(detections)
                    obstacle_summary = collect_obstacle_mst_points(detections)
                    cached_detections = detections
                    cached_summary = obstacle_summary

                if recognizer is None or not args.model_enabled:
                    detections = []
                    obstacle_summary = {"board_flag": 0, "extra_centers": [], "forbidden_polygons": []}
                    model_stats["raw"] = 0
                    model_stats["kept"] = 0
                    model_stats["processed"] = 0
                    model_stats["raw_labels"] = "none"
                    model_stats["kept_labels"] = "none"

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
                cv2.putText(
                    display,
                    f"FPS {cur_fps:.1f}",
                    (12, 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.95,
                    (0, 0, 0),
                    4,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    display,
                    f"FPS {cur_fps:.1f}",
                    (12, 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.95,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                if args.display_mode != "binary":
                    draw_process_band(display, active_band_y)
                draw_model_debug_hud(display, model_stats, args)
                last_display = display

                if args.print_every > 0 and processed_frames % args.print_every == 0:
                    print_debug_line(fid, cur_fps, binary_result, topology, tracking, detections)
                    print(
                        "model_calls={} raw={} kept={} processed={} raw_labels={} kept_labels={}".format(
                            model_stats["calls"],
                            model_stats["raw"],
                            model_stats["kept"],
                            model_stats["processed"],
                            model_stats["raw_labels"],
                            model_stats["kept_labels"],
                        ),
                        flush=True,
                    )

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
                                recognizer = create_custom_recognizer(args)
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

    print("[INFO] ppyoloe custom popup viewer stopped", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
