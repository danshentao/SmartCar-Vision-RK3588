#!/usr/bin/env python3
#*********************************************************
import argparse
import sys
import time
from pathlib import Path

# Match the tested RKNN receiver: prefer system numpy/cv2 over broken user-site wheels,
# while keeping user-site packages available later for rknnlite.
for system_pkg_dir in reversed(("/usr/lib/python3/dist-packages", "/usr/lib/python3.10/dist-packages")):
    if Path(system_pkg_dir).exists():
        while system_pkg_dir in sys.path:
            sys.path.remove(system_pkg_dir)
        sys.path.insert(0, system_pkg_dir)

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray  # 发多个值
#*********************************************************

import cv2

from binary_center_pipeline import extract_binary_centers
from centerline_pipeline import CenterlineTracker
from mst_pipeline import build_mst_topology
from obstacle_recognition import (
    ObstacleRecognizer,
    collect_obstacle_mst_points,
    draw_obstacle_overlay,
    process_avoidance_detections,
)
from shm_frame_source import SHM_NAME, SharedMemoryFrameSource
from visualize_centerline import draw_centerline_overlay

# Latest prospect_x after obstacle processing, MST selection, and tracking update.
prospect_x = 320.0




class ProspectXPublisher:
    """Publish prospect_x to TC264 using the same ROS message shape as last_mid_line."""

    def __init__(
        self,
        rclpy_module=None,
        node_cls=None,
        msg_cls=None,
        output_func=print,
    ):
        self.enabled = False
        self._rclpy = None
        self._node = None
        self._publisher = None
        self._msg_cls = None
        self._owns_rclpy_shutdown = False

        try:
            if rclpy_module is None or node_cls is None or msg_cls is None:
                import rclpy as imported_rclpy
                from rclpy.node import Node as imported_node_cls
                from std_msgs.msg import Int32MultiArray as imported_msg_cls

                rclpy_module = imported_rclpy
                node_cls = imported_node_cls
                msg_cls = imported_msg_cls

            self._rclpy = rclpy_module
            if hasattr(self._rclpy, "ok"):
                if not self._rclpy.ok():
                    self._rclpy.init()
                    self._owns_rclpy_shutdown = True
            else:
                self._rclpy.init()
                self._owns_rclpy_shutdown = True

            self._node = node_cls("send_multi_data")
            self._publisher = self._node.create_publisher(msg_cls, "/to_TC264", 10)
            self._msg_cls = msg_cls
            self.enabled = True
            output_func("ROS prospect_x publisher enabled: /to_TC264")
        except Exception as exc:
            output_func(f"ROS prospect_x publisher disabled: {exc}")

    def publish(self, value):
        if not self.enabled or self._publisher is None or self._msg_cls is None:
            return False
        msg = self._msg_cls()
        msg.data = [int(round(float(value)))]
        self._publisher.publish(msg)
        return True

    def close(self):
        if self._node is not None and hasattr(self._node, "destroy_node"):
            self._node.destroy_node()
            self._node = None
        if (
            self._owns_rclpy_shutdown
            and self._rclpy is not None
            and (not hasattr(self._rclpy, "ok") or self._rclpy.ok())
        ):
            self._rclpy.shutdown()
        self.enabled = False


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Shared-memory centerline pipeline with optional prints and display."
    )
    parser.add_argument("--shm-name", default=SHM_NAME)
    parser.add_argument("--startline", type=int, default=0)
    parser.add_argument("--endline", type=int, default=0)
    parser.add_argument("--main-path", choices=("normal", "loop", "auto"), default="normal")
    parser.add_argument(
        "--display-mode",
        choices=("overlay", "original", "binary"),
        default="overlay",
        help="Window/save image mode: overlay, original, or binary.",
    )
    parser.add_argument("--hide-path", action="store_true", help="Do not draw centers, MST paths, or centerline marks.")
    parser.add_argument("--enable-model", action="store_true", help="Enable obstacle model inference before binary processing.")
    parser.add_argument("--model-threshold", type=float, default=0.75)
    parser.add_argument("--model-core", type=int, default=0, help="NPU core for --model-tpes 1; ignored when using the default 3 runtimes.")
    parser.add_argument("--model-tpes", type=int, default=3, help="Number of RKNN model runtimes. Default 3 binds one runtime to each NPU core.")
    parser.add_argument("--avoidance-area-threshold", type=float, default=200.0)
    parser.add_argument("--car-distance", type=int, default=100)
    parser.add_argument("--human-distance", type=int, default=100)
    parser.add_argument("--preferred-branch", type=int, default=-1)
    parser.add_argument("--window-name", default="centerline")
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--save-last", default=None)
    parser.add_argument("--print-centers", action="store_true")
    parser.add_argument("--print-mst", action="store_true")
    parser.add_argument("--print-centerline", action="store_true")
    parser.add_argument("--print-every", type=int, default=1)
    return parser.parse_args(argv)


def _has_cli_option(argv, option_name):
    return any(arg == option_name or arg.startswith(option_name + "=") for arg in argv)


def _ask_display_mode(input_func=input, output_func=print):
    output_func("Select display mode:")
    output_func("  1. overlay: original image + centers/MST/centerline")
    output_func("  2. original: raw image")
    output_func("  3. binary: binary mask")
    answer = input_func("Enter 1/2/3, default 1: ").strip().lower()
    if answer in ("2", "original", "o"):
        return "original"
    if answer in ("3", "binary", "b"):
        return "binary"
    return "overlay"


def _ask_show_path(input_func=input):
    answer = input_func("Show path/centers/MST/centerline? [Y/n]: ").strip().lower()
    return answer not in ("n", "no", "0", "false")


def _ask_enable_model(input_func=input):
    answer = input_func("Enable obstacle model inference? [y/N]: ").strip().lower()
    return answer in ("y", "yes", "1", "true")


def apply_startup_prompts(args, argv=None, input_func=input, output_func=print):
    argv = list(sys.argv[1:] if argv is None else argv)
    has_display_mode = _has_cli_option(argv, "--display-mode")
    has_hide_path = _has_cli_option(argv, "--hide-path")
    has_enable_model = _has_cli_option(argv, "--enable-model")

    if has_display_mode and has_hide_path and has_enable_model:
        return args

    output_func("")
    output_func("=== Centerline display setup ===")
    if not has_display_mode:
        args.display_mode = _ask_display_mode(input_func, output_func)
    if not has_hide_path:
        args.hide_path = not _ask_show_path(input_func)
    if not has_enable_model:
        args.enable_model = _ask_enable_model(input_func)
    output_func(
        "display_mode: {}, show_path: {}, model: {}".format(
            args.display_mode,
            "yes" if not args.hide_path else "no",
            "yes" if args.enable_model else "no",
        )
    )
    output_func("")
    return args


def build_display_frame(
    frame,
    binary_result,
    topology,
    tracking,
    display_mode="overlay",
    show_path=True,
):
    if display_mode == "binary":
        mask = binary_result.get("mask")
        if mask is None:
            base_frame = frame.copy()
        else:
            base_frame = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    else:
        base_frame = frame.copy()

    if display_mode == "original" and not show_path:
        return base_frame
    if display_mode == "binary" and not show_path:
        return base_frame
    if display_mode == "overlay" and not show_path:
        return base_frame

    return draw_centerline_overlay(
        base_frame,
        binary_result,
        topology,
        tracking,
        show_centers=show_path,
        show_mst=show_path,
        show_centerline=show_path,
        show_text=display_mode == "overlay",
    )


def tracking_band_y(previous_tracking, frame_height):
    if previous_tracking and previous_tracking.get("has_valid_path"):
        startline_point = previous_tracking.get("startline_point")
        endline_point = previous_tracking.get("endline_point")
        if startline_point is not None and endline_point is not None:
            return int(startline_point[1]), int(endline_point[1])
    return int(frame_height) - 1, 0


def print_selected_data(fid, fps, binary_result, topology, tracking, args):
    parts = [f"fid={fid}", f"fps={fps:.1f}"]
    if args.print_centers:
        parts.append(f"centers={binary_result['centers']}")
        if binary_result.get("extra_centers"):
            parts.append(f"extra_centers={binary_result['extra_centers']}")
        if binary_result.get("removed_centers"):
            parts.append(f"removed_centers={binary_result['removed_centers']}")
        if "board_flag" in binary_result:
            parts.append(f"board_flag={binary_result['board_flag']}")
    if args.print_mst:
        parts.append(f"path_role={topology.get('selected_path_role', 'normal')}")
        parts.append(f"selected_path={topology.get('selected_path', [])}")
        parts.append(f"normal_path={topology.get('normal_path', [])}")
        parts.append(f"loop_path={topology.get('loop_path', [])}")
    if args.print_centerline:
        parts.append(
            "center_error={:.2f} prospect_x={:.2f} valid={}".format(
                tracking["center_error"],
                tracking["prospect_x"],
                tracking["has_valid_path"],
            )
        )
    if len(parts) > 2:
        print(" ".join(parts), flush=True)


def main():
    #*********************************************************************
    # 初始化ROS（零编译）
    rclpy.init()
    node = Node("send_multi_data")
    pub = node.create_publisher(Int32MultiArray, "/to_TC264", 10)
    #*********************************************************************
    global prospect_x

    args = apply_startup_prompts(parse_args())
    tracker = CenterlineTracker(startline=args.startline, endline=args.endline)
    recognizer = None
    previous_tracking = None
    prospect_publisher = ProspectXPublisher()

    if args.enable_model:
        print("Loading obstacle model...", flush=True)
        recognizer = ObstacleRecognizer(
            threshold=args.model_threshold,
            core_id=args.model_core,
            tpes=args.model_tpes,
        )

    try:
        with SharedMemoryFrameSource(shm_name=args.shm_name) as source:
            print(f"Waiting for shared memory: {args.shm_name}", flush=True)
            last_fid = 0
            fps_t = time.time()
            fps_n = 0
            cur_fps = 0.0
            processed_frames = 0

            while True:
                ok, fid, frame = source.get_frame()
                if not ok or fid == last_fid:
                    if not args.no_window and (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                        break
                    time.sleep(0.01)
                    continue

                last_fid = fid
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
                if recognizer is not None:
                    startline_y, endline_y = tracking_band_y(
                        previous_tracking,
                        frame.shape[0],
                    )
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
                prospect_x = float(tracking["prospect_x"])
                #ROS发送************************************
                msg = Int32MultiArray()
                data1 = int(round(prospect_x))
                msg.data = [data1] 
                pub.publish(msg)
                print("发送成功：", msg.data)
                #*******************************************
                prospect_publisher.publish(prospect_x)
                previous_tracking = tracking
                display_frame = build_display_frame(
                    frame,
                    binary_result,
                    topology,
                    tracking,
                    display_mode=args.display_mode,
                    show_path=not args.hide_path,
                )
                if detections:
                    display_frame = draw_obstacle_overlay(display_frame, detections)

                if args.display_mode == "overlay":
                    cv2.putText(
                        display_frame,
                        f"fps: {cur_fps:.1f}",
                        (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )

                if args.print_every > 0 and processed_frames % args.print_every == 0:
                    print_selected_data(
                        fid,
                        cur_fps,
                        binary_result,
                        topology,
                        tracking,
                        args,
                    )

                if args.save_last:
                    cv2.imwrite(args.save_last, display_frame)

                if not args.no_window:
                    cv2.imshow(args.window_name, display_frame)
                    if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                        break
    finally:
        if recognizer is not None:
            recognizer.release()
        prospect_publisher.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

