#!/usr/bin/env python3

import argparse
from pathlib import Path
import threading

import cv2
import numpy as np

from model_runtime_config import (
    DEFAULT_THRESHOLD,
    apply_threshold,
    import_runtime_func,
    runtime_model_info,
)


BOARD_LABEL_ALIASES = {"board", "sign"}


def is_board_label(label):
    return str(label) in BOARD_LABEL_ALIASES


def box_points(box):
    left, top, right, bottom = [int(round(float(value))) for value in box]
    center_x = int(round((left + right) / 2.0))
    center_y = int(round((top + bottom) / 2.0))
    return {
        "center": (center_x, center_y),
        "top_mid": (center_x, top),
        "bottom_mid": (center_x, bottom),
    }


def normalize_detection(box, class_id, score, labels):
    int_box = tuple(int(round(float(value))) for value in box)
    class_id = int(class_id)
    raw_label = labels[class_id] if class_id < len(labels) else f"class_{class_id}"
    label = str(raw_label)
    return {
        "box": int_box,
        "class_id": class_id,
        "label": label,
        "raw_label": raw_label,
        "score": float(score),
        "points": box_points(int_box),
    }


def normalize_detections(boxes, classes, scores, labels):
    if boxes is None or classes is None or scores is None:
        return []
    return [
        normalize_detection(box, class_id, score, labels)
        for box, class_id, score in zip(boxes, classes, scores)
    ]


def detection_line_in_band(detection, startline_y, endline_y):
    low_y = min(int(startline_y), int(endline_y))
    high_y = max(int(startline_y), int(endline_y))
    points = detection["points"]
    return all(
        low_y <= int(point[1]) <= high_y
        for point in (
            points["top_mid"],
            points["center"],
            points["bottom_mid"],
        )
    )


def _shift_points(points, distance, frame_width, direction):
    max_x = max(0, int(frame_width) - 1)
    min_x = 0
    shifted = {}
    for name, point in points.items():
        if direction == "left":
            x = max(min_x, int(point[0]) - int(distance))
        else:
            x = min(max_x, int(point[0]) + int(distance))
        shifted[name] = (x, int(point[1]))
    return shifted


def avoidance_direction(points, frame_width):
    frame_center_x = int(frame_width) / 2.0
    return "right" if int(points["center"][0]) < frame_center_x else "left"


def build_avoidance_polygon(points, avoidance_points):
    return [
        tuple(points["top_mid"]),
        tuple(avoidance_points["top_mid"]),
        tuple(avoidance_points["bottom_mid"]),
        tuple(points["bottom_mid"]),
    ]


def process_avoidance_detections(
    detections,
    frame_width,
    startline_y,
    endline_y,
    car_distance=100,
    human_distance=100,
):
    processed = []
    for detection in detections:
        item = dict(detection)
        item["in_start_end_band"] = detection_line_in_band(
            item,
            startline_y=startline_y,
            endline_y=endline_y,
        )
        item["avoidance_points"] = None
        item["avoidance_polygon"] = None
        item["avoidance_distance"] = 0
        item["avoidance_action"] = "outside_start_end_band"

        if not item["in_start_end_band"]:
            processed.append(item)
            continue

        label = item["label"]
        if is_board_label(label):
            item["avoidance_action"] = "ignore_board"
        elif label == "gold":
            item["avoidance_action"] = "reserved_gold"
        elif label == "car":
            item["avoidance_distance"] = int(car_distance)
            direction = avoidance_direction(item["points"], frame_width)
            item["avoidance_action"] = f"car_shift_{direction}"
            item["avoidance_points"] = _shift_points(
                item["points"],
                item["avoidance_distance"],
                frame_width,
                direction,
            )
            item["avoidance_polygon"] = build_avoidance_polygon(
                item["points"],
                item["avoidance_points"],
            )
        elif label == "human":
            item["avoidance_distance"] = int(human_distance)
            direction = avoidance_direction(item["points"], frame_width)
            item["avoidance_action"] = f"human_shift_{direction}"
            item["avoidance_points"] = _shift_points(
                item["points"],
                item["avoidance_distance"],
                frame_width,
                direction,
            )
            item["avoidance_polygon"] = build_avoidance_polygon(
                item["points"],
                item["avoidance_points"],
            )
        else:
            item["avoidance_action"] = "unsupported_label"

        processed.append(item)
    return processed


def collect_obstacle_mst_points(detections):
    extra_centers = []
    forbidden_polygons = []
    board_flag = 0

    for detection in detections:
        action = detection.get("avoidance_action")
        if is_board_label(detection.get("label")):
            board_flag = 1
        if action == "reserved_gold":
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
            if detection.get("avoidance_polygon"):
                forbidden_polygons.append(
                    [tuple(point) for point in detection["avoidance_polygon"]]
                )

    return {
        "board_flag": board_flag,
        "extra_centers": extra_centers,
        "forbidden_polygons": forbidden_polygons,
    }


def draw_obstacle_overlay(frame, detections):
    overlay = frame.copy()
    for detection in detections:
        left, top, right, bottom = detection["box"]
        points = detection["points"]
        label = detection["label"]
        score = detection["score"]

        cv2.rectangle(overlay, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.line(overlay, points["top_mid"], points["center"], (0, 255, 255), 2)
        cv2.line(overlay, points["center"], points["bottom_mid"], (0, 255, 255), 2)
        cv2.circle(overlay, points["top_mid"], 5, (255, 0, 0), -1)
        cv2.circle(overlay, points["center"], 5, (0, 0, 255), -1)
        cv2.circle(overlay, points["bottom_mid"], 5, (0, 255, 255), -1)
        avoidance_points = detection.get("avoidance_points")
        avoidance_polygon = detection.get("avoidance_polygon")
        if avoidance_polygon:
            polygon = np.array(avoidance_polygon, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(overlay, [polygon], isClosed=True, color=(255, 0, 255), thickness=2)
        if avoidance_points:
            cv2.line(
                overlay,
                avoidance_points["top_mid"],
                avoidance_points["center"],
                (255, 0, 255),
                2,
            )
            cv2.line(
                overlay,
                avoidance_points["center"],
                avoidance_points["bottom_mid"],
                (255, 0, 255),
                2,
            )
            cv2.circle(overlay, avoidance_points["top_mid"], 5, (255, 0, 255), -1)
            cv2.circle(overlay, avoidance_points["center"], 5, (255, 0, 255), -1)
            cv2.circle(overlay, avoidance_points["bottom_mid"], 5, (255, 0, 255), -1)
        cv2.putText(
            overlay,
            f"{label} {score:.2f}",
            (left, max(20, top - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
    return overlay


class ObstacleRecognizer:
    def __init__(self, threshold=DEFAULT_THRESHOLD, core_id=0, tpes=1):
        self.threshold = threshold
        self.core_id = int(core_id)
        self.tpes = max(1, int(tpes))
        self.func = import_runtime_func()
        apply_threshold(self.func, threshold)
        self.info = runtime_model_info(threshold)
        if len(self.info["models"]) != 1:
            raise RuntimeError(
                f"expected exactly one RKNN model, got {self.info['models']}"
            )

        from rknnlite.api import RKNNLite

        self.rknn_list = []
        self.runtime_core_ids = []
        self._runtime_locks = []
        self._next_runtime = 0
        self._next_runtime_lock = threading.Lock()

        try:
            for idx in range(self.tpes):
                rknn = self._create_runtime(RKNNLite, idx)
                self.rknn_list.append(rknn)
        except Exception:
            self.release()
            raise

        self.rknn = self.rknn_list[0] if self.rknn_list else None

    def _create_runtime(self, rknn_lite_cls, idx):
        rknn = rknn_lite_cls()
        try:
            ret = rknn.load_rknn(self.info["models"][0])
            if ret != 0:
                raise RuntimeError(f"load_rknn failed with code {ret}")

            if self.tpes == 1:
                core_id = self.core_id
            else:
                # For multiple contexts, start at core_id and allocate one
                # dedicated NPU core to each context. The caller is responsible for
                # invoking the contexts concurrently; detect() itself stays
                # synchronous so returned detections always match the input frame.
                base_core = self.core_id if self.core_id in (0, 1, 2) else 0
                core_id = (base_core + idx) % 3
            core_mask = self._core_mask(rknn_lite_cls, core_id)
            ret = rknn.init_runtime(core_mask=core_mask)
            if ret != 0:
                raise RuntimeError(f"init_runtime failed with code {ret}")
        except Exception:
            try:
                rknn.release()
            except Exception:
                pass
            raise
        self.runtime_core_ids.append(core_id)
        self._runtime_locks.append(threading.Lock())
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

    def _detect_with_runtime(self, rknn, frame):
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_in = cv2.resize(img_rgb, self.func.IMG_SIZE)
        img_in = np.expand_dims(img_in, 0)
        outputs = rknn.inference(inputs=[img_in])
        if outputs is None:
            return []
        boxes, classes, scores = self.func.post_process(outputs, frame.shape[:2])
        return normalize_detections(boxes, classes, scores, self.func.CLASSES)

    def detect(self, frame):
        if frame is None or not self.rknn_list:
            return []
        with self._next_runtime_lock:
            runtime_index = self._next_runtime % len(self.rknn_list)
            self._next_runtime += 1
        # A runtime context must never receive two inference calls at once.
        # Different contexts may still run concurrently from different caller
        # threads.
        with self._runtime_locks[runtime_index]:
            return self._detect_with_runtime(self.rknn_list[runtime_index], frame)

    def detect_and_draw(self, frame):
        detections = self.detect(frame)
        return draw_obstacle_overlay(frame, detections), detections

    def release(self):
        for rknn in getattr(self, "rknn_list", []):
            if rknn is not None:
                rknn.release()
        self.rknn_list = []
        self.runtime_core_ids = []
        self._runtime_locks = []
        self.rknn = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run obstacle recognition and draw box center/top/bottom midpoints."
    )
    parser.add_argument("image", help="Input image path")
    parser.add_argument("-o", "--output", default=None)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--core", type=int, default=0, help="NPU core for --tpes 1.")
    parser.add_argument(
        "--tpes",
        type=int,
        default=1,
        help="Number of RKNN runtime contexts; concurrent calls must be scheduled by the caller.",
    )
    parser.add_argument("--startline-y", type=int, default=None)
    parser.add_argument("--endline-y", type=int, default=None)
    parser.add_argument("--car-distance", type=int, default=100)
    parser.add_argument("--human-distance", type=int, default=100)
    return parser.parse_args()


def build_output_path(image_path, output_path):
    if output_path:
        return output_path
    path = Path(image_path)
    return str(path.with_name(path.stem + "_obstacle" + path.suffix))


def main():
    args = parse_args()
    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(f"failed to read image: {args.image}")

    output_path = build_output_path(args.image, args.output)
    with ObstacleRecognizer(threshold=args.threshold, core_id=args.core, tpes=args.tpes) as recognizer:
        detections = recognizer.detect(image)
        if args.startline_y is not None and args.endline_y is not None:
            detections = process_avoidance_detections(
                detections,
                frame_width=image.shape[1],
                startline_y=args.startline_y,
                endline_y=args.endline_y,
                car_distance=args.car_distance,
                human_distance=args.human_distance,
            )
        overlay = draw_obstacle_overlay(image, detections)

    if not cv2.imwrite(output_path, overlay):
        raise RuntimeError(f"failed to save output image: {output_path}")

    print(f"input      : {args.image}")
    print(f"output     : {output_path}")
    print(f"detections : {len(detections)}")
    for detection in detections:
        print(
            "{} score={:.3f} box={} center={} top_mid={} bottom_mid={}".format(
                detection["label"],
                detection["score"],
                detection["box"],
                detection["points"]["center"],
                detection["points"]["top_mid"],
                detection["points"]["bottom_mid"],
            )
        )
        if detection.get("avoidance_points"):
            print(
                "  avoidance_action={} distance={} center={} top_mid={} bottom_mid={}".format(
                    detection["avoidance_action"],
                    detection["avoidance_distance"],
                    detection["avoidance_points"]["center"],
                    detection["avoidance_points"]["top_mid"],
                    detection["avoidance_points"]["bottom_mid"],
                )
            )


if __name__ == "__main__":
    main()
