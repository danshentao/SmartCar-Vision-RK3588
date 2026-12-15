#!/usr/bin/env python3

import argparse
import json
import socket
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing import resource_tracker, shared_memory
from pathlib import Path
from queue import Queue

import cv2
import numpy as np


SHM_NAME = "shm_ar_video"
SHM_HEADER_SIZE = 16
MAX_FRAME_WIDTH = 4096
MAX_FRAME_HEIGHT = 4096
DEFAULT_LABELS = ("car", "gold", "human", "board")
NPU_DEVFREQ_DIR = Path("/sys/class/devfreq/fdab0000.npu")


def remove_shm_from_resource_tracker(shm_name):
    try:
        resource_tracker.unregister("/" + shm_name, "shared_memory")
    except Exception:
        pass


def decode_shared_memory_frame(shm):
    header = bytes(shm.buf[:SHM_HEADER_SIZE])
    fid, width, height = struct.unpack("QII", header)
    if (
        width <= 0
        or height <= 0
        or width > MAX_FRAME_WIDTH
        or height > MAX_FRAME_HEIGHT
    ):
        raise ValueError(f"invalid shared-memory frame size: {width}x{height}")

    size = width * height * 3
    if SHM_HEADER_SIZE + size > len(shm.buf):
        raise ValueError(
            f"shared-memory frame exceeds buffer: {width}x{height} needs {size} bytes"
        )

    img_view = np.ndarray(
        (height, width, 3),
        dtype=np.uint8,
        buffer=shm.buf[SHM_HEADER_SIZE : SHM_HEADER_SIZE + size],
    )
    frame = img_view.copy()
    del img_view
    frame = cv2.flip(frame, 0)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    return fid, frame


class SharedMemoryFrameSource:
    def __init__(self, shm_name=SHM_NAME, poll_interval=0.002):
        self.shm_name = shm_name
        self.poll_interval = float(poll_interval)
        self._shm = None

    def connect(self):
        if self._shm is not None:
            return True
        self._shm = shared_memory.SharedMemory(name=self.shm_name)
        remove_shm_from_resource_tracker(self.shm_name)
        return True

    def read(self):
        if self._shm is None:
            self.connect()
        return decode_shared_memory_frame(self._shm)

    def close(self):
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            self._shm = None


def load_labels(path):
    if path and Path(path).exists():
        labels = [
            line.strip()
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if labels:
            return tuple(labels)
    return DEFAULT_LABELS


def _read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="ignore").strip()
    except Exception:
        return ""


def npu_core_label(core):
    core = int(core)
    if core == -1:
        return "0+1+2"
    if core in (0, 1, 2):
        return str(core)
    return "auto"


def read_npu_status(core=None):
    load_text = _read_text(NPU_DEVFREQ_DIR / "load")
    cur_freq_text = _read_text(NPU_DEVFREQ_DIR / "cur_freq")
    governor = _read_text(NPU_DEVFREQ_DIR / "governor")
    load_percent = None
    load_freq_hz = None
    cur_freq_hz = None

    if "@" in load_text:
        left, right = load_text.split("@", 1)
        try:
            load_percent = float(left.strip())
        except Exception:
            load_percent = None
        try:
            load_freq_hz = int(right.strip().replace("Hz", ""))
        except Exception:
            load_freq_hz = None
    else:
        try:
            load_percent = float(load_text)
        except Exception:
            load_percent = None

    try:
        cur_freq_hz = int(cur_freq_text)
    except Exception:
        cur_freq_hz = load_freq_hz

    freq_hz = cur_freq_hz or load_freq_hz
    freq_mhz = (float(freq_hz) / 1_000_000.0) if freq_hz else None
    core_text = npu_core_label(core) if core is not None else "unknown"
    per_core = "unavailable"
    if load_percent is None and freq_mhz is None:
        text = f"NPU total: unavailable | core={core_text}"
    elif load_percent is None:
        text = f"NPU total: -- @ {freq_mhz:.0f}MHz | core={core_text}"
    elif freq_mhz is None:
        text = f"NPU total: {load_percent:.0f}% | core={core_text}"
    else:
        text = f"NPU total: {load_percent:.0f}% @ {freq_mhz:.0f}MHz | core={core_text}"

    return {
        "load_raw": load_text,
        "load_percent": load_percent,
        "cur_freq_hz": freq_hz,
        "cur_freq_mhz": freq_mhz,
        "governor": governor,
        "core": core,
        "core_text": core_text,
        "per_core": per_core,
        "text": text,
    }


def scale_boxes_to_original(boxes, img_shape, img_size):
    h, w = img_shape[:2]
    boxes = boxes.astype(np.float32)
    if boxes.size and float(np.nanmax(boxes)) <= 2.0:
        boxes[:, [0, 2]] *= float(img_size[0])
        boxes[:, [1, 3]] *= float(img_size[1])
    scale = np.array(
        [w / img_size[0], h / img_size[1], w / img_size[0], h / img_size[1]],
        dtype=np.float32,
    )
    boxes = boxes * scale
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w - 1)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h - 1)
    return boxes


def dfl(position):
    n, c, h, w = position.shape
    p_num = 4
    mc = c // p_num
    y = position.reshape(n, p_num, mc, h, w).astype(np.float32)
    exp_y = np.exp(y - np.max(y, axis=2, keepdims=True))
    y_softmax = exp_y / np.sum(exp_y, axis=2, keepdims=True)
    acc = np.arange(mc, dtype=np.float32).reshape(1, 1, mc, 1, 1)
    return np.sum(y_softmax * acc, axis=2)


def box_process(position, img_size):
    grid_h, grid_w = position.shape[2:4]
    col, row = np.meshgrid(np.arange(0, grid_w), np.arange(0, grid_h))
    col = col.reshape(1, 1, grid_h, grid_w).astype(np.float32)
    row = row.reshape(1, 1, grid_h, grid_w).astype(np.float32)
    grid = np.concatenate((col, row), axis=1)
    stride = np.array(
        [img_size[1] // grid_h, img_size[0] // grid_w], dtype=np.float32
    ).reshape(1, 2, 1, 1)
    position = dfl(position)
    box_xy = grid + 0.5 - position[:, 0:2, :, :]
    box_xy2 = grid + 0.5 + position[:, 2:4, :, :]
    return np.concatenate((box_xy * stride, box_xy2 * stride), axis=1)


def sp_flatten(data):
    ch = data.shape[1]
    data = data.transpose(0, 2, 3, 1)
    return data.reshape(-1, ch)


def sigmoid(x):
    x = np.clip(x.astype(np.float32), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def normalize_class_scores(class_probs):
    class_probs = np.asarray(class_probs, dtype=np.float32)
    if class_probs.size == 0:
        return class_probs
    finite = class_probs[np.isfinite(class_probs)]
    if finite.size == 0:
        return class_probs
    min_score = float(np.min(finite))
    max_score = float(np.max(finite))
    if min_score < -1e-3 or max_score > 1.001:
        return sigmoid(class_probs)
    return class_probs


def filter_by_confidence(boxes, box_confidences, class_probs, threshold):
    box_confidences = box_confidences.reshape(-1)
    class_max_score = np.max(class_probs, axis=-1)
    classes = np.argmax(class_probs, axis=-1)
    keep = np.where(class_max_score * box_confidences >= threshold)
    return boxes[keep], classes[keep], (class_max_score * box_confidences)[keep]


def post_process_single_output(outputs, img_shape, img_size, threshold):
    pred = outputs[0]
    pred = np.asarray(pred)
    if pred.ndim == 3:
        pred = pred[0]
    if pred.ndim != 2 or pred.shape[1] < 6:
        return [], [], []

    pred = pred.astype(np.float32)
    boxes = pred[:, :4]

    if pred.shape[1] == 6:
        scores = pred[:, 4]
        classes = pred[:, 5].astype(np.int32)
    else:
        class_probs = normalize_class_scores(pred[:, 4:])
        scores = np.max(class_probs, axis=1)
        classes = np.argmax(class_probs, axis=1).astype(np.int32)

    keep = scores >= float(threshold)
    if not np.any(keep):
        return [], [], []

    boxes = scale_boxes_to_original(boxes[keep], img_shape, img_size)
    return boxes, classes[keep], scores[keep]


def post_process_rknn_opt(outputs, img_shape, img_size, threshold):
    boxes, scores, classes_conf = [], [], []
    branch_count = 3
    pair_per_branch = len(outputs) // branch_count
    if pair_per_branch < 2:
        return [], [], []

    for i in range(branch_count):
        first = np.asarray(outputs[pair_per_branch * i]).astype(np.float32)
        second = np.asarray(outputs[pair_per_branch * i + 1]).astype(np.float32)
        first_ch = int(first.shape[1]) if first.ndim == 4 else 0
        second_ch = int(second.shape[1]) if second.ndim == 4 else 0

        # PP-YOLOE raw deploy head is cls/box per scale on this model:
        # cls: (1, num_classes, H, W), box: (1, 4 * reg_max, H, W).
        # Use channel shape to avoid depending on exported tensor order.
        if second_ch % 4 == 0 and second_ch > first_ch:
            box_tensor, cls_tensor = second, first
        elif first_ch % 4 == 0 and first_ch > second_ch:
            box_tensor, cls_tensor = first, second
        else:
            # Fall back to the common Rockchip sample order: box then cls.
            box_tensor, cls_tensor = first, second

        boxes.append(box_process(box_tensor, img_size))
        classes_conf.append(cls_tensor)
        if pair_per_branch >= 3:
            scores.append(
                np.asarray(outputs[pair_per_branch * i + 2]).astype(np.float32)
            )
        else:
            scores.append(np.ones_like(cls_tensor[:, :1, :, :], dtype=np.float32))

    boxes = np.concatenate([sp_flatten(item) for item in boxes])
    classes_conf = np.concatenate([sp_flatten(item) for item in classes_conf])
    scores = np.concatenate([sp_flatten(item) for item in scores])
    boxes, classes, scores = filter_by_confidence(
        boxes, scores, classes_conf, float(threshold)
    )
    if boxes is None or len(boxes) == 0:
        return [], [], []
    boxes = scale_boxes_to_original(boxes, img_shape, img_size)
    return boxes, classes, scores


def post_process(outputs, img_shape, img_size, threshold):
    if len(outputs) == 1:
        return post_process_single_output(outputs, img_shape, img_size, threshold)
    if len(outputs) != 6:
        return [], [], []
    return post_process_rknn_opt(outputs, img_shape, img_size, threshold)


def _box_iou(box, boxes):
    if len(boxes) == 0:
        return np.array([], dtype=np.float32)
    x1 = np.maximum(float(box[0]), boxes[:, 0])
    y1 = np.maximum(float(box[1]), boxes[:, 1])
    x2 = np.minimum(float(box[2]), boxes[:, 2])
    y2 = np.minimum(float(box[3]), boxes[:, 3])
    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h
    box_area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )
    union = box_area + areas - inter + 1e-6
    return inter / union


def nms_detections(detections, iou_threshold=0.45, max_detections=80):
    if not detections:
        return []
    if float(iou_threshold) < 0:
        return sorted(detections, key=lambda item: item["score"], reverse=True)[
            : int(max_detections)
        ]

    kept = []
    for class_id in sorted({int(item["class_id"]) for item in detections}):
        items = [item for item in detections if int(item["class_id"]) == class_id]
        items.sort(key=lambda item: float(item["score"]), reverse=True)
        boxes = np.array([item["box"] for item in items], dtype=np.float32)
        order = list(range(len(items)))
        while order:
            current = order.pop(0)
            kept.append(items[current])
            if not order:
                break
            rest_boxes = boxes[np.array(order, dtype=np.int32)]
            ious = _box_iou(boxes[current], rest_boxes)
            order = [
                idx for idx, iou in zip(order, ious) if float(iou) <= float(iou_threshold)
            ]

    kept.sort(key=lambda item: float(item["score"]), reverse=True)
    max_detections = int(max_detections)
    if max_detections > 0:
        return kept[:max_detections]
    return kept


class RKNNDetector:
    def __init__(
        self,
        model_path,
        labels,
        threshold=0.55,
        core=0,
        img_size=320,
        rknn_lite_path=None,
        nms_threshold=0.45,
        max_detections=80,
        tpes=3,
    ):
        if rknn_lite_path and Path(rknn_lite_path).exists():
            sys.path.insert(0, str(Path(rknn_lite_path).resolve()))
        from rknnlite.api import RKNNLite

        self.model_path = str(model_path)
        self.labels = tuple(labels)
        self.threshold = float(threshold)
        self.img_size = (int(img_size), int(img_size))
        self.nms_threshold = float(nms_threshold)
        self.max_detections = int(max_detections)
        self.core = int(core)
        self.tpes = max(1, int(tpes))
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

        self.rknn = self.rknn_list[0] if self.rknn_list else None

    def _create_runtime(self, rknn_cls, idx):
        rknn = rknn_cls()
        ret = rknn.load_rknn(self.model_path)
        if ret != 0:
            raise RuntimeError(f"load_rknn failed: {ret}")

        core_id = self.core if self.tpes == 1 else idx % 3
        core_mask = self._core_mask(rknn_cls, core_id)
        ret = rknn.init_runtime(core_mask=core_mask)
        if ret != 0:
            raise RuntimeError(f"init_runtime failed: {ret}")
        return rknn

    @staticmethod
    def _core_mask(rknn_cls, core):
        if core == 0:
            return rknn_cls.NPU_CORE_0
        if core == 1:
            return rknn_cls.NPU_CORE_1
        if core == 2:
            return rknn_cls.NPU_CORE_2
        if core == -1:
            return rknn_cls.NPU_CORE_0_1_2
        return rknn_cls.NPU_CORE_AUTO

    def _decode_outputs(self, outputs, img_shape):
        boxes, classes, scores = post_process(
            outputs, img_shape, self.img_size, self.threshold
        )
        detections = []
        for box, class_id, score in zip(boxes, classes, scores):
            if float(score) < self.threshold:
                continue
            class_id = int(class_id)
            label = (
                self.labels[class_id]
                if class_id < len(self.labels)
                else f"class_{class_id}"
            )
            left, top, right, bottom = [int(round(float(v))) for v in box]
            detections.append(
                {
                    "label": label,
                    "class_id": class_id,
                    "score": float(score),
                    "box": (left, top, right, bottom),
                }
            )
        return nms_detections(
            detections,
            iou_threshold=self.nms_threshold,
            max_detections=self.max_detections,
        )

    def _detect_with_runtime(self, rknn, frame):
        try:
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_in = cv2.resize(img_rgb, self.img_size)
            img_in = np.expand_dims(img_in, 0)
            outputs = rknn.inference(inputs=[img_in])
            if outputs is None:
                return []
            return self._decode_outputs(outputs, frame.shape[:2])
        except Exception:
            return []

    def _submit(self, frame):
        rknn = self.rknn_list[self._next_runtime % self.tpes]
        self._next_runtime += 1
        self._queue.put(self._pool.submit(self._detect_with_runtime, rknn, frame.copy()))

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
        try:
            return self._queue.get().result(timeout=2.0)
        except Exception:
            return []

    def release(self):
        while hasattr(self, "_queue") and not self._queue.empty():
            try:
                self._queue.get_nowait().cancel()
            except Exception:
                break
        if getattr(self, "_pool", None) is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        for rknn in getattr(self, "rknn_list", []):
            if rknn is not None:
                rknn.release()
        self.rknn_list = []
        self.rknn = None
        self._pool_started = False


class DetectionTracker:
    """Lightweight temporal box smoothing for preview stability."""

    def __init__(
        self,
        enabled=True,
        hold_seconds=0.25,
        smooth_alpha=0.40,
        iou_threshold=0.25,
    ):
        self.enabled = bool(int(enabled))
        self.hold_seconds = max(0.0, float(hold_seconds))
        self.smooth_alpha = min(1.0, max(0.0, float(smooth_alpha)))
        self.iou_threshold = max(0.0, float(iou_threshold))
        self._tracks = []
        self._next_id = 1

    @staticmethod
    def _to_box_array(box):
        return np.array([box], dtype=np.float32)

    def _match_track(self, det, used_tracks):
        best_idx = None
        best_iou = 0.0
        det_class = int(det.get("class_id", -1))
        det_box = np.array(det["box"], dtype=np.float32)

        for idx, track in enumerate(self._tracks):
            if idx in used_tracks:
                continue
            if int(track.get("class_id", -2)) != det_class:
                continue
            iou = float(_box_iou(det_box, self._to_box_array(track["box"]))[0])
            if iou > best_iou:
                best_iou = iou
                best_idx = idx

        if best_idx is None or best_iou < self.iou_threshold:
            return None
        return best_idx

    def update(self, detections, now=None):
        if not self.enabled:
            return detections

        now = time.time() if now is None else float(now)
        used_tracks = set()

        for det in sorted(detections, key=lambda item: float(item["score"]), reverse=True):
            match_idx = self._match_track(det, used_tracks)
            det_box = np.array(det["box"], dtype=np.float32)
            det_score = float(det["score"])

            if match_idx is None:
                track = dict(det)
                track["track_id"] = self._next_id
                self._next_id += 1
                track["box"] = det_box
                track["score"] = det_score
                track["last_seen_t"] = now
                track["last_update_t"] = now
                self._tracks.append(track)
                used_tracks.add(len(self._tracks) - 1)
                continue

            track = self._tracks[match_idx]
            old_box = np.array(track["box"], dtype=np.float32)
            alpha = self.smooth_alpha
            track["box"] = old_box * (1.0 - alpha) + det_box * alpha
            track["score"] = max(det_score, float(track.get("score", det_score)) * 0.85)
            track["label"] = det["label"]
            track["class_id"] = int(det["class_id"])
            track["last_seen_t"] = now
            track["last_update_t"] = now
            used_tracks.add(match_idx)

        alive = []
        output = []
        for track in self._tracks:
            age = now - float(track.get("last_seen_t", now))
            if age > self.hold_seconds:
                continue

            shown = dict(track)
            box = np.array(track["box"], dtype=np.float32)
            shown["box"] = tuple(int(round(float(v))) for v in box)
            shown["held"] = age > 1e-3
            shown["hold_age"] = round(max(0.0, age), 3)
            shown["track_id"] = int(track.get("track_id", 0))
            output.append(shown)
            alive.append(track)

        self._tracks = alive
        output.sort(key=lambda item: float(item["score"]), reverse=True)
        return output


def draw_detections(frame, detections, fid, fps, threshold=0.50):
    out = frame.copy()
    for det in detections:
        left, top, right, bottom = det["box"]
        label = det["label"]
        score = det["score"]
        cv2.rectangle(out, (left, top), (right, bottom), (0, 255, 0), 2)
        cx = int(round((left + right) / 2.0))
        cy = int(round((top + bottom) / 2.0))
        cv2.circle(out, (cx, cy), 4, (0, 0, 255), -1)
        cv2.putText(
            out,
            f"{label} {score:.2f}",
            (left, max(20, top - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    cv2.putText(
        out,
        f"fid={fid} fps={fps:.1f} dets={len(detections)} score>{float(threshold):.2f}",
        (10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )
    return out


class PreviewServer:
    def __init__(self, port=9000, quality=70, npu_core=None):
        self.port = int(port)
        self.quality = int(quality)
        self.npu_core = npu_core
        self._lock = threading.Lock()
        self._jpeg = None
        self._result = {
            "fid": 0,
            "fps": 0.0,
            "detections": [],
            "npu": read_npu_status(self.npu_core),
        }
        self._server = None
        self._thread = None

    def update(self, frame, fid=0, fps=0.0, detections=None, npu=None):
        ok, data = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.quality]
        )
        if ok:
            with self._lock:
                self._jpeg = data.tobytes()
                self._result = {
                    "fid": int(fid),
                    "fps": float(fps),
                    "detections": detections or [],
                    "npu": npu or read_npu_status(self.npu_core),
                }

    def start(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    body = (
                        b"<html><head><meta charset='utf-8'><title>new model</title>"
                        b"<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif}"
                        b"header{padding:10px 14px;background:#1b1f24;position:sticky;top:0;z-index:2}"
                        b".pill{display:inline-block;margin-left:14px;padding:3px 9px;border-radius:999px;background:#26313d;color:#8ee99b}"
                        b"img{width:100vw;height:auto;display:block}</style></head>"
                        b"<body><header>new_model result"
                        b"<span class='pill' id='npu'>NPU: --</span>"
                        b"<span class='pill' id='fps'>FPS: --</span>"
                        b"<span class='pill' id='dets'>DETS: --</span>"
                        b"</header><img src='/stream.mjpg'>"
                        b"<script>"
                        b"async function tick(){try{const r=await fetch('/detections.json',{cache:'no-store'});"
                        b"const j=await r.json();document.getElementById('npu').textContent=(j.npu&&j.npu.text)||'NPU: --';"
                        b"document.getElementById('fps').textContent='FPS: '+Number(j.fps||0).toFixed(1);"
                        b"document.getElementById('dets').textContent='DETS: '+((j.detections||[]).length);"
                        b"}catch(e){}}setInterval(tick,500);tick();"
                        b"</script></body></html>"
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/detections.json":
                    with parent._lock:
                        payload = dict(parent._result)
                    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path != "/stream.mjpg":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header(
                    "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                )
                self.end_headers()
                while True:
                    with parent._lock:
                        jpeg = parent._jpeg
                    if jpeg is None:
                        time.sleep(0.05)
                        continue
                    try:
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n\r\n")
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                        time.sleep(0.03)
                    except Exception:
                        break

        self._server = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def get_lan_ip():
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except Exception:
        return "127.0.0.1"


def parse_args():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Run PP-YOLOE RKNN model on shm_ar_video frames."
    )
    parser.add_argument(
        "--model",
        default=str(here / "model1_rk3588_i8_preprocess255.rknn"),
        help="RKNN model path",
    )
    parser.add_argument("--labels", default=str(here / "coco.names"))
    parser.add_argument("--threshold", type=float, default=0.32)
    parser.add_argument("--img-size", type=int, default=320)
    parser.add_argument("--core", type=int, default=0, help="0/1/2/-1(all cores)/other(auto)")
    parser.add_argument("--tpes", type=int, default=1, help="RKNN runtime count; keep 1 by default to avoid NPU submit failures.")
    parser.add_argument("--shm-name", default=SHM_NAME)
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--web-port", type=int, default=6001)
    parser.add_argument("--web-quality", type=int, default=70)
    parser.add_argument("--print-every", type=int, default=0)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--nms-threshold", type=float, default=0.45)
    parser.add_argument("--max-detections", type=int, default=80)
    parser.add_argument("--track-enabled", type=int, default=0)
    parser.add_argument("--track-hold-seconds", type=float, default=0.25)
    parser.add_argument("--track-smooth-alpha", type=float, default=0.40)
    parser.add_argument("--track-iou-threshold", type=float, default=0.25)
    parser.add_argument(
        "--rknn-lite-path",
        default=str(here / "rknnlite232"),
        help="Optional local rknn-toolkit-lite2 path. Use 2.3.2 for this model.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"model not found: {model_path}")

    labels = load_labels(args.labels)
    source = SharedMemoryFrameSource(args.shm_name)
    detector = RKNNDetector(
        model_path=model_path,
        labels=labels,
        threshold=args.threshold,
        core=args.core,
        img_size=args.img_size,
        rknn_lite_path=args.rknn_lite_path,
        nms_threshold=args.nms_threshold,
        max_detections=args.max_detections,
        tpes=args.tpes,
    )
    shown_core = -1 if args.tpes > 1 else args.core
    server = PreviewServer(port=args.web_port, quality=args.web_quality, npu_core=shown_core)
    tracker = DetectionTracker(
        enabled=args.track_enabled,
        hold_seconds=args.track_hold_seconds,
        smooth_alpha=args.track_smooth_alpha,
        iou_threshold=args.track_iou_threshold,
    )
    server.start()
    print(f"打开网站: http://{get_lan_ip()}:{args.web_port}/", flush=True)
    if args.verbose:
        print(
            f"model={model_path} threshold={args.threshold:.2f} labels={labels} tpes={args.tpes}",
            flush=True,
        )

    last_t = time.time()
    fps = 0.0
    frame_count = 0
    try:
        while True:
            try:
                fid, frame = source.read()
            except FileNotFoundError:
                if args.verbose:
                    print(f"waiting for shared memory: {args.shm_name}", flush=True)
                time.sleep(1.0)
                continue

            raw_detections = detector.detect(frame)
            now = time.time()
            detections = tracker.update(raw_detections, now=now)
            npu = read_npu_status(shown_core)
            dt = max(1e-6, now - last_t)
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt
            last_t = now
            frame_count += 1

            overlay = draw_detections(
                frame,
                detections,
                fid=fid,
                fps=fps,
                threshold=args.threshold,
            )
            server.update(
                overlay,
                fid=fid,
                fps=fps,
                detections=detections,
                npu=npu,
            )

            if not args.no_window:
                cv2.imshow("new_model_shm_detector", overlay)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break

            if args.print_every > 0 and frame_count % args.print_every == 0:
                brief = [
                    f"{d['label']}:{d['score']:.2f}:{d['box']}" for d in detections
                ]
                print(f"fid={fid} fps={fps:.1f} detections={brief}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        detector.release()
        source.close()
        server.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
