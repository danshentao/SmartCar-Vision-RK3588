#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run PP-OCRv3 RKNN OCR on frames from the 417work shared memory stream.

Default model layout:
    /home/orangepi/Desktop/417work/Give-YT-OCR/models/det.rknn
    /home/orangepi/Desktop/417work/Give-YT-OCR/models/rec.rknn
    /home/orangepi/Desktop/417work/Give-YT-OCR/models/cls.rknn  optional

The script keeps running and samples one frame every 5 shared-memory frames.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import struct
import threading
import time
from multiprocessing import resource_tracker, shared_memory

import cv2
import numpy as np


ROOT_DIR = Path("/home/orangepi/Desktop/417work/Give-YT-OCR")
DEFAULT_MODEL_DIR = ROOT_DIR / "models"
DEFAULT_DICT_PATH = DEFAULT_MODEL_DIR / "ppocr_keys_v1.txt"

SHM_NAME = "shm_ar_video"
SHM_HEADER_SIZE = 16
MAX_FRAME_WIDTH = 4096
MAX_FRAME_HEIGHT = 4096


def parse_args():
    parser = argparse.ArgumentParser(description="PP-OCRv3 RKNN OCR from shared memory.")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--det-model", default="")
    parser.add_argument("--rec-model", default="")
    parser.add_argument("--cls-model", default="")
    parser.add_argument("--dict", default=str(DEFAULT_DICT_PATH))
    parser.add_argument("--shm-name", default="")
    parser.add_argument("--stride", type=int, default=5, help="run OCR every N new frames")
    parser.add_argument("--fps-interval", type=float, default=1.0, help="seconds between FPS prints")
    parser.add_argument("--core", type=int, default=0, help="NPU core: 0/1/2/-1(all)/other(auto)")
    parser.add_argument("--det-width", type=int, default=640)
    parser.add_argument("--det-height", type=int, default=640)
    parser.add_argument("--rec-width", type=int, default=320)
    parser.add_argument("--rec-height", type=int, default=48)
    parser.add_argument("--cls-width", type=int, default=192)
    parser.add_argument("--cls-height", type=int, default=48)
    parser.add_argument("--det-thresh", type=float, default=0.30)
    parser.add_argument("--box-thresh", type=float, default=0.60)
    parser.add_argument("--unclip-ratio", type=float, default=1.60)
    parser.add_argument("--min-box-size", type=float, default=3.0)
    parser.add_argument("--rec-score-thresh", type=float, default=0.0)
    parser.add_argument("--cls-thresh", type=float, default=0.90)
    parser.add_argument(
        "--input-type",
        choices=("uint8", "float32"),
        default="uint8",
        help="use uint8 if mean/std was baked into RKNN conversion",
    )
    parser.add_argument("--save-crops", default="", help="optional directory for debug text crops")
    return parser.parse_args()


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
            "shared-memory frame exceeds buffer: "
            f"{width}x{height} needs {size} bytes, buffer={len(shm.buf)}"
        )

    img_view = np.ndarray(
        (height, width, 3),
        dtype=np.uint8,
        buffer=shm.buf[SHM_HEADER_SIZE : SHM_HEADER_SIZE + size],
    )
    frame = img_view.copy()
    del img_view
    if frame.size == 0:
        raise ValueError(f"empty shared-memory frame: fid={fid} size={width}x{height}")

    # Keep this identical to myproject_python/shm_frame_source.py:
    # the producer writes RGB upside-down; the consumer returns BGR for OpenCV.
    frame = cv2.flip(frame, 0)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    return fid, frame


class SharedMemoryFrameSource:
    def __init__(
        self,
        shm_name=SHM_NAME,
        poll_interval=0.002,
        reconnect_interval=1.0,
        unregister_resource=True,
    ):
        self.shm_name = shm_name
        self.poll_interval = float(poll_interval)
        self.reconnect_interval = float(reconnect_interval)
        self.unregister_resource = bool(unregister_resource)
        self._lock = threading.Lock()
        self._thread = None
        self._running = False
        self._shm = None
        self._latest_fid = 0
        self._latest_frame = None
        self._last_error_print_t = 0.0

    def _print_capture_error(self, exc):
        now = time.time()
        if now - self._last_error_print_t >= 1.0:
            print(f"[WARN] shared-memory frame decode failed: {exc}", flush=True)
            self._last_error_print_t = now

    def _connect(self):
        if self._shm is not None:
            return True
        try:
            self._shm = shared_memory.SharedMemory(name=self.shm_name)
            if self.unregister_resource:
                remove_shm_from_resource_tracker(self.shm_name)
            return True
        except FileNotFoundError:
            self._shm = None
            return False

    def _close(self):
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            self._shm = None

    def _capture_loop(self):
        while self._running:
            if not self._connect():
                time.sleep(self.reconnect_interval)
                continue
            try:
                fid, frame = decode_shared_memory_frame(self._shm)
                with self._lock:
                    if fid != self._latest_fid:
                        self._latest_fid = fid
                        self._latest_frame = frame
                time.sleep(self.poll_interval)
            except (BufferError, FileNotFoundError, struct.error, ValueError, cv2.error) as exc:
                self._print_capture_error(exc)
                self._close()
                time.sleep(self.reconnect_interval)
            except Exception as exc:
                self._print_capture_error(exc)
                self._close()
                time.sleep(self.reconnect_interval)

    def start(self):
        if self._running:
            return True
        connected = self._connect()
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return connected

    def get_frame(self):
        with self._lock:
            if self._latest_frame is None:
                return False, 0, None
            return True, self._latest_fid, self._latest_frame.copy()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self._close()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


def resolve_models(args):
    model_dir = Path(args.model_dir)
    det_model = Path(args.det_model) if args.det_model else model_dir / "det.rknn"
    rec_model = Path(args.rec_model) if args.rec_model else model_dir / "rec.rknn"
    cls_model = Path(args.cls_model) if args.cls_model else model_dir / "cls.rknn"
    return det_model, rec_model, cls_model


def require_file(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"missing {name}: {path}")


def load_charset(path: Path):
    require_file(path, "OCR dictionary")
    chars = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n\r")
            if line:
                chars.append(line)
    return [""] + chars


def core_mask(rknn_lite_cls, core_id):
    if core_id == 0:
        return rknn_lite_cls.NPU_CORE_0
    if core_id == 1:
        return rknn_lite_cls.NPU_CORE_1
    if core_id == 2:
        return rknn_lite_cls.NPU_CORE_2
    if core_id == -1:
        return rknn_lite_cls.NPU_CORE_0_1_2
    return rknn_lite_cls.NPU_CORE_AUTO


class RknnModel:
    def __init__(self, model_path: Path, core_id: int):
        from rknnlite.api import RKNNLite

        self.path = Path(model_path)
        self.rknn = RKNNLite()
        ret = self.rknn.load_rknn(str(self.path))
        if ret != 0:
            raise RuntimeError(f"load_rknn failed for {self.path}, code={ret}")
        ret = self.rknn.init_runtime(core_mask=core_mask(RKNNLite, core_id))
        if ret != 0:
            raise RuntimeError(f"init_runtime failed for {self.path}, code={ret}")

    def inference(self, image):
        return self.rknn.inference(inputs=[image])

    def release(self):
        if self.rknn is not None:
            self.rknn.release()
            self.rknn = None


def preprocess_fixed_bgr(frame_bgr, width, height, input_type):
    resized = cv2.resize(frame_bgr, (int(width), int(height)), interpolation=cv2.INTER_LINEAR)
    image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    if input_type == "float32":
        image = image.astype(np.float32) / 255.0
        image = (image - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )
    image = np.expand_dims(image, 0)
    return image


def normalize_det_map(output):
    pred = np.array(output)
    pred = np.squeeze(pred)
    if pred.ndim == 3:
        if pred.shape[0] == 1:
            pred = pred[0]
        elif pred.shape[-1] == 1:
            pred = pred[..., 0]
        else:
            pred = pred[0]
    if pred.ndim != 2:
        raise RuntimeError(f"unsupported det output shape: {np.array(output).shape}")
    return pred.astype(np.float32)


def order_points_clockwise(points):
    pts = np.array(points, dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]
    ordered[2] = pts[np.argmax(s)]
    ordered[1] = pts[np.argmin(diff)]
    ordered[3] = pts[np.argmax(diff)]
    return ordered


def expand_box(points, ratio):
    pts = np.array(points, dtype=np.float32)
    center = pts.mean(axis=0, keepdims=True)
    return center + (pts - center) * float(ratio)


def box_score_fast(pred, box):
    h, w = pred.shape[:2]
    box = np.array(box, dtype=np.int32)
    xmin = max(0, min(w - 1, int(np.floor(box[:, 0].min()))))
    xmax = max(0, min(w - 1, int(np.ceil(box[:, 0].max()))))
    ymin = max(0, min(h - 1, int(np.floor(box[:, 1].min()))))
    ymax = max(0, min(h - 1, int(np.ceil(box[:, 1].max()))))
    if xmax <= xmin or ymax <= ymin:
        return 0.0
    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    shifted = box.copy()
    shifted[:, 0] -= xmin
    shifted[:, 1] -= ymin
    cv2.fillPoly(mask, [shifted], 1)
    values = pred[ymin : ymax + 1, xmin : xmax + 1]
    if np.count_nonzero(mask) == 0:
        return 0.0
    return float(cv2.mean(values, mask)[0])


def detect_text_boxes(det_output, src_shape, det_shape, det_thresh, box_thresh, unclip_ratio, min_box_size):
    pred = normalize_det_map(det_output)
    bitmap = (pred > float(det_thresh)).astype(np.uint8) * 255
    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    src_h, src_w = src_shape[:2]
    det_h, det_w = det_shape
    scale_x = float(src_w) / float(det_w)
    scale_y = float(src_h) / float(det_h)

    boxes = []
    for contour in contours:
        if contour.shape[0] < 3:
            continue
        rect = cv2.minAreaRect(contour)
        points = cv2.boxPoints(rect)
        side_w, side_h = rect[1]
        if min(side_w, side_h) < float(min_box_size):
            continue
        score = box_score_fast(pred, points)
        if score < float(box_thresh):
            continue
        points = order_points_clockwise(expand_box(points, unclip_ratio))
        points[:, 0] = np.clip(points[:, 0] * scale_x, 0, src_w - 1)
        points[:, 1] = np.clip(points[:, 1] * scale_y, 0, src_h - 1)
        boxes.append((points, score))

    boxes.sort(key=lambda item: (float(item[0][:, 1].mean()), float(item[0][:, 0].mean())))
    return boxes


def get_rotate_crop_image(img, points):
    pts = order_points_clockwise(points)
    width = int(
        max(
            np.linalg.norm(pts[0] - pts[1]),
            np.linalg.norm(pts[2] - pts[3]),
        )
    )
    height = int(
        max(
            np.linalg.norm(pts[0] - pts[3]),
            np.linalg.norm(pts[1] - pts[2]),
        )
    )
    width = max(1, width)
    height = max(1, height)
    dst = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(pts.astype(np.float32), dst)
    crop = cv2.warpPerspective(img, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
    if crop.shape[0] > crop.shape[1] * 1.5:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    return crop


def resize_text_image(crop_bgr, width, height, input_type):
    h, w = crop_bgr.shape[:2]
    ratio = w / float(max(1, h))
    resized_w = min(int(math.ceil(height * ratio)), int(width))
    resized_w = max(1, resized_w)
    resized = cv2.resize(crop_bgr, (resized_w, int(height)), interpolation=cv2.INTER_LINEAR)
    padded = np.zeros((int(height), int(width), 3), dtype=np.uint8)
    padded[:, :resized_w, :] = resized
    return preprocess_fixed_bgr(padded, width, height, input_type)


def softmax(x):
    x = x.astype(np.float32)
    x = x - np.max(x, axis=-1, keepdims=True)
    exp = np.exp(x)
    return exp / np.maximum(np.sum(exp, axis=-1, keepdims=True), 1e-12)


def decode_ctc(rec_output, charset):
    pred = np.squeeze(np.array(rec_output))
    if pred.ndim != 2:
        raise RuntimeError(f"unsupported rec output shape: {np.array(rec_output).shape}")
    num_classes = len(charset)
    if pred.shape[0] == num_classes and pred.shape[1] != num_classes:
        pred = pred.T
    probs = softmax(pred)
    indices = np.argmax(probs, axis=1)
    scores = np.max(probs, axis=1)

    chars = []
    confs = []
    prev = -1
    for idx, score in zip(indices, scores):
        idx = int(idx)
        if idx != 0 and idx != prev and idx < len(charset):
            chars.append(charset[idx])
            confs.append(float(score))
        prev = idx
    text = "".join(chars)
    confidence = float(np.mean(confs)) if confs else 0.0
    return text, confidence


def maybe_rotate_by_classifier(cls_model, crop_bgr, args):
    if cls_model is None:
        return crop_bgr
    cls_input = resize_text_image(crop_bgr, args.cls_width, args.cls_height, args.input_type)
    output = np.squeeze(np.array(cls_model.inference(cls_input)[0]))
    if output.ndim != 1 or output.size < 2:
        return crop_bgr
    probs = softmax(output)
    label = int(np.argmax(probs))
    if label == 1 and float(probs[label]) >= float(args.cls_thresh):
        return cv2.rotate(crop_bgr, cv2.ROTATE_180)
    return crop_bgr


class PPOCRv3Rknn:
    def __init__(self, args):
        det_path, rec_path, cls_path = resolve_models(args)
        require_file(det_path, "det RKNN model")
        require_file(rec_path, "rec RKNN model")
        self.det_model = RknnModel(det_path, args.core)
        self.rec_model = RknnModel(rec_path, args.core)
        self.cls_model = RknnModel(cls_path, args.core) if cls_path.exists() else None
        self.charset = load_charset(Path(args.dict))
        self.args = args
        print(f"[INFO] det={det_path}", flush=True)
        print(f"[INFO] rec={rec_path}", flush=True)
        print(f"[INFO] cls={cls_path if cls_path.exists() else 'OFF'}", flush=True)

    def ocr(self, frame_bgr):
        det_input = preprocess_fixed_bgr(
            frame_bgr, self.args.det_width, self.args.det_height, self.args.input_type
        )
        det_output = self.det_model.inference(det_input)[0]
        boxes = detect_text_boxes(
            det_output,
            frame_bgr.shape,
            (self.args.det_height, self.args.det_width),
            self.args.det_thresh,
            self.args.box_thresh,
            self.args.unclip_ratio,
            self.args.min_box_size,
        )

        results = []
        save_dir = Path(self.args.save_crops) if self.args.save_crops else None
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)

        for idx, (box, det_score) in enumerate(boxes):
            crop = get_rotate_crop_image(frame_bgr, box)
            crop = maybe_rotate_by_classifier(self.cls_model, crop, self.args)
            if save_dir is not None:
                cv2.imwrite(str(save_dir / f"crop_{idx:03d}.jpg"), crop)
            rec_input = resize_text_image(
                crop, self.args.rec_width, self.args.rec_height, self.args.input_type
            )
            rec_output = self.rec_model.inference(rec_input)[0]
            text, rec_score = decode_ctc(rec_output, self.charset)
            if text and rec_score >= float(self.args.rec_score_thresh):
                results.append(
                    {
                        "text": text,
                        "rec_score": rec_score,
                        "det_score": float(det_score),
                        "box": box.astype(int).tolist(),
                    }
                )
        return results

    def release(self):
        self.det_model.release()
        self.rec_model.release()
        if self.cls_model is not None:
            self.cls_model.release()


def main():
    args = parse_args()

    args.stride = max(1, int(args.stride))
    shm_name = args.shm_name or SHM_NAME

    ocr = PPOCRv3Rknn(args)
    last_fid = 0
    new_frame_count = 0
    last_wait_print_t = 0.0
    fps_interval = max(0.2, float(args.fps_interval))
    fps_last_t = time.time()
    fps_last_fid = 0
    fps_seen_frames = 0
    fps_ocr_frames = 0

    print(f"[INFO] shared_memory={shm_name}", flush=True)
    print(f"[INFO] stride={args.stride}", flush=True)
    print(f"[INFO] fps_interval={fps_interval:.2f}s", flush=True)

    try:
        with SharedMemoryFrameSource(shm_name=shm_name) as source:
            while True:
                ok, fid, frame = source.get_frame()
                if not ok or frame is None or fid == last_fid:
                    now = time.time()
                    if now - last_wait_print_t >= 2.0:
                        print(f"[WAIT] ok={ok} fid={fid} last_fid={last_fid}", flush=True)
                        last_wait_print_t = now
                    time.sleep(0.01)
                    continue

                last_fid = fid
                new_frame_count += 1
                if fps_last_fid == 0:
                    fps_last_fid = fid
                    fps_last_t = time.time()
                fps_seen_frames += 1
                if new_frame_count % args.stride != 0:
                    now = time.time()
                    if now - fps_last_t >= fps_interval:
                        elapsed = max(now - fps_last_t, 1e-6)
                        fid_delta = max(0, int(fid) - int(fps_last_fid))
                        print(
                            f"[FPS] shm={fid_delta / elapsed:.1f} "
                            f"seen={fps_seen_frames / elapsed:.1f} "
                            f"ocr={fps_ocr_frames / elapsed:.1f} "
                            f"stride={args.stride} fid={fid}",
                            flush=True,
                        )
                        fps_last_t = now
                        fps_last_fid = fid
                        fps_seen_frames = 0
                        fps_ocr_frames = 0
                    continue

                start = time.time()
                try:
                    results = ocr.ocr(frame)
                    fps_ocr_frames += 1
                    elapsed_ms = int((time.time() - start) * 1000)
                    text = "".join(item["text"] for item in results)
                    print(
                        f"[OCR] fid={fid} boxes={len(results)} elapsed={elapsed_ms}ms text={text!r}",
                        flush=True,
                    )
                    for item in results:
                        print(
                            f"  text={item['text']!r} rec={item['rec_score']:.3f} "
                            f"det={item['det_score']:.3f} box={item['box']}",
                            flush=True,
                        )
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    print(f"[OCR ERROR] fid={fid} {exc}", flush=True)

                now = time.time()
                if now - fps_last_t >= fps_interval:
                    elapsed = max(now - fps_last_t, 1e-6)
                    fid_delta = max(0, int(fid) - int(fps_last_fid))
                    print(
                        f"[FPS] shm={fid_delta / elapsed:.1f} "
                        f"seen={fps_seen_frames / elapsed:.1f} "
                        f"ocr={fps_ocr_frames / elapsed:.1f} "
                        f"stride={args.stride} fid={fid}",
                        flush=True,
                    )
                    fps_last_t = now
                    fps_last_fid = fid
                    fps_seen_frames = 0
                    fps_ocr_frames = 0
    except KeyboardInterrupt:
        print("[INFO] stopped", flush=True)
    finally:
        ocr.release()


if __name__ == "__main__":
    main()
