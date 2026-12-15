#!/usr/bin/env python3
"""PP-YOLOE RKNN runtime helpers for the current 11-class model.

This module intentionally exposes the same small surface as the old
setupUI func.py used by obstacle_recognition.py:
    IMG_SIZE, OBJ_THRESH, CLASSES, post_process(outputs, img_shape)
"""

from __future__ import annotations

import numpy as np


IMG_SIZE = (320, 320)
OBJ_THRESH = 0.32
NMS_THRESH = 0.45
MAX_DETECTIONS = 80

# Useful model classes in the current deployment. Any higher class id is kept
# as class_N by obstacle_recognition and ignored by the main planner.
CLASSES = (
    "car",
    "door",
    "gold",
    "human",
    "light_green",
    "light_red",
    "light_yellow",
    "sign",
    "slow_sign",
)


def scale_boxes_to_original(boxes, img_shape, img_size=IMG_SIZE):
    h, w = img_shape[:2]
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.size == 0:
        return boxes.reshape(0, 4)
    if float(np.nanmax(boxes)) <= 2.0:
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


def box_process(position, img_size=IMG_SIZE):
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
    x = np.clip(np.asarray(x, dtype=np.float32), -60.0, 60.0)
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
    box_confidences = np.asarray(box_confidences, dtype=np.float32).reshape(-1)
    class_probs = normalize_class_scores(class_probs)
    class_max_score = np.max(class_probs, axis=-1)
    classes = np.argmax(class_probs, axis=-1).astype(np.int32)
    scores = class_max_score * box_confidences
    keep = np.where(scores >= float(threshold))
    return boxes[keep], classes[keep], scores[keep]


def post_process_single_output(outputs, img_shape, img_size=IMG_SIZE, threshold=None):
    threshold = OBJ_THRESH if threshold is None else float(threshold)
    pred = np.asarray(outputs[0])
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

    keep = scores >= threshold
    if not np.any(keep):
        return [], [], []

    boxes = scale_boxes_to_original(boxes[keep], img_shape, img_size)
    return boxes, classes[keep], scores[keep]


def post_process_rknn_opt(outputs, img_shape, img_size=IMG_SIZE, threshold=None):
    threshold = OBJ_THRESH if threshold is None else float(threshold)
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

        # Raw deploy head exports cls/box per scale. Detect order from channel
        # counts so the code survives cls-box or box-cls tensor order.
        if second_ch % 4 == 0 and second_ch > first_ch:
            box_tensor, cls_tensor = second, first
        elif first_ch % 4 == 0 and first_ch > second_ch:
            box_tensor, cls_tensor = first, second
        else:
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
        boxes, scores, classes_conf, threshold
    )
    if boxes is None or len(boxes) == 0:
        return [], [], []
    boxes = scale_boxes_to_original(boxes, img_shape, img_size)
    return boxes, classes, scores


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
    box_area = max(0.0, float(box[2] - box[0])) * max(
        0.0, float(box[3] - box[1])
    )
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )
    union = box_area + areas - inter + 1e-6
    return inter / union


def nms_arrays(boxes, classes, scores, iou_threshold=NMS_THRESH, max_detections=MAX_DETECTIONS):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    classes = np.asarray(classes, dtype=np.int32).reshape(-1)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if boxes.size == 0 or classes.size == 0 or scores.size == 0:
        return [], [], []

    kept_indices = []
    for class_id in sorted(set(int(v) for v in classes.tolist())):
        idxs = np.where(classes == class_id)[0]
        idxs = idxs[np.argsort(scores[idxs])[::-1]]
        while idxs.size:
            current = int(idxs[0])
            kept_indices.append(current)
            if idxs.size == 1:
                break
            rest = idxs[1:]
            ious = _box_iou(boxes[current], boxes[rest])
            idxs = rest[ious <= float(iou_threshold)]

    kept_indices = sorted(kept_indices, key=lambda idx: float(scores[idx]), reverse=True)
    max_detections = int(max_detections)
    if max_detections > 0:
        kept_indices = kept_indices[:max_detections]
    if not kept_indices:
        return [], [], []
    idxs = np.asarray(kept_indices, dtype=np.int32)
    return boxes[idxs], classes[idxs], scores[idxs]


def post_process(outputs, img_shape):
    if outputs is None:
        return [], [], []
    if len(outputs) == 1:
        boxes, classes, scores = post_process_single_output(
            outputs, img_shape, IMG_SIZE, OBJ_THRESH
        )
    elif len(outputs) == 6:
        boxes, classes, scores = post_process_rknn_opt(
            outputs, img_shape, IMG_SIZE, OBJ_THRESH
        )
    else:
        return [], [], []
    return nms_arrays(boxes, classes, scores)
