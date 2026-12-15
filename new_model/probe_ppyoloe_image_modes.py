#!/usr/bin/env python3
import argparse
from pathlib import Path

import cv2
import numpy as np
from rknnlite.api import RKNNLite

import new_model_shm_detector as det


def sigmoid(x):
    x = np.clip(x.astype(np.float32), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x):
    x = x.astype(np.float32)
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.maximum(np.sum(e, axis=1, keepdims=True), 1e-9)


def decode_raw(outputs, img_shape, img_size, score_mode, threshold, nms_threshold, max_det):
    boxes_all = []
    cls_all = []
    for i in range(3):
        cls_tensor = np.asarray(outputs[2 * i]).astype(np.float32)
        box_tensor = np.asarray(outputs[2 * i + 1]).astype(np.float32)
        boxes_all.append(det.box_process(box_tensor, img_size))
        cls_all.append(cls_tensor)

    boxes = np.concatenate([det.sp_flatten(x) for x in boxes_all])
    cls = np.concatenate([det.sp_flatten(x) for x in cls_all])

    if score_mode == "sigmoid":
        cls = sigmoid(cls)
    elif score_mode == "softmax":
        cls = softmax(cls)
    elif score_mode == "raw":
        pass
    else:
        raise ValueError(score_mode)

    cls_max = np.max(cls, axis=1)
    all_classes = np.argmax(cls, axis=1).astype(np.int32)
    keep = cls_max >= float(threshold)
    boxes = boxes[keep]
    classes = all_classes[keep]
    scores = cls_max[keep]
    boxes = det.scale_boxes_to_original(boxes, img_shape, img_size)

    detections = []
    labels = det.load_labels("coco.names")
    for box, cls_id, score in zip(boxes, classes, scores):
        label = labels[int(cls_id)] if int(cls_id) < len(labels) else f"class_{int(cls_id)}"
        detections.append(
            {
                "label": label,
                "class_id": int(cls_id),
                "score": float(score),
                "box": tuple(int(round(float(v))) for v in box),
            }
        )
    return det.nms_detections(detections, nms_threshold, max_det), cls_max, all_classes


def make_input(image_bgr, variant, img_size):
    data_type = None
    data_format = None
    if variant == "rgb_nchw_uint8":
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, img_size)
        return np.expand_dims(image.transpose(2, 0, 1), 0), data_type, data_format
    if variant == "rgb_nchw_uint8_typed":
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, img_size)
        return np.expand_dims(image.transpose(2, 0, 1), 0), ["uint8"], ["nchw"]
    if variant == "bgr_nchw_uint8_typed":
        image = cv2.resize(image_bgr, img_size)
        return np.expand_dims(image.transpose(2, 0, 1), 0), ["uint8"], ["nchw"]
    if variant == "bgr_nchw_uint8":
        image = cv2.resize(image_bgr, img_size)
        return np.expand_dims(image.transpose(2, 0, 1), 0), data_type, data_format
    if variant == "rgb_uint8_01":
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, img_size)
        image = (image.astype(np.float32) / 255.0).astype(np.uint8)
        return np.expand_dims(image, 0), data_type, data_format
    if variant == "bgr_uint8_01":
        image = cv2.resize(image_bgr, img_size)
        image = (image.astype(np.float32) / 255.0).astype(np.uint8)
        return np.expand_dims(image, 0), data_type, data_format
    if variant == "rgb_float01_typed":
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, img_size).astype(np.float32) / 255.0
        return np.expand_dims(image, 0), ["float32"], ["nhwc"]
    if variant == "rgb_float01_pass":
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, img_size).astype(np.float32) / 255.0
        return np.expand_dims(image, 0), ["float32"], ["nhwc"]
    if variant == "rgb_nchw_float01_typed":
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, img_size).astype(np.float32) / 255.0
        return np.expand_dims(image.transpose(2, 0, 1), 0), ["float32"], ["nchw"]
    if variant == "rgb_uint8":
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, img_size)
        return np.expand_dims(image, 0), data_type, data_format
    if variant == "bgr_uint8":
        image = cv2.resize(image_bgr, img_size)
        return np.expand_dims(image, 0), data_type, data_format
    if variant == "rgb_float01":
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, img_size).astype(np.float32) / 255.0
        return np.expand_dims(image, 0), data_type, data_format
    raise ValueError(variant)


def run_once(rknn, image_bgr, variant, img_size, threshold, nms_threshold, max_det):
    inp, data_type, data_format = make_input(image_bgr, variant, img_size)
    kwargs = {}
    if data_type is not None:
        kwargs["data_type"] = data_type
    if data_format is not None:
        kwargs["data_format"] = data_format
    if variant.endswith("_pass"):
        kwargs["inputs_pass_through"] = [1]
    outputs = rknn.inference(inputs=[inp], **kwargs)
    if outputs is None:
        print(f"\n=== input={variant} dtype={inp.dtype} range=({float(inp.min()):.4g},{float(inp.max()):.4g}) FAILED ===")
        return
    print(f"\n=== input={variant} dtype={inp.dtype} range=({float(inp.min()):.4g},{float(inp.max()):.4g}) ===")
    for i, out in enumerate(outputs):
        arr = np.asarray(out)
        print(
            f"out{i}: shape={arr.shape} min={float(np.nanmin(arr)):.4g} "
            f"max={float(np.nanmax(arr)):.4g} mean={float(np.nanmean(arr)):.4g}"
        )

    for mode in ("raw", "sigmoid", "softmax"):
        detections, cls_max, classes = decode_raw(
            outputs,
            image_bgr.shape[:2],
            img_size,
            mode,
            threshold,
            nms_threshold,
            max_det,
        )
        p = np.percentile(cls_max, [50, 90, 95, 99, 99.9])
        uniq, cnt = np.unique(classes[cls_max >= threshold], return_counts=True)
        cls_hist = ", ".join(f"{int(u)}:{int(c)}" for u, c in zip(uniq[:12], cnt[:12]))
        print(
            f"mode={mode:<7} pre_keep={(cls_max >= threshold).sum():4d} "
            f"nms={len(detections):3d} p50/90/95/99/99.9="
            f"{p[0]:.3f}/{p[1]:.3f}/{p[2]:.3f}/{p[3]:.3f}/{p[4]:.3f} classes={cls_hist}"
        )
        print("  top:", [(d["label"], round(d["score"], 3), d["box"]) for d in detections[:8]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="test_capture.png")
    ap.add_argument("--model", default="ppyoloe_320_raw_head_deploy_rk3588_i8_toolkit2_2.1.0.rknn")
    ap.add_argument("--threshold", type=float, default=0.55)
    ap.add_argument("--nms-threshold", type=float, default=0.45)
    ap.add_argument("--max-det", type=int, default=30)
    ap.add_argument("--img-size", type=int, default=320)
    args = ap.parse_args()

    image_bgr = cv2.imread(str(Path(args.image)))
    if image_bgr is None:
        raise FileNotFoundError(args.image)
    img_size = (args.img_size, args.img_size)

    rknn = RKNNLite()
    print("load", rknn.load_rknn(args.model))
    print("init", rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0))
    try:
        for variant in (
            "rgb_uint8",
            "bgr_uint8",
            "rgb_nchw_uint8",
            "bgr_nchw_uint8",
            "rgb_nchw_uint8_typed",
            "bgr_nchw_uint8_typed",
            "rgb_uint8_01",
            "bgr_uint8_01",
            "rgb_float01_typed",
            "rgb_float01_pass",
            "rgb_nchw_float01_typed",
            "rgb_float01",
        ):
            run_once(rknn, image_bgr, variant, img_size, args.threshold, args.nms_threshold, args.max_det)
    finally:
        rknn.release()


if __name__ == "__main__":
    main()
