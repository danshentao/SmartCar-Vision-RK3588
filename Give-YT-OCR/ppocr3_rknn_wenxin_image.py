#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单张图片路牌方向判断：
1. 读取一张图片；
2. 使用 Give-YT-OCR 目录下现有的 PP-OCRv3 RKNN 模型在 NPU 上做 OCR；
3. 把 OCR 文字发给文心大模型，让它判断应该走左边还是右边。

默认图片路径会指向本目录下的 sample_board.png，方便直接测试。
实际使用时可以用两种方式换图片：
    python3 ppocr3_rknn_wenxin_image.py /path/to/image.png
    python3 ppocr3_rknn_wenxin_image.py --image /path/to/image.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2

from ppocr3_rknn_shm_ocr import DEFAULT_DICT_PATH, DEFAULT_MODEL_DIR, PPOCRv3Rknn
from wenxin_api_example import judge_direction_from_ocr_text


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGE = ROOT_DIR / "sample_board.png"


def parse_roi(text: str):
    """把命令行里的 x1,y1,x2,y2 转成裁剪框；为空就不裁剪。"""
    text = str(text or "").strip()
    if not text:
        return None
    parts = [int(float(item)) for item in text.replace("，", ",").split(",")]
    if len(parts) != 4:
        raise ValueError("--roi must be x1,y1,x2,y2")
    x1, y1, x2, y2 = parts
    if x2 <= x1 or y2 <= y1:
        raise ValueError("--roi needs x2>x1 and y2>y1")
    return x1, y1, x2, y2


def crop_image(image, roi):
    """按 ROI 裁剪路牌区域，路牌太小时可以提高 OCR 成功率。"""
    if roi is None:
        return image
    height, width = image.shape[:2]
    x1, y1, x2, y2 = roi
    x1 = max(0, min(width - 1, x1))
    x2 = max(0, min(width, x2))
    y1 = max(0, min(height - 1, y1))
    y2 = max(0, min(height, y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"ROI outside image: roi={roi} image={width}x{height}")
    return image[y1:y2, x1:x2].copy()


def resize_for_small_text(image, scale: float):
    """把小路牌区域先放大再送 OCR，避免文字只有几像素高导致识别错字。"""
    scale = max(1.0, float(scale))
    if scale <= 1.001:
        return image
    return cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC,
    )


def build_ocr_args(args):
    """构造 PPOCRv3Rknn 需要的参数对象，模型会通过 RKNNLite 在 NPU 上运行。"""
    model_dir = Path(args.model_dir)
    return SimpleNamespace(
        model_dir=str(model_dir),
        det_model=args.det_model or str(model_dir / "det.rknn"),
        rec_model=args.rec_model or str(model_dir / "rec.rknn"),
        cls_model=args.cls_model or str(model_dir / "cls.rknn"),
        dict=args.dict,
        core=args.core,
        det_width=args.det_width,
        det_height=args.det_height,
        rec_width=args.rec_width,
        rec_height=args.rec_height,
        cls_width=args.cls_width,
        cls_height=args.cls_height,
        det_thresh=args.det_thresh,
        box_thresh=args.box_thresh,
        unclip_ratio=args.unclip_ratio,
        min_box_size=args.min_box_size,
        rec_score_thresh=args.rec_score_thresh,
        cls_thresh=args.cls_thresh,
        input_type=args.input_type,
        save_crops=args.save_crops,
    )


def merge_ocr_text(results):
    """把多行 OCR 结果按检测框从上到下、从左到右拼成一句话。"""
    ordered = sorted(
        results,
        key=lambda item: (
            min(point[1] for point in item.get("box", [[0, 0]])),
            min(point[0] for point in item.get("box", [[0, 0]])),
        ),
    )
    return " ".join(str(item.get("text", "")).strip() for item in ordered if item.get("text"))


def normalize_road_sign_text(text: str):
    """
    路牌文字很小，OCR 常把“道”识别成“谢/首/迫”，把“闭”识别成“闲”。
    这里不改变原始 OCR 结果，只额外生成一份更适合给大模型判断的文本。
    """
    raw = str(text or "").strip()
    compact = raw.replace(" ", "")
    if not compact:
        return ""

    # 最关键的方向决策规则：只要能同时看到“左/右”和“封/闭/闲”，就能推断封闭方向。
    closed_like = ("封" in compact) or ("闭" in compact) or ("闲" in compact)
    if "左" in compact and closed_like:
        return "左道封闭"
    if "右" in compact and closed_like:
        return "右道封闭"

    # 一些轻量字符替换，保留通用性，不做过度臆测。
    normalized = compact
    for bad in ("谢", "首", "迫"):
        normalized = normalized.replace(bad, "道")
    normalized = normalized.replace("闲", "闭")
    return normalized


def direction_name(direction):
    if int(direction) == 1:
        return "left"
    if int(direction) == 0:
        return "right"
    return "unknown"


def parse_args():
    parser = argparse.ArgumentParser(description="单图 RKNN OCR + 文心左右方向判断")
    parser.add_argument(
        "image_arg",
        nargs="?",
        default="",
        help="可选：待识别图片路径；写在命令最后时会覆盖 --image",
    )
    parser.add_argument("--image", default=str(DEFAULT_IMAGE), help="待识别图片路径")
    parser.add_argument(
        "--roi",
        default="",
        help="可选裁剪区域 x1,y1,x2,y2；路牌太小时建议只裁剪路牌附近",
    )
    parser.add_argument(
        "--pre-scale",
        type=float,
        default=1.0,
        help="OCR 前先把裁剪区域放大多少倍；小路牌建议 3~6",
    )
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--det-model", default="")
    parser.add_argument("--rec-model", default="")
    parser.add_argument("--cls-model", default="")
    parser.add_argument("--dict", default=str(DEFAULT_DICT_PATH))
    parser.add_argument("--core", type=int, default=0, help="NPU 核心：0/1/2/-1(all)")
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
        help="RKNN 转换时如果已经固化 mean/std，就用 uint8",
    )
    parser.add_argument("--save-crops", default="", help="可选：保存 OCR 裁剪小图的目录")
    parser.add_argument("--wenxin-model", default="ernie-4.5-turbo-128k")
    parser.add_argument("--wenxin-timeout", type=float, default=30.0)
    parser.add_argument(
        "--no-wenxin",
        action="store_true",
        help="只跑 NPU OCR，不调用文心；用于先验证 OCR 是否正常",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # 1) 读入测试图片。OpenCV 读出来就是 BGR，和现有 OCR 代码接口一致。
    image_path_text = args.image_arg or args.image
    image_path = Path(image_path_text).expanduser()
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise FileNotFoundError(f"image not readable: {image_path}")

    # 2) 如果路牌在全图里太小，可以用 --roi 裁出路牌附近再识别。
    roi = parse_roi(args.roi)
    ocr_frame = crop_image(frame, roi)
    ocr_frame = resize_for_small_text(ocr_frame, args.pre_scale)

    print(f"[INFO] image={image_path}", flush=True)
    print(f"[INFO] image_size={frame.shape[1]}x{frame.shape[0]}", flush=True)
    print(f"[INFO] roi={roi or 'FULL'}", flush=True)
    print(f"[INFO] pre_scale={float(args.pre_scale):.2f}", flush=True)
    print(f"[INFO] using RKNN/NPU core={args.core}", flush=True)

    # 3) 加载 det/cls/rec 三个 RKNN 模型，并在 NPU 上前向推理。
    ocr = PPOCRv3Rknn(build_ocr_args(args))
    try:
        results = ocr.ocr(ocr_frame)
    finally:
        ocr.release()

    raw_ocr_text = merge_ocr_text(results)
    ocr_text = normalize_road_sign_text(raw_ocr_text)
    print("[OCR] results:")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"[OCR] raw_text={raw_ocr_text or '<EMPTY>'}", flush=True)
    print(f"[OCR] normalized_text={ocr_text or '<EMPTY>'}", flush=True)

    # 4) OCR 没有有效文字时不浪费 API；有文字才让文心判断左/右。
    if args.no_wenxin or not ocr_text:
        direction = -1
        output = {
            "called_wenxin": False,
            "raw_ocr_text": raw_ocr_text,
            "ocr_text": ocr_text,
            "direction": direction,
            "direction_text": direction_name(direction),
        }
    else:
        output = judge_direction_from_ocr_text(
            ocr_text,
            model=args.wenxin_model,
            timeout=args.wenxin_timeout,
        )
        output["called_wenxin"] = True
        output["raw_ocr_text"] = raw_ocr_text

    print("[RESULT]")
    print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
#0 = right = 走右边 / 向右
#1 = left  = 走左边 / 向左
#-1 = unknown = 无法判断
#换图片方法python3 ppocr3_rknn_wenxin_image.py --image /你的图片路径.png --roi 250,130,400,230 --pre-scale 4
