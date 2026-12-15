#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run RKNN PP-OCRv3 on shared-memory frames, then call Wenxin only when OCR has text.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import time


ROOT_DIR = Path("/home/orangepi/Desktop/417work/Give-YT-OCR")
OCR_SCRIPT = ROOT_DIR / "ppocr3_rknn_shm_ocr.py"
WENXIN_SCRIPT = ROOT_DIR / "wenxin_api_example.py"
MODEL_DIR = ROOT_DIR / "models"

OCR_STRIDE_DEFAULT = 5
OCR_RKNN_CORE_DEFAULT = 0
WENXIN_CALL_INTERVAL_SECONDS_DEFAULT = 1.5
WENXIN_MODEL_DEFAULT = "ernie-3.5-8k"
WENXIN_TIMEOUT_SECONDS_DEFAULT = 30.0


def import_module_from_path(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args():
    parser = argparse.ArgumentParser(description="Shared-memory RKNN OCR + Wenxin direction main.")
    parser.add_argument("--shm-name", default="")
    parser.add_argument("--stride", type=int, default=OCR_STRIDE_DEFAULT)
    parser.add_argument("--core", type=int, default=OCR_RKNN_CORE_DEFAULT)
    parser.add_argument(
        "--wenxin-interval",
        type=float,
        default=WENXIN_CALL_INTERVAL_SECONDS_DEFAULT,
        help="minimum seconds between Wenxin calls when OCR has text",
    )
    parser.add_argument("--wenxin-model", default=WENXIN_MODEL_DEFAULT)
    parser.add_argument("--wenxin-timeout", type=float, default=WENXIN_TIMEOUT_SECONDS_DEFAULT)
    parser.add_argument("--same-text-skip", type=int, choices=(0, 1), default=1)
    parser.add_argument("--fps-interval", type=float, default=1.0)
    return parser.parse_args()


def make_ocr_args(args):
    return SimpleNamespace(
        model_dir=str(MODEL_DIR),
        det_model="",
        rec_model="",
        cls_model="",
        dict=str(MODEL_DIR / "ppocr_keys_v1.txt"),
        core=int(args.core),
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


def main():
    args = parse_args()
    args.stride = max(1, int(args.stride))
    wenxin_interval = max(0.0, float(args.wenxin_interval))
    fps_interval = max(0.2, float(args.fps_interval))

    ocr_module = import_module_from_path("ppocr3_rknn_shm_ocr_runtime", OCR_SCRIPT)
    wenxin = import_module_from_path("wenxin_api_example_runtime", WENXIN_SCRIPT)

    shm_name = args.shm_name or ocr_module.SHM_NAME
    ocr = ocr_module.PPOCRv3Rknn(make_ocr_args(args))

    last_fid = 0
    frame_count = 0
    ocr_count = 0
    llm_count = 0
    fps_last_t = time.time()
    fps_last_fid = 0
    last_wenxin_t = 0.0