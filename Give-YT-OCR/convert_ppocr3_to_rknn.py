#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert the local PP-OCRv3 PaddleOCR ONNX exports to RKNN models for RK3588.

This script expects:
    models/det.onnx
    models/rec.onnx
    models/cls.onnx  optional

It writes:
    models/det.rknn
    models/rec.rknn
    models/cls.rknn  optional
"""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
PKG_DIR = ROOT / "rknn_convert_pkgs"
MODEL_DIR = ROOT / "models"


def add_local_packages():
    if str(PKG_DIR) not in sys.path:
        sys.path.insert(0, str(PKG_DIR))


def require_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)


def convert_one(name, input_size, mean_values, std_values):
    from rknn.api import RKNN

    onnx_path = MODEL_DIR / f"{name}.onnx"
    rknn_path = MODEL_DIR / f"{name}.rknn"
    require_file(onnx_path)

    print(f"[RKNN] converting {onnx_path} -> {rknn_path}", flush=True)
    rknn = RKNN(verbose=False)
    try:
        ret = rknn.config(
            target_platform="rk3588",
            mean_values=[mean_values],
            std_values=[std_values],
            optimization_level=3,
        )
        if ret != 0:
            raise RuntimeError(f"{name}: rknn.config failed, ret={ret}")

        ret = rknn.load_onnx(
            model=str(onnx_path),
            inputs=["x"],
            input_size_list=[input_size],
        )
        if ret != 0:
            raise RuntimeError(f"{name}: rknn.load_onnx failed, ret={ret}")

        ret = rknn.build(do_quantization=False)
        if ret != 0:
            raise RuntimeError(f"{name}: rknn.build failed, ret={ret}")

        ret = rknn.export_rknn(str(rknn_path))
        if ret != 0:
            raise RuntimeError(f"{name}: rknn.export_rknn failed, ret={ret}")
    finally:
        rknn.release()

    print(f"[RKNN] done {rknn_path}", flush=True)


def main():
    add_local_packages()

    # PP-OCRv3 det uses ImageNet-style normalization.
    convert_one(
        "det",
        input_size=[1, 3, 640, 640],
        mean_values=[123.675, 116.28, 103.53],
        std_values=[58.395, 57.12, 57.375],
    )

    # PP-OCR rec/cls use x/255, then (x - 0.5) / 0.5.
    convert_one(
        "rec",
        input_size=[1, 3, 48, 320],
        mean_values=[127.5, 127.5, 127.5],
        std_values=[127.5, 127.5, 127.5],
    )

    cls_onnx = MODEL_DIR / "cls.onnx"
    if cls_onnx.exists():
        convert_one(
            "cls",
            input_size=[1, 3, 48, 192],
            mean_values=[127.5, 127.5, 127.5],
            std_values=[127.5, 127.5, 127.5],
        )
    else:
        print("[RKNN] skip cls: models/cls.onnx not found", flush=True)


if __name__ == "__main__":
    main()
