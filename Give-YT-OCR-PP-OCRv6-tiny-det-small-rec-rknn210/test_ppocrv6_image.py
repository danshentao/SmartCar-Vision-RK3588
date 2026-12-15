#!/usr/bin/env python3
"""Run the isolated PP-OCRv6 RKNN pipeline on one image."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import time

import cv2


DEFAULT_OCR_ROOT = Path(
    "/home/orangepi/Desktop/417work/"
    "Give-YT-OCR-PP-OCRv6-tiny-det-small-rec-rknn210"
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="input image path")
    parser.add_argument("--ocr-root", default=str(DEFAULT_OCR_ROOT))
    parser.add_argument("--core", type=int, default=2)
    parser.add_argument("--det-thresh", type=float, default=0.30)
    parser.add_argument("--box-thresh", type=float, default=0.50)
    parser.add_argument("--unclip-ratio", type=float, default=1.60)
    parser.add_argument("--rec-score-thresh", type=float, default=0.0)
    parser.add_argument("--save-crops", default="")
    return parser.parse_args()


def load_wrapper(root: Path):
    wrapper_path = root / "ppocr3_rknn_shm_ocr.py"
    spec = importlib.util.spec_from_file_location("ppocrv6_rknn_wrapper", wrapper_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load OCR wrapper: {wrapper_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    cli = parse_args()
    root = Path(cli.ocr_root).resolve()
    models = root / "models"
    module = load_wrapper(root)

    image_path = Path(cli.image).resolve()
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"failed to read image: {image_path}")

    args = argparse.Namespace(
        model_dir=str(models),
        det_model=str(models / "det.rknn"),
        rec_model=str(models / "rec.rknn"),
        cls_model=str(models / "cls.rknn"),
        dict=str(models / "ppocr_keys_v1.txt"),
        core=int(cli.core),
        det_width=640,
        det_height=640,
        rec_width=320,
        rec_height=48,
        cls_width=192,
        cls_height=48,
        det_thresh=float(cli.det_thresh),
        box_thresh=float(cli.box_thresh),
        unclip_ratio=float(cli.unclip_ratio),
        min_box_size=3.0,
        rec_score_thresh=float(cli.rec_score_thresh),
        cls_thresh=0.90,
        input_type="uint8",
        save_crops=str(cli.save_crops),
    )

    print(f"[TEST] image={image_path} size={image.shape[1]}x{image.shape[0]}", flush=True)
    ocr = module.PPOCRv3Rknn(args)
    try:
        start = time.perf_counter()
        results = ocr.ocr(image)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        text = "".join(item["text"] for item in results)
        print(
            f"[RESULT] boxes={len(results)} elapsed={elapsed_ms:.1f}ms text={text!r}",
            flush=True,
        )
        for index, item in enumerate(results):
            print(
                f"[{index}] text={item['text']!r} "
                f"rec={item['rec_score']:.4f} det={item['det_score']:.4f} "
                f"box={item['box']}",
                flush=True,
            )
    finally:
        ocr.release()


if __name__ == "__main__":
    main()
