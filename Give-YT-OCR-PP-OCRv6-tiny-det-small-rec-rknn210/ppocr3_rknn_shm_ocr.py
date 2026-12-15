#!/usr/bin/env python3
"""Compatibility adapter for PP-OCRv6 RKNN models.

The original RKNN image pipeline remains in
``ppocr3_rknn_shm_ocr_legacy.py``. PP-OCRv6 small_rec exports probabilities,
so applying softmax a second time would flatten every confidence value.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


LEGACY_PATH = Path(__file__).with_name("ppocr3_rknn_shm_ocr_legacy.py")
_spec = importlib.util.spec_from_file_location("ppocr_rknn_legacy", LEGACY_PATH)
if _spec is None or _spec.loader is None:
    raise RuntimeError(f"cannot load legacy OCR wrapper: {LEGACY_PATH}")
_legacy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_legacy)


def decode_ctc(rec_output, charset):
    pred = np.squeeze(np.asarray(rec_output))
    if pred.ndim != 2:
        raise RuntimeError(f"unsupported rec output shape: {np.asarray(rec_output).shape}")

    num_classes = len(charset)
    if pred.shape[0] == num_classes and pred.shape[1] != num_classes:
        pred = pred.T

    pred = pred.astype(np.float32)
    row_sums = np.sum(pred, axis=1)
    already_probability = (
        float(np.min(pred)) >= -1e-6
        and float(np.max(pred)) <= 1.000001
        and bool(np.all(np.isfinite(row_sums)))
        and float(np.median(np.abs(row_sums - 1.0))) < 0.01
    )
    probs = np.clip(pred, 0.0, 1.0) if already_probability else _legacy.softmax(pred)

    indices = np.argmax(probs, axis=1)
    scores = np.max(probs, axis=1)
    chars = []
    confidences = []
    previous = -1
    for index, score in zip(indices, scores):
        index = int(index)
        if index != 0 and index != previous and index < len(charset):
            chars.append(charset[index])
            confidences.append(float(score))
        previous = index

    text = "".join(chars)
    confidence = float(np.mean(confidences)) if confidences else 0.0
    return text, confidence


_legacy.decode_ctc = decode_ctc
PPOCRv3Rknn = _legacy.PPOCRv3Rknn
parse_args = _legacy.parse_args


if __name__ == "__main__":
    _legacy.main()
