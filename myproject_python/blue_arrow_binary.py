#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Blue-arrow binary extraction used by the MST line follower.

This module mirrors the tuned flow from afterbinary_Lrh/blue_arrow_binary_web.py,
but keeps a small runtime API compatible with the old binary.py:

    process_arrow_image(image, params=None)
        -> mask, arrow_count, total_area, white_pixel_count, centers

The MST path builder still consumes the center points exactly as before.
"""

from __future__ import annotations

import cv2
import numpy as np


BLUE_BINARY_PARAM_SPECS = [
    ("blue_adaptive_enabled", "蓝色自适应开关", int, 1, 0, 1, 1),
    ("blue_adaptive_roi_top_ratio", "自适应忽略上方比例", float, 0.40, 0.0, 0.95, 0.01),
    ("blue_adaptive_min_pixels", "自适应最少蓝色像素", int, 120, 1, 200000, 1),
    ("blue_adaptive_percent_low", "自适应低分位", float, 5.0, 0.0, 49.0, 0.1),
    ("blue_adaptive_percent_high", "自适应高分位", float, 95.0, 51.0, 100.0, 0.1),
    ("blue_adaptive_s_margin", "饱和度余量", int, 8, 0, 120, 1),
    ("blue_adaptive_v_margin", "亮度余量", int, 8, 0, 120, 1),
    ("blue_adaptive_s_floor", "自适应S硬下限", int, 105, 0, 255, 1),
    ("blue_adaptive_v_floor", "自适应V硬下限", int, 90, 0, 255, 1),
    ("blue_h_min", "色相最小值", int, 98, 0, 179, 1),
    ("blue_h_max", "色相最大值", int, 118, 0, 179, 1),
    ("blue_s_min", "饱和度最小值", int, 140, 0, 255, 1),
    ("blue_s_max", "饱和度最大值", int, 255, 0, 255, 1),
    ("blue_v_min", "亮度最小值", int, 85, 0, 255, 1),
    ("blue_v_max", "亮度最大值", int, 255, 0, 255, 1),
    ("blue_b_min", "蓝通道最小值", int, 125, 0, 255, 1),
    ("blue_b_minus_r_min", "蓝减红最小值", int, 60, -255, 255, 1),
    ("blue_b_minus_g_min", "蓝减绿最小值", int, 45, -255, 255, 1),
    ("blue_score_min", "蓝色优势阈值", int, 12, -80, 160, 1),
    ("blue_dilate_kernel", "膨胀核大小", int, 3, 1, 31, 1),
    ("blue_dilate_iter", "膨胀次数", int, 1, 0, 10, 1),
    ("blue_soft_blur", "软腐蚀前模糊核", int, 5, 1, 51, 1),
    ("blue_soft_thresh", "最终二值化阈值", int, 80, 0, 255, 1),
    ("blue_soft_erode_kernel", "软腐蚀核大小", int, 3, 1, 31, 1),
    ("blue_soft_erode_iter", "软腐蚀次数", int, 1, 0, 10, 1),
    ("blue_min_area", "保留最小面积", float, 800.0, 0.0, 999999.0, 1.0),
    ("blue_max_area", "保留最大面积", float, 200000.0, 1.0, 99999999.0, 1.0),
    ("blue_filter_vertical_reflection", "过滤竖向反光", int, 1, 0, 1, 1),
    ("blue_vertical_aspect", "竖向反光高宽比", float, 1.6, 0.1, 20.0, 0.1),
    ("blue_vertical_y_ratio", "竖向反光上方比例", float, 0.75, 0.0, 1.0, 0.01),
]

DEFAULT_BLUE_BINARY_PARAMS = {
    name: default for name, _label, _typ, default, _low, _high, _step in BLUE_BINARY_PARAM_SPECS
}

# Backward-compatible constants used by older code paths.
LOWER_BLUE = np.array(
    [
        int(DEFAULT_BLUE_BINARY_PARAMS["blue_h_min"]),
        int(DEFAULT_BLUE_BINARY_PARAMS["blue_s_min"]),
        int(DEFAULT_BLUE_BINARY_PARAMS["blue_v_min"]),
    ],
    dtype=np.uint8,
)
UPPER_BLUE = np.array(
    [
        int(DEFAULT_BLUE_BINARY_PARAMS["blue_h_max"]),
        int(DEFAULT_BLUE_BINARY_PARAMS["blue_s_max"]),
        int(DEFAULT_BLUE_BINARY_PARAMS["blue_v_max"]),
    ],
    dtype=np.uint8,
)
white_area = float(DEFAULT_BLUE_BINARY_PARAMS["blue_min_area"])


def odd_kernel_size(value):
    value = max(1, int(value))
    if value % 2 == 0:
        value += 1
    return value


def _read_param(source, name):
    if source is None:
        return DEFAULT_BLUE_BINARY_PARAMS[name]
    if isinstance(source, dict) and name in source:
        return source[name]
    if hasattr(source, name):
        return getattr(source, name)
    return DEFAULT_BLUE_BINARY_PARAMS[name]


def params_from_object(source=None):
    out = {}
    for name, _label, typ, default, low, high, _step in BLUE_BINARY_PARAM_SPECS:
        try:
            value = typ(_read_param(source, name))
        except Exception:
            value = default
        if typ is int:
            value = int(max(int(low), min(int(high), int(value))))
        else:
            value = float(max(float(low), min(float(high), float(value))))
        out[name] = value
    return out


def percentile_uint8(values, percent):
    if values.size <= 0:
        return 0
    return int(np.percentile(values.astype(np.float32), float(percent)))


def build_adaptive_blue_config(frame, params):
    cfg = dict(params)
    cfg["adaptive_pixel_count"] = 0
    cfg["adaptive_used"] = 0
    if int(cfg["blue_adaptive_enabled"]) != 1:
        return cfg

    height = frame.shape[0]
    y0 = int(max(0.0, min(0.95, float(cfg["blue_adaptive_roi_top_ratio"]))) * height)
    roi = frame[y0:, :]
    if roi.size == 0:
        return cfg

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    b, g, r = cv2.split(roi)
    blue_score = b.astype(np.int16) - np.maximum(g.astype(np.int16), r.astype(np.int16))

    h_min = int(cfg["blue_h_min"])
    h_max = int(cfg["blue_h_max"])
    if h_min <= h_max:
        hue_candidate = (h >= h_min) & (h <= h_max)
    else:
        hue_candidate = (h >= h_min) | (h <= h_max)

    candidate = hue_candidate
    candidate &= s >= max(20, int(cfg["blue_s_min"]) // 2)
    candidate &= v >= max(20, int(cfg["blue_v_min"]) // 2)
    candidate &= b >= max(20, int(cfg["blue_b_min"]) // 2)
    candidate &= blue_score >= int(cfg["blue_score_min"])

    count = int(np.count_nonzero(candidate))
    cfg["adaptive_pixel_count"] = count
    if count < int(cfg["blue_adaptive_min_pixels"]):
        return cfg

    low_p = float(cfg["blue_adaptive_percent_low"])
    s_values = s[candidate]
    v_values = v[candidate]

    s_low = percentile_uint8(s_values, low_p) - int(cfg["blue_adaptive_s_margin"])
    v_low = percentile_uint8(v_values, low_p) - int(cfg["blue_adaptive_v_margin"])
    s_low = max(int(cfg["blue_adaptive_s_floor"]), s_low)
    v_low = max(int(cfg["blue_adaptive_v_floor"]), v_low)

    # H and BGR blue-dominance gates stay fixed.  Only S/V adapt.
    cfg["blue_s_min"] = max(0, min(255, s_low))
    cfg["blue_s_max"] = 255
    cfg["blue_v_min"] = max(0, min(255, v_low))
    cfg["blue_v_max"] = 255
    cfg["adaptive_used"] = 1
    return cfg


def hsv_blue_mask(frame, params):
    cfg = build_adaptive_blue_config(frame, params)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h_min = int(cfg["blue_h_min"])
    h_max = int(cfg["blue_h_max"])
    lower = np.array([h_min, int(cfg["blue_s_min"]), int(cfg["blue_v_min"])], dtype=np.uint8)
    upper = np.array([h_max, int(cfg["blue_s_max"]), int(cfg["blue_v_max"])], dtype=np.uint8)

    if h_min <= h_max:
        mask = cv2.inRange(hsv, lower, upper)
    else:
        low_a = np.array([0, int(cfg["blue_s_min"]), int(cfg["blue_v_min"])], dtype=np.uint8)
        high_a = np.array([h_max, int(cfg["blue_s_max"]), int(cfg["blue_v_max"])], dtype=np.uint8)
        low_b = np.array([h_min, int(cfg["blue_s_min"]), int(cfg["blue_v_min"])], dtype=np.uint8)
        high_b = np.array([179, int(cfg["blue_s_max"]), int(cfg["blue_v_max"])], dtype=np.uint8)
        mask = cv2.bitwise_or(cv2.inRange(hsv, low_a, high_a), cv2.inRange(hsv, low_b, high_b))

    b, g, r = cv2.split(frame)
    b16 = b.astype(np.int16)
    channel_mask = b16 >= int(cfg["blue_b_min"])
    channel_mask &= b16 - r.astype(np.int16) >= int(cfg["blue_b_minus_r_min"])
    channel_mask &= b16 - g.astype(np.int16) >= int(cfg["blue_b_minus_g_min"])
    mask = cv2.bitwise_and(mask, (channel_mask.astype(np.uint8) * 255))
    return mask, cfg


def process_arrow_image(image, params=None):
    cfg = params_from_object(params)
    raw_mask, effective_cfg = hsv_blue_mask(image, cfg)

    dilate_kernel = odd_kernel_size(effective_cfg["blue_dilate_kernel"])
    dilate_iter = max(0, int(effective_cfg["blue_dilate_iter"]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_kernel, dilate_kernel))
    dilated = cv2.dilate(raw_mask, kernel, iterations=dilate_iter) if dilate_iter else raw_mask

    blur_size = odd_kernel_size(effective_cfg["blue_soft_blur"])
    soft_gray = cv2.GaussianBlur(dilated, (blur_size, blur_size), 0)

    erode_iter = max(0, int(effective_cfg["blue_soft_erode_iter"]))
    if erode_iter:
        erode_kernel_size = odd_kernel_size(effective_cfg["blue_soft_erode_kernel"])
        erode_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (erode_kernel_size, erode_kernel_size)
        )
        soft_gray = cv2.erode(soft_gray, erode_kernel, iterations=erode_iter)

    _, binary_for_filter = cv2.threshold(
        soft_gray, int(effective_cfg["blue_soft_thresh"]), 255, cv2.THRESH_BINARY
    )

    contours, _ = cv2.findContours(binary_for_filter, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(binary_for_filter)
    centers = []
    arrow_count = 0
    total_area = 0.0
    frame_h = int(image.shape[0])

    for contour in contours:
        area = float(cv2.contourArea(contour))
        x, y, w, h = cv2.boundingRect(contour)
        vertical_reflection = (
            int(effective_cfg["blue_filter_vertical_reflection"]) == 1
            and h > float(effective_cfg["blue_vertical_aspect"]) * max(1, w)
            and y < float(effective_cfg["blue_vertical_y_ratio"]) * frame_h
        )
        if (
            area < float(effective_cfg["blue_min_area"])
            or area > float(effective_cfg["blue_max_area"])
            or vertical_reflection
        ):
            continue

        cv2.drawContours(mask, [contour], -1, 255, -1)
        arrow_count += 1
        total_area += area
        moments = cv2.moments(contour)
        if moments["m00"] != 0:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
            centers.append((cx, cy))

    centers.sort(key=lambda p: p[1])
    white_pixel_count = int(np.sum(mask > 0))
    return mask, arrow_count, total_area, white_pixel_count, centers
