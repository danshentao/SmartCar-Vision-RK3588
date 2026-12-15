#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Blue-arrow binary debug viewer.

This script reads the same shared-memory image stream as
afterbinary_shm_popup_viewer.py and serves three live views on port 8964:

1. raw frame
2. color image after dilation + soft erosion, before binary threshold
3. final mask after min/max area filtering

It does not depend on myproject_python or any other project folder.  The only
local dependency is afterbinary_shm_popup_viewer.py in the same directory.
"""

from __future__ import annotations

import argparse
import html
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from afterbinary_shm_popup_viewer import SHM_NAME_DEFAULT, SharedMemoryFrameSource


def int_arg(value, low=None, high=None):
    value = int(float(value))
    if low is not None:
        value = max(int(low), value)
    if high is not None:
        value = min(int(high), value)
    return value


def float_arg(value, low=None, high=None):
    value = float(value)
    if low is not None:
        value = max(float(low), value)
    if high is not None:
        value = min(float(high), value)
    return value


class RuntimeConfig:
    def __init__(self, args):
        self.lock = threading.Lock()
        self.values = {
            "h_min": int(args.h_min),
            "h_max": int(args.h_max),
            "s_min": int(args.s_min),
            "s_max": int(args.s_max),
            "v_min": int(args.v_min),
            "v_max": int(args.v_max),
            "adaptive_blue": int(args.adaptive_blue),
            "adaptive_roi_top_ratio": float(args.adaptive_roi_top_ratio),
            "adaptive_min_pixels": int(args.adaptive_min_pixels),
            "adaptive_percent_low": float(args.adaptive_percent_low),
            "adaptive_percent_high": float(args.adaptive_percent_high),
            "adaptive_s_margin": int(args.adaptive_s_margin),
            "adaptive_v_margin": int(args.adaptive_v_margin),
            "adaptive_blue_score_min": int(args.adaptive_blue_score_min),
            "adaptive_s_floor": int(args.adaptive_s_floor),
            "adaptive_v_floor": int(args.adaptive_v_floor),
            "b_min": int(args.b_min),
            "b_minus_r_min": int(args.b_minus_r_min),
            "b_minus_g_min": int(args.b_minus_g_min),
            "dilate_kernel": int(args.dilate_kernel),
            "dilate_iter": int(args.dilate_iter),
            "soft_blur": int(args.soft_blur),
            "soft_thresh": int(args.soft_thresh),
            "soft_erode_kernel": int(args.soft_erode_kernel),
            "soft_erode_iter": int(args.soft_erode_iter),
            "min_area": float(args.min_area),
            "max_area": float(args.max_area),
        }

    def snapshot(self):
        with self.lock:
            return dict(self.values)

    def update_from_query(self, query):
        specs = {
            "h_min": (int_arg, 0, 179),
            "h_max": (int_arg, 0, 179),
            "s_min": (int_arg, 0, 255),
            "s_max": (int_arg, 0, 255),
            "v_min": (int_arg, 0, 255),
            "v_max": (int_arg, 0, 255),
            "adaptive_blue": (int_arg, 0, 1),
            "adaptive_roi_top_ratio": (float_arg, 0.0, 0.95),
            "adaptive_min_pixels": (int_arg, 1, 200000),
            "adaptive_percent_low": (float_arg, 0.0, 49.0),
            "adaptive_percent_high": (float_arg, 51.0, 100.0),
            "adaptive_s_margin": (int_arg, 0, 120),
            "adaptive_v_margin": (int_arg, 0, 120),
            "adaptive_blue_score_min": (int_arg, -80, 160),
            "adaptive_s_floor": (int_arg, 0, 255),
            "adaptive_v_floor": (int_arg, 0, 255),
            "b_min": (int_arg, 0, 255),
            "b_minus_r_min": (int_arg, -255, 255),
            "b_minus_g_min": (int_arg, -255, 255),
            "dilate_kernel": (int_arg, 1, 51),
            "dilate_iter": (int_arg, 0, 20),
            "soft_blur": (int_arg, 1, 99),
            "soft_thresh": (int_arg, 0, 255),
            "soft_erode_kernel": (int_arg, 1, 51),
            "soft_erode_iter": (int_arg, 0, 20),
            "min_area": (float_arg, 0, 999999),
            "max_area": (float_arg, 1, 99999999),
        }
        updates = {}
        for key, raw_values in query.items():
            if key not in specs or not raw_values:
                continue
            caster, low, high = specs[key]
            try:
                updates[key] = caster(raw_values[-1], low, high)
            except Exception:
                pass
        if updates:
            with self.lock:
                self.values.update(updates)


def odd_kernel_size(value):
    value = max(1, int(value))
    if value % 2 == 0:
        value += 1
    return value


def percentile_uint8(values, percent):
    if values.size <= 0:
        return 0
    return int(np.percentile(values.astype(np.float32), float(percent)))


def build_adaptive_blue_config(frame, cfg):
    """Estimate per-frame blue thresholds from high-confidence blue pixels."""
    if int(cfg.get("adaptive_blue", 0)) != 1:
        effective = dict(cfg)
        effective["adaptive_pixel_count"] = 0
        effective["adaptive_used"] = 0
        return effective

    height = frame.shape[0]
    y0 = int(max(0.0, min(0.95, float(cfg["adaptive_roi_top_ratio"]))) * height)
    roi = frame[y0:, :]
    if roi.size == 0:
        effective = dict(cfg)
        effective["adaptive_pixel_count"] = 0
        effective["adaptive_used"] = 0
        return effective

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    b, g, r = cv2.split(roi)
    blue_score = b.astype(np.int16) - np.maximum(g.astype(np.int16), r.astype(np.int16))

    # A wide, stable candidate gate.  Manual H/S/V values still act as the
    # operator's rough "blue search range"; adaptive mode narrows from there.
    h_min = int(cfg["h_min"])
    h_max = int(cfg["h_max"])
    if h_min <= h_max:
        hue_candidate = (h >= h_min) & (h <= h_max)
    else:
        hue_candidate = (h >= h_min) | (h <= h_max)

    candidate = hue_candidate
    candidate &= s >= max(20, int(cfg["s_min"]) // 2)
    candidate &= v >= max(20, int(cfg["v_min"]) // 2)
    candidate &= b >= max(20, int(cfg["b_min"]) // 2)
    candidate &= blue_score >= int(cfg["adaptive_blue_score_min"])

    count = int(np.count_nonzero(candidate))
    effective = dict(cfg)
    effective["adaptive_pixel_count"] = count
    if count < int(cfg["adaptive_min_pixels"]):
        effective["adaptive_used"] = 0
        return effective

    low_p = float(cfg["adaptive_percent_low"])
    high_p = float(cfg["adaptive_percent_high"])
    s_values = s[candidate]
    v_values = v[candidate]
    # Keep H and BGR blue-dominance gates fixed from the operator parameters.
    # Only S/V are adapted per frame, with hard floors to avoid pulling in
    # low-saturation or dim reflections when the image gets noisy.
    s_low = percentile_uint8(s_values, low_p) - int(cfg["adaptive_s_margin"])
    v_low = percentile_uint8(v_values, low_p) - int(cfg["adaptive_v_margin"])
    s_low = max(int(cfg["adaptive_s_floor"]), s_low)
    v_low = max(int(cfg["adaptive_v_floor"]), v_low)

    effective["h_min"] = int(cfg["h_min"])
    effective["h_max"] = int(cfg["h_max"])
    effective["s_min"] = max(0, min(255, s_low))
    effective["s_max"] = 255
    effective["v_min"] = max(0, min(255, v_low))
    effective["v_max"] = 255
    effective["b_min"] = int(cfg["b_min"])
    effective["b_minus_r_min"] = int(cfg["b_minus_r_min"])
    effective["b_minus_g_min"] = int(cfg["b_minus_g_min"])
    effective["adaptive_used"] = 1
    return effective


def hsv_blue_mask(frame, cfg):
    cfg = build_adaptive_blue_config(frame, cfg)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h_min = int(cfg["h_min"])
    h_max = int(cfg["h_max"])
    lower = np.array([h_min, int(cfg["s_min"]), int(cfg["v_min"])], dtype=np.uint8)
    upper = np.array([h_max, int(cfg["s_max"]), int(cfg["v_max"])], dtype=np.uint8)

    if h_min <= h_max:
        mask = cv2.inRange(hsv, lower, upper)
    else:
        low_a = np.array([0, int(cfg["s_min"]), int(cfg["v_min"])], dtype=np.uint8)
        high_a = np.array([h_max, int(cfg["s_max"]), int(cfg["v_max"])], dtype=np.uint8)
        low_b = np.array([h_min, int(cfg["s_min"]), int(cfg["v_min"])], dtype=np.uint8)
        high_b = np.array([179, int(cfg["s_max"]), int(cfg["v_max"])], dtype=np.uint8)
        mask = cv2.bitwise_or(cv2.inRange(hsv, low_a, high_a), cv2.inRange(hsv, low_b, high_b))

    b, g, r = cv2.split(frame)
    channel_mask = (b.astype(np.int16) >= int(cfg["b_min"]))
    channel_mask &= (b.astype(np.int16) - r.astype(np.int16) >= int(cfg["b_minus_r_min"]))
    channel_mask &= (b.astype(np.int16) - g.astype(np.int16) >= int(cfg["b_minus_g_min"]))
    mask = cv2.bitwise_and(mask, (channel_mask.astype(np.uint8) * 255))
    return mask, cfg


def process_blue_arrow(frame, cfg):
    raw_mask, effective_cfg = hsv_blue_mask(frame, cfg)

    dilate_kernel = odd_kernel_size(cfg["dilate_kernel"])
    dilate_iter = max(0, int(cfg["dilate_iter"]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_kernel, dilate_kernel))
    dilated = cv2.dilate(raw_mask, kernel, iterations=dilate_iter) if dilate_iter else raw_mask

    blur_size = odd_kernel_size(cfg["soft_blur"])
    blurred = cv2.GaussianBlur(dilated, (blur_size, blur_size), 0)

    soft_erode_kernel = odd_kernel_size(cfg["soft_erode_kernel"])
    soft_erode_iter = max(0, int(cfg["soft_erode_iter"]))
    soft_gray = blurred
    if soft_erode_iter:
        erode_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (soft_erode_kernel, soft_erode_kernel)
        )
        # This is intentionally a gray-scale "soft erosion".  It is displayed
        # before binary thresholding so the threshold margin can be tuned by eye.
        soft_gray = cv2.erode(soft_gray, erode_kernel, iterations=soft_erode_iter)

    _, binary_for_filter = cv2.threshold(soft_gray, int(cfg["soft_thresh"]), 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(binary_for_filter, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_mask = np.zeros_like(binary_for_filter)
    boxes = []
    frame_h = int(frame.shape[0])
    for contour in contours:
        area = float(cv2.contourArea(contour))
        x, y, w, h = cv2.boundingRect(contour)
        aspect = float(w) / max(1.0, float(h))
        vertical_reflection = h > 1.6 * max(1, w) and y < 0.75 * frame_h
        keep = (
            area >= float(cfg["min_area"])
            and area <= float(cfg["max_area"])
            and not vertical_reflection
        )
        if keep:
            cv2.drawContours(final_mask, [contour], -1, 255, thickness=cv2.FILLED)
            boxes.append((x, y, x + w, y + h, area, aspect))

    return raw_mask, soft_gray, final_mask, boxes, effective_cfg


def draw_text(frame, lines):
    out = frame.copy()
    y = 24
    for text in lines:
        cv2.putText(out, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 3)
        cv2.putText(out, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (60, 255, 60), 1)
        y += 24
    return out


def mask_to_bgr(mask, title, boxes=None):
    out = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    if boxes:
        for x1, y1, x2, y2, area, aspect in boxes:
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"area={int(area)}"
            cv2.putText(out, label, (x1, max(20, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return draw_text(out, [title])


def soft_mask_to_color(frame, soft_gray, title):
    """Show the original colors weighted by the soft-eroded gray mask."""
    alpha = soft_gray.astype(np.float32) / 255.0
    color = (frame.astype(np.float32) * alpha[:, :, None]).clip(0, 255).astype(np.uint8)
    return draw_text(color, [title])


def encode_jpeg(frame, quality=80):
    ok, data = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return b""
    return data.tobytes()


class BlueArrowPipeline:
    def __init__(self, args, config):
        self.args = args
        self.config = config
        self.source = SharedMemoryFrameSource(
            shm_name=args.shm_name,
            poll_interval=args.poll_interval,
            reconnect_interval=args.reconnect_interval,
        )
        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.frames = {"raw": None, "soft": None, "final": None}
        self.info = {"fid": 0, "fps": 0.0, "boxes": 0}

    def start(self):
        self.source.start()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
            self.thread = None
        self.source.stop()
        cv2.destroyAllWindows()

    def get_jpeg(self, name):
        with self.lock:
            frame = self.frames.get(name)
        if frame is None:
            blank = np.zeros((360, 640, 3), dtype=np.uint8)
            frame = draw_text(blank, [f"waiting for {self.args.shm_name}"])
        return encode_jpeg(frame)

    def _loop(self):
        last_fid = 0
        fps_t = time.time()
        fps_count = 0
        fps = 0.0
        wait_print_t = 0.0

        while self.running:
            ok, fid, frame = self.source.get_frame()
            if not ok or frame is None:
                now = time.time()
                if now - wait_print_t >= 1.0:
                    print(f"[WARN] waiting for shared-memory frame: {self.args.shm_name}", flush=True)
                    wait_print_t = now
                time.sleep(0.02)
                continue

            if fid != last_fid:
                fps_count += 1
                now = time.time()
                if now - fps_t >= 0.5:
                    fps = fps_count / (now - fps_t)
                    fps_t = now
                    fps_count = 0
                last_fid = fid

            cfg = self.config.snapshot()
            _, soft_gray, final_mask, boxes, effective_cfg = process_blue_arrow(frame, cfg)

            raw_view = draw_text(
                frame,
                [
                    "RAW frame",
                    f"fid={fid} fps={fps:.1f}",
                    (
                        f"adaptive={effective_cfg.get('adaptive_used', 0)} "
                        f"px={effective_cfg.get('adaptive_pixel_count', 0)}"
                    ),
                    (
                        f"HSV H[{effective_cfg['h_min']},{effective_cfg['h_max']}] "
                        f"S[{effective_cfg['s_min']},{effective_cfg['s_max']}] "
                        f"V[{effective_cfg['v_min']},{effective_cfg['v_max']}]"
                    ),
                ],
            )
            soft_view = soft_mask_to_color(
                frame,
                soft_gray,
                (
                    f"soft color: dilate k={cfg['dilate_kernel']} i={cfg['dilate_iter']} "
                    f"blur={cfg['soft_blur']} erode={cfg['soft_erode_kernel']}x{cfg['soft_erode_iter']}"
                ),
            )
            final_view = mask_to_bgr(
                final_mask,
                f"area filtered: {int(cfg['min_area'])}..{int(cfg['max_area'])} boxes={len(boxes)}",
                boxes,
            )

            with self.lock:
                self.frames["raw"] = raw_view
                self.frames["soft"] = soft_view
                self.frames["final"] = final_view
                self.info = {
                    "fid": int(fid),
                    "fps": float(fps),
                    "boxes": int(len(boxes)),
                    "adaptive_used": int(effective_cfg.get("adaptive_used", 0)),
                    "adaptive_pixel_count": int(effective_cfg.get("adaptive_pixel_count", 0)),
                    "h_min": int(effective_cfg["h_min"]),
                    "h_max": int(effective_cfg["h_max"]),
                    "s_min": int(effective_cfg["s_min"]),
                    "v_min": int(effective_cfg["v_min"]),
                }

            if int(self.args.show_window) == 1:
                cv2.imshow("1 raw frame", raw_view)
                cv2.imshow("2 soft erosion", soft_view)
                cv2.imshow("3 final filtered", final_view)
                key = cv2.waitKey(max(1, int(self.args.wait_ms))) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    self.running = False
                    break

            time.sleep(max(0.0, float(self.args.loop_sleep)))


def local_ip_guess():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except Exception:
        return socket.gethostbyname(socket.gethostname())
    finally:
        sock.close()


def make_html(config, pipeline, port):
    cfg = config.snapshot()
    with pipeline.lock:
        info = dict(pipeline.info)
    rows = []
    param_labels = {
        "adaptive_blue": "自适应阈值开关",
        "adaptive_roi_top_ratio": "自适应忽略上方比例",
        "adaptive_min_pixels": "自适应最少蓝色像素",
        "adaptive_percent_low": "自适应低分位",
        "adaptive_percent_high": "自适应高分位",
        "adaptive_s_margin": "饱和度余量",
        "adaptive_v_margin": "亮度余量",
        "adaptive_blue_score_min": "蓝色优势阈值",
        "adaptive_s_floor": "自适应S硬下限",
        "adaptive_v_floor": "自适应V硬下限",
        "h_min": "色相最小值",
        "h_max": "色相最大值",
        "s_min": "饱和度最小值",
        "s_max": "饱和度最大值",
        "v_min": "亮度最小值",
        "v_max": "亮度最大值",
        "b_min": "蓝通道最小值",
        "b_minus_r_min": "蓝减红最小值",
        "b_minus_g_min": "蓝减绿最小值",
        "dilate_kernel": "膨胀核大小",
        "dilate_iter": "膨胀次数",
        "soft_blur": "软腐蚀前模糊核",
        "soft_thresh": "最终二值化阈值",
        "soft_erode_kernel": "软腐蚀核大小",
        "soft_erode_iter": "软腐蚀次数",
        "min_area": "保留最小面积",
        "max_area": "保留最大面积",
    }
    slider_specs = [
        ("adaptive_blue", 0, 1),
        ("adaptive_roi_top_ratio", 0, 0.95),
        ("adaptive_min_pixels", 1, 200000),
        ("adaptive_percent_low", 0, 49),
        ("adaptive_percent_high", 51, 100),
        ("adaptive_s_margin", 0, 120),
        ("adaptive_v_margin", 0, 120),
        ("adaptive_blue_score_min", -80, 160),
        ("adaptive_s_floor", 0, 255),
        ("adaptive_v_floor", 0, 255),
        ("h_min", 0, 179), ("h_max", 0, 179),
        ("s_min", 0, 255), ("s_max", 0, 255),
        ("v_min", 0, 255), ("v_max", 0, 255),
        ("b_min", 0, 255),
        ("b_minus_r_min", -80, 160),
        ("b_minus_g_min", -80, 160),
        ("dilate_kernel", 1, 31), ("dilate_iter", 0, 10),
        ("soft_blur", 1, 51), ("soft_thresh", 0, 255),
        ("soft_erode_kernel", 1, 31), ("soft_erode_iter", 0, 10),
        ("min_area", 0, 20000), ("max_area", 100, 200000),
    ]
    for key, low, high in slider_specs:
        value = cfg[key]
        step = "0.01" if key.endswith("_ratio") else ("0.1" if isinstance(value, float) or "aspect" in key or "area" in key or "percent" in key else "1")
        label = param_labels.get(key, key)
        rows.append(
            "<label>"
            f"<span>{html.escape(label)} <small>{html.escape(key)}</small></span>"
            f"<input name='{html.escape(key)}' type='number' step='{step}' min='{low}' max='{high}' value='{value}'>"
            "</label>"
        )

    control_html = "\n".join(rows)
    adaptive_meta = (
        f"adaptive={info.get('adaptive_used', 0)} "
        f"adaptive_px={info.get('adaptive_pixel_count', 0)} "
        f"effective_H={info.get('h_min', 0)}..{info.get('h_max', 0)} "
        f"Smin={info.get('s_min', 0)} Vmin={info.get('v_min', 0)}"
    )
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>蓝色箭头二值化调试</title>
  <style>
    body {{ margin: 0; background: #101214; color: #e8eaed; font-family: Arial, sans-serif; }}
    header {{ padding: 12px 16px; background: #191d22; position: sticky; top: 0; z-index: 2; }}
    .meta {{ color: #9aa0a6; font-size: 14px; }}
    form {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; padding: 12px 16px; background: #15181d; }}
    label {{ display: grid; gap: 4px; font-size: 12px; color: #aeb4bc; }}
    small {{ color: #6f7782; margin-left: 4px; }}
    input {{ background: #0b0d10; color: #fff; border: 1px solid #3b424d; border-radius: 4px; padding: 5px 6px; }}
    button {{ background: #2f7df6; color: #fff; border: 0; border-radius: 4px; padding: 8px 12px; }}
    .views {{ display: grid; grid-template-columns: repeat(3, minmax(260px, 1fr)); gap: 10px; padding: 12px; }}
    .panel {{ background: #050608; border: 1px solid #252b33; padding: 8px; }}
    .panel h2 {{ font-size: 15px; margin: 0 0 8px; }}
    img {{ width: 100%; height: auto; display: block; }}
    @media (max-width: 900px) {{ .views {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <header>
    <div>蓝色箭头二值化调试</div>
    <div class="meta">端口={port} 帧号={info.get('fid', 0)} 帧率={info.get('fps', 0.0):.1f} 连通域={info.get('boxes', 0)} {html.escape(adaptive_meta)}</div>
  </header>
  <form method="get">
    {control_html}
    <label><span>&nbsp;</span><button type="submit">应用阈值</button></label>
  </form>
  <section class="views">
    <div class="panel"><h2>1. 原始图像</h2><img src="/stream/raw"></div>
    <div class="panel"><h2>2. 膨胀 + 软腐蚀彩色图</h2><img src="/stream/soft"></div>
    <div class="panel"><h2>3. 按面积最大/最小过滤后</h2><img src="/stream/final"></div>
  </section>
</body>
</html>"""


class BlueArrowHandler(BaseHTTPRequestHandler):
    pipeline = None
    config = None
    port = 8964

    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.config.update_from_query(parse_qs(parsed.query))
            body = make_html(self.config, self.pipeline, self.port).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path.startswith("/stream/"):
            name = parsed.path.rsplit("/", 1)[-1]
            if name not in ("raw", "soft", "final"):
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            while True:
                jpg = self.pipeline.get_jpeg(name)
                try:
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                    time.sleep(0.05)
                except (BrokenPipeError, ConnectionResetError):
                    break
            return

        self.send_error(404)


def parse_args():
    parser = argparse.ArgumentParser(description="Blue arrow binary viewer on HTTP port 8964")
    parser.add_argument("--shm-name", default=SHM_NAME_DEFAULT)
    parser.add_argument("--host", default="0.0.0.0", help="bind host; 0.0.0.0 listens on current OrangePi IP")
    parser.add_argument("--port", type=int, default=8964)
    parser.add_argument("--poll-interval", type=float, default=0.002)
    parser.add_argument("--reconnect-interval", type=float, default=1.0)
    parser.add_argument("--loop-sleep", type=float, default=0.0)
    parser.add_argument("--show-window", type=int, default=0, help="1 also opens three OpenCV windows on local desktop")
    parser.add_argument("--wait-ms", type=int, default=1)

    parser.add_argument("--h-min", type=int, default=98)
    parser.add_argument("--h-max", type=int, default=118)
    parser.add_argument("--s-min", type=int, default=140)
    parser.add_argument("--s-max", type=int, default=255)
    parser.add_argument("--v-min", type=int, default=85)
    parser.add_argument("--v-max", type=int, default=255)
    parser.add_argument("--adaptive-blue", type=int, default=1, help="1 auto-tunes blue thresholds per frame")
    parser.add_argument("--adaptive-roi-top-ratio", type=float, default=0.4, help="ignore upper image when estimating blue")
    parser.add_argument("--adaptive-min-pixels", type=int, default=120, help="min candidate pixels required for auto-tune")
    parser.add_argument("--adaptive-percent-low", type=float, default=5.0)
    parser.add_argument("--adaptive-percent-high", type=float, default=95.0)
    parser.add_argument("--adaptive-s-margin", type=int, default=8)
    parser.add_argument("--adaptive-v-margin", type=int, default=8)
    parser.add_argument("--adaptive-blue-score-min", type=int, default=12, help="B-max(G,R) candidate gate")
    parser.add_argument("--adaptive-s-floor", type=int, default=105, help="adaptive S lower bound")
    parser.add_argument("--adaptive-v-floor", type=int, default=90, help="adaptive V lower bound")
    parser.add_argument("--b-min", type=int, default=125)
    parser.add_argument("--b-minus-r-min", type=int, default=60)
    parser.add_argument("--b-minus-g-min", type=int, default=45)

    parser.add_argument("--dilate-kernel", type=int, default=3)
    parser.add_argument("--dilate-iter", type=int, default=1)
    parser.add_argument("--soft-blur", type=int, default=5)
    parser.add_argument("--soft-thresh", type=int, default=80)
    parser.add_argument("--soft-erode-kernel", type=int, default=3)
    parser.add_argument("--soft-erode-iter", type=int, default=1)

    parser.add_argument("--min-area", type=float, default=800.0)
    parser.add_argument("--max-area", type=float, default=200000.0)
    return parser.parse_args()


def main():
    args = parse_args()
    config = RuntimeConfig(args)
    pipeline = BlueArrowPipeline(args, config)
    pipeline.start()

    BlueArrowHandler.pipeline = pipeline
    BlueArrowHandler.config = config
    BlueArrowHandler.port = int(args.port)

    server = ThreadingHTTPServer((args.host, int(args.port)), BlueArrowHandler)
    ip = local_ip_guess()
    print(f"[INFO] shared memory: {args.shm_name}", flush=True)
    print(f"[INFO] web: http://{ip}:{args.port}/", flush=True)
    print(f"[INFO] bind: {args.host}:{args.port}", flush=True)
    print("[INFO] Ctrl+C to stop", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        pipeline.stop()
        print("[INFO] stopped", flush=True)


if __name__ == "__main__":
    main()
