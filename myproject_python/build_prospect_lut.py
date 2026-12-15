#!/usr/bin/env python3
"""Build a coarse pose -> prospect_x lookup table using the existing centerline pipeline."""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from binary_center_pipeline import extract_binary_centers
from centerline_pipeline import CenterlineTracker
from mst_pipeline import build_mst_topology

try:
    import mst_path_math
except Exception:
    mst_path_math = None

SENTINEL = np.int16(-32768)
DEFAULT_MAP = "/home/orangepi/Desktop/417work/1.4/setupUI/dist/map.png"
DEFAULT_CONFIG = "/home/orangepi/Desktop/417work/1.4/setupUI/dist/main_config.json"
DEFAULT_OUT = "/home/orangepi/Desktop/417work/myproject_python/prospect_lut_i16.dat"
DEFAULT_META = "/home/orangepi/Desktop/417work/myproject_python/prospect_lut_meta.json"


def frange_steps(max_value, step):
    count = int(round(max_value / step))
    return [round((i + 1) * step, 10) for i in range(count)]


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_base_remap(width, height, map_w, map_h, K, camera_height, yaw_deg):
    fx = float(K[0][0])
    fy = float(K[1][1])
    cx = float(K[0][2])
    cy = float(K[1][2])
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    xn = (uu - cx) / fx
    yn = (vv - cy) / fy
    yaw = math.radians(float(yaw_deg))
    right = np.array([math.cos(yaw), 0.0, math.sin(yaw)], dtype=np.float32)
    down = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    forward = np.array([math.sin(yaw), 0.0, -math.cos(yaw)], dtype=np.float32)
    ray_x = xn * right[0] + yn * down[0] + forward[0]
    ray_y = xn * right[1] + yn * down[1] + forward[1]
    ray_z = xn * right[2] + yn * down[2] + forward[2]
    valid = ray_y < -1e-6
    t = np.where(valid, float(camera_height) / (-ray_y), -1.0)
    world_x0 = t * ray_x
    world_z0 = t * ray_z
    base_map_x = (world_x0 / 4.0) * float(map_w - 1)
    base_map_y = (-world_z0 / 5.0) * float(map_h - 1)
    base_map_x = np.where(valid, base_map_x, -1.0).astype(np.float32)
    base_map_y = np.where(valid, base_map_y, -1.0).astype(np.float32)
    return base_map_x, base_map_y


def render_track_view(map_bgr, base_map_x, base_map_y, x, z):
    map_h, map_w = map_bgr.shape[:2]
    shift_x = (float(x) / 4.0) * float(map_w - 1)
    shift_y = (float(z) / 5.0) * float(map_h - 1)
    map_x = base_map_x + np.float32(shift_x)
    map_y = base_map_y + np.float32(shift_y)
    return cv2.remap(map_bgr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def clear_mst_history():
    hist = getattr(mst_path_math, "_shared_trend_history", None) if mst_path_math is not None else None
    if hist is not None and hasattr(hist, "clear"):
        hist.clear()


def compute_prospect_x(frame, args):
    binary_result = extract_binary_centers(frame)
    centers = binary_result["mst_centers"]
    topology = build_mst_topology(centers, frame_width=frame.shape[1], frame_height=frame.shape[0], preferred_branch_idx=args.preferred_branch, main_path=args.main_path)
    tracker = CenterlineTracker(startline=args.startline, endline=args.endline)
    tracking = tracker.update(topology, centers, frame_width=frame.shape[1])
    if not tracking.get("has_valid_path"):
        return SENTINEL
    value = int(round(float(tracking["prospect_x"])))
    return np.int16(max(-32767, min(32767, value)))


def build_meta(args, cfg, x_values, z_values, yaw_values, shape):
    return {
        "format": "int16_memmap",
        "sentinel": int(SENTINEL),
        "shape": list(shape),
        "axis_order": ["x", "z", "yaw"],
        "x_step": args.x_step,
        "z_step": args.z_step,
        "yaw_step": args.yaw_step,
        "x_values": [x_values[0], x_values[-1], len(x_values)],
        "z_values": [z_values[0], z_values[-1], len(z_values)],
        "yaw_values": [yaw_values[0], yaw_values[-1], len(yaw_values)],
        "width": int(cfg.get("width", 640)),
        "height": int(cfg.get("height", 480)),
        "K": cfg.get("K"),
        "D": cfg.get("D"),
        "camera_offset": cfg.get("network", {}).get("pos_offset", [0.0, 0.1, 0.0]),
        "camera_euler_offset": cfg.get("network", {}).get("euler_offset", [0.0, 0.0, 0.0]),
        "map_path": args.map_path,
        "config_path": args.config,
        "output_path": args.output,
        "main_path": args.main_path,
        "startline": args.startline,
        "endline": args.endline,
        "preferred_branch": args.preferred_branch,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Build coarse prospect_x LUT.")
    parser.add_argument("--map-path", default=DEFAULT_MAP)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--output", default=DEFAULT_OUT)
    parser.add_argument("--meta", default=DEFAULT_META)
    parser.add_argument("--x-step", type=float, default=0.05)
    parser.add_argument("--z-step", type=float, default=0.05)
    parser.add_argument("--yaw-step", type=int, default=1)
    parser.add_argument("--x-max", type=float, default=4.0)
    parser.add_argument("--z-max", type=float, default=5.0)
    parser.add_argument("--startline", type=int, default=0)
    parser.add_argument("--endline", type=int, default=0)
    parser.add_argument("--main-path", choices=("normal", "loop", "auto"), default="normal")
    parser.add_argument("--preferred-branch", type=int, default=-1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-cells", type=int, default=0, help="Debug: stop after this many cells.")
    parser.add_argument("--progress-every", type=int, default=1000)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    width = int(cfg.get("width", 640))
    height = int(cfg.get("height", 480))
    K = cfg.get("K")
    if K is None:
        raise ValueError("config missing K")
    camera_height = float(cfg.get("network", {}).get("pos_offset", [0.0, 0.1, 0.0])[1])
    if camera_height <= 0:
        raise ValueError("camera height must be > 0")
    map_img = cv2.imread(args.map_path, cv2.IMREAD_UNCHANGED)
    if map_img is None:
        raise FileNotFoundError(args.map_path)
    if map_img.ndim == 3 and map_img.shape[2] == 4:
        map_bgr = map_img[:, :, :3]
    elif map_img.ndim == 2:
        map_bgr = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)
    else:
        map_bgr = map_img[:, :, :3]
    x_values = frange_steps(args.x_max, args.x_step)
    z_values = frange_steps(args.z_max, args.z_step)
    yaw_values = list(range(0, 361, int(args.yaw_step)))
    shape = (len(x_values), len(z_values), len(yaw_values))
    total = int(np.prod(shape))
    out_path = Path(args.output)
    meta_path = Path(args.meta)
    existed_before = out_path.exists()
    if existed_before and args.overwrite:
        out_path.unlink()
        existed_before = False
    if existed_before and not args.resume and not args.overwrite:
        raise FileExistsError(f"{out_path} exists; use --resume or --overwrite")
    table = np.memmap(out_path, dtype=np.int16, mode="r+" if existed_before else "w+", shape=shape)
    if not existed_before or args.overwrite:
        table[:] = SENTINEL
        table.flush()
    meta = build_meta(args, cfg, x_values, z_values, yaw_values, shape)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    done = 0
    started = time.time()
    map_h, map_w = map_bgr.shape[:2]
    for iyaw, yaw in enumerate(yaw_values):
        base_x, base_y = make_base_remap(width, height, map_w, map_h, K, camera_height, yaw)
        for ix, x in enumerate(x_values):
            for iz, z in enumerate(z_values):
                if args.resume and int(table[ix, iz, iyaw]) != int(SENTINEL):
                    done += 1
                    continue
                clear_mst_history()
                frame = render_track_view(map_bgr, base_x, base_y, x, z)
                table[ix, iz, iyaw] = compute_prospect_x(frame, args)
                done += 1
                if args.progress_every > 0 and done % args.progress_every == 0:
                    elapsed = max(time.time() - started, 1e-6)
                    rate = done / elapsed
                    print(f"done={done}/{total} rate={rate:.1f}/s yaw={yaw} x={x:.2f} z={z:.2f}", flush=True)
                if args.max_cells > 0 and done >= args.max_cells:
                    table.flush()
                    print(f"stopped early at {done} cells", flush=True)
                    return
        table.flush()
    table.flush()
    print(f"finished {total} cells -> {out_path}", flush=True)


if __name__ == "__main__":
    main()