#!/usr/bin/env python3
"""Query the coarse prospect_x lookup table."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

DEFAULT_META = "/home/orangepi/Desktop/417work/myproject_python/prospect_lut_meta.json"


def quantize_ceil(value, step, max_value):
    value = max(0.0, min(float(value), max_value))
    q = math.ceil((value - 1e-9) / step) * step
    return max(step, min(q, max_value))


def parse_args():
    parser = argparse.ArgumentParser(description="Query prospect_x LUT.")
    parser.add_argument("--meta", default=DEFAULT_META)
    parser.add_argument("--x", type=float, required=True)
    parser.add_argument("--z", type=float, required=True)
    parser.add_argument("--yaw", type=float, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    shape = tuple(meta["shape"])
    table = np.memmap(meta["output_path"], dtype=np.int16, mode="r", shape=shape)
    x_step = float(meta["x_step"])
    z_step = float(meta["z_step"])
    yaw_step = int(meta["yaw_step"])
    x_max = float(meta["x_values"][1])
    z_max = float(meta["z_values"][1])
    qx = quantize_ceil(args.x, x_step, x_max)
    qz = quantize_ceil(args.z, z_step, z_max)
    qyaw = int(round(args.yaw)) % 361
    qyaw = int(round(qyaw / yaw_step)) * yaw_step
    if qyaw > 360:
        qyaw = 360
    ix = int(round(qx / x_step)) - 1
    iz = int(round(qz / z_step)) - 1
    iyaw = int(round(qyaw / yaw_step))
    value = int(table[ix, iz, iyaw])
    print(json.dumps({
        "x": args.x,
        "z": args.z,
        "yaw": args.yaw,
        "qx": qx,
        "qz": qz,
        "qyaw": qyaw,
        "indices": [ix, iz, iyaw],
        "prospect_x": None if value == int(meta["sentinel"]) else value,
        "raw": value,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()