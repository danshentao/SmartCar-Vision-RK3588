#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
NEW_MODEL_DIR = Path("/home/orangepi/Desktop/417work/new_model")
NEW_MODEL_PATH = NEW_MODEL_DIR / "model1_rk3588_i8_preprocess255.rknn"
DEFAULT_THRESHOLD = 0.32


def _prepend_sys_path(path):
    path = str(path)
    while path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)


def clamp_threshold(value):
    return max(0.0, min(1.0, float(value)))


def configure_runtime_paths():
    for system_pkg_dir in reversed(
        ("/usr/lib/python3/dist-packages", "/usr/lib/python3.10/dist-packages")
    ):
        if Path(system_pkg_dir).exists():
            _prepend_sys_path(system_pkg_dir)

    if not NEW_MODEL_PATH.exists():
        raise FileNotFoundError(f"new RKNN model not found: {NEW_MODEL_PATH}")
    _prepend_sys_path(PROJECT_DIR)


def import_runtime_func():
    configure_runtime_paths()
    import ppyoloe_model1_runtime as func

    return func


def apply_threshold(func, threshold):
    func.OBJ_THRESH = clamp_threshold(threshold)
    return func.OBJ_THRESH


def runtime_model_info(threshold=DEFAULT_THRESHOLD):
    configure_runtime_paths()
    import cv2
    import numpy as np

    func = import_runtime_func()
    apply_threshold(func, threshold)
    return {
        "setupui_dir": "",
        "infer_base_dir": "",
        "model_dir": str(NEW_MODEL_DIR),
        "models": [str(NEW_MODEL_PATH)],
        "names_file": str(NEW_MODEL_DIR / "coco.names"),
        "labels": tuple(func.CLASSES),
        "threshold": func.OBJ_THRESH,
        "numpy": f"{np.__version__} {np.__file__}",
        "cv2": f"{cv2.__version__} {cv2.__file__}",
    }


def create_infer(tpes=1, threshold=DEFAULT_THRESHOLD):
    raise RuntimeError("create_infer is no longer used; use ObstacleRecognizer.")


def print_runtime_info(threshold=DEFAULT_THRESHOLD):
    info = runtime_model_info(threshold)
    print("model runtime configured")
    print(f"model_dir      : {info['model_dir']}")
    print(f"models         : {info['models']}")
    print(f"names_file     : {info['names_file']}")
    print(f"labels         : {info['labels']}")
    print(f"threshold      : {info['threshold']}")
    print(f"numpy          : {info['numpy']}")
    print(f"cv2            : {info['cv2']}")


def main():
    parser = argparse.ArgumentParser(
        description="Configure and inspect the current PP-YOLOE RKNN model runtime."
    )
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    print_runtime_info(args.threshold)


if __name__ == "__main__":
    main()
