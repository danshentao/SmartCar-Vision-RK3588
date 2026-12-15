#!/usr/bin/env python3

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_SCRIPTS = [
    "tests/test_shm_frame_source.py",
    "tests/test_binary_center_pipeline.py",
    "tests/test_split_centerline_pipeline.py",
    "tests/test_tracking_error_math.py",
    "tests/test_main_centerline_display.py",
    "tests/test_model_runtime_config.py",
    "tests/test_obstacle_recognition.py",
    "tests/test_blank_pipeline.py",
]


def run_one(script_path):
    print(f"==> Running {script_path}", flush=True)
    result = subprocess.run(
        [sys.executable, script_path],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    if result.stdout:
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
    if result.stderr:
        print(result.stderr, end="" if result.stderr.endswith("\n") else "\n")
    return result.returncode == 0


def main():
    failed = []
    for script_path in TEST_SCRIPTS:
        if not run_one(script_path):
            failed.append(script_path)

    if failed:
        print("Failed tests:", flush=True)
        for script_path in failed:
            print(f" - {script_path}", flush=True)
        raise SystemExit(1)

    print("All tests passed", flush=True)


if __name__ == "__main__":
    main()

