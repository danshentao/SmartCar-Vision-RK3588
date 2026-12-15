#!/usr/bin/env python3

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_run_all_executes_all_test_scripts():
    result = subprocess.run(
        [sys.executable, "tests/run_all.py"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "test_shm_frame_source.py" in result.stdout
    assert "test_split_centerline_pipeline.py" in result.stdout
    assert "test_tracking_error_math.py" in result.stdout
    assert "test_blank_pipeline.py" in result.stdout
    assert "All tests passed" in result.stdout


if __name__ == "__main__":
    test_run_all_executes_all_test_scripts()
    print("run_all runner tests passed")
