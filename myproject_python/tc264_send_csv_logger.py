#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run the main vision program and record target values sent to TC264 into a CSV.

This script does not modify or import the main program. It starts the main
program as a subprocess, mirrors its terminal output, and parses the existing
debug lines.

Example:
    cd /home/orangepi/Desktop/417work/myproject_python
    python3 tc264_send_csv_logger.py -- --web-preview --no-window
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import os


DEFAULT_PROJECT_DIR = Path("/home/orangepi/Desktop/417work/myproject_python")
DEFAULT_MAIN_SCRIPT = DEFAULT_PROJECT_DIR / "gold_no_avoid_debug_window.py"
DEFAULT_DESKTOP_DIR = Path("/home/orangepi/Desktop")


DEBUG_LINE_RE = re.compile(
    r"^fid=(?P<fid>\d+)\s+"
    r"fps=(?P<fps>[-+]?\d+(?:\.\d+)?)\s+.*?"
    r"line_target_x=(?P<line_target_x>None|[-+]?\d+(?:\.\d+)?)\s+"
    r"sent_target_x=(?P<sent_target_x>None|[-+]?\d+(?:\.\d+)?)\s+"
    r"strategy=(?P<strategy>.*)$"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Record OrangePi target values sent to TC264 into a CSV."
    )
    parser.add_argument(
        "--main-script",
        default=str(DEFAULT_MAIN_SCRIPT),
        help="path to gold_no_avoid_debug_window.py",
    )
    parser.add_argument(
        "--csv",
        default="",
        help="output CSV path; default is /home/orangepi/Desktop/tc264_send_log_*.csv",
    )
    parser.add_argument(
        "--python",
        default=sys.executable or "python3",
        help="python executable used to run the main program",
    )
    parser.add_argument(
        "--no-force-print-every",
        action="store_true",
        help="do not automatically add --print-every 1 to the main program",
    )
    parser.add_argument(
        "main_args",
        nargs=argparse.REMAINDER,
        help="arguments passed to the main program; put them after --",
    )
    args = parser.parse_args()
    if args.main_args and args.main_args[0] == "--":
        args.main_args = args.main_args[1:]
    return args


def default_csv_path():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return DEFAULT_DESKTOP_DIR / f"tc264_send_log_{stamp}.csv"


def to_number(value):
    if value is None or value == "" or value == "None":
        return ""
    try:
        number = float(value)
    except ValueError:
        return ""
    if number.is_integer():
        return int(number)
    return number


def find_value(pattern, text):
    match = re.search(pattern, text)
    return match.group(1) if match else ""


def parse_debug_line(line):
    match = DEBUG_LINE_RE.search(line)
    if not match:
        return None

    strategy = match.group("strategy")
    normal_target = find_value(r"\btarget=([-+]?\d+(?:\.\d+)?)", strategy)
    mode = find_value(r"\bmode=([-+]?\d+)", strategy)
    quad_err = find_value(r"\bquad_err=([-+]?\d+(?:\.\d+)?)", strategy)
    quad_off = find_value(r"\bquad_off=([-+]?\d+(?:\.\d+)?)", strategy)
    ocr_busy_target = find_value(r"\bocr_busy_target=([-+]?\d+(?:\.\d+)?)", strategy)
    fixed_offset = find_value(r"\boffset=([-+]?\d+(?:\.\d+)?)", strategy)
    lookahead_y = find_value(r"\by=([-+]?\d+(?:\.\d+)?)", strategy)
    lookahead_idx = find_value(r"\bidx=([-+]?\d+)", strategy)

    sent_target_x = match.group("sent_target_x")
    line_target_x = match.group("line_target_x")
    compensation = ""
    if quad_off != "":
        compensation = quad_off
    elif fixed_offset != "":
        compensation = fixed_offset

    return {
        "fid": match.group("fid"),
        "fps": match.group("fps"),
        "line_target_x": to_number(line_target_x),
        "sent_target_x": to_number(sent_target_x),
        "normal_target_x": to_number(normal_target),
        "compensation": to_number(compensation),
        "quad_err": to_number(quad_err),
        "quad_off": to_number(quad_off),
        "fixed_offset": to_number(fixed_offset),
        "ocr_busy_target": to_number(ocr_busy_target),
        "mode": to_number(mode),
        "lookahead_y": to_number(lookahead_y),
        "lookahead_idx": to_number(lookahead_idx),
        "strategy": strategy,
    }


def make_main_command(args):
    main_script = Path(args.main_script)
    main_args = list(args.main_args)
    if (
        not args.no_force_print_every
        and "--print-every" not in main_args
        and not any(item.startswith("--print-every=") for item in main_args)
    ):
        main_args = ["--print-every", "1"] + main_args
    return [args.python, "-u", str(main_script)] + main_args


def main():
    args = parse_args()
    csv_path = Path(args.csv) if args.csv else default_csv_path()
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "time",
        "elapsed_s",
        "fid",
        "fps",
        "line_target_x",
        "sent_target_x",
        "normal_target_x",
        "compensation",
        "quad_err",
        "quad_off",
        "fixed_offset",
        "ocr_busy_target",
        "mode",
        "lookahead_y",
        "lookahead_idx",
        "strategy",
        "raw_line",
    ]

    command = make_main_command(args)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    print(f"[LOGGER] csv={csv_path}", flush=True)
    print(f"[LOGGER] command={' '.join(command)}", flush=True)

    start_t = time.time()
    proc = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
        cwd=str(Path(args.main_script).resolve().parent),
    )

    with csv_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        csv_file.flush()

        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\n")
                print(line, flush=True)
                parsed = parse_debug_line(line)
                if parsed is None:
                    continue
                row = {
                    "time": datetime.now().isoformat(timespec="milliseconds"),
                    "elapsed_s": round(time.time() - start_t, 3),
                    "raw_line": line,
                }
                row.update(parsed)
                writer.writerow(row)
                csv_file.flush()
        except KeyboardInterrupt:
            print("[LOGGER] stopping main program...", flush=True)
            proc.send_signal(signal.SIGINT)
        finally:
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=3.0)

    print(f"[LOGGER] saved={csv_path}", flush=True)
    return proc.returncode if proc.returncode is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
