#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Terminal OCR trigger for the current AR feed frame.

Run on OrangePi:
    cd /home/orangepi/Desktop/417work/myproject_python
    python3 ocr_stream_terminal.py

Loop mode:
    python3 ocr_stream_terminal.py --loop --interval 3
"""

import argparse
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
import urllib.request


DEFAULT_PROJECT_DIR = Path("/home/orangepi/Desktop/417work/myproject_python")
DEFAULT_FEED_URL = "http://10.255.21.154:8080/ar_feed"
DEFAULT_PPOCR_DIR = Path("/home/orangepi/ppocr_clean")


def parse_args():
    parser = argparse.ArgumentParser(description="OCR current ar_feed frame and print left/right.")
    parser.add_argument("--feed-url", default=DEFAULT_FEED_URL)
    parser.add_argument("--project-dir", default=str(DEFAULT_PROJECT_DIR))
    parser.add_argument("--ppocr-dir", default=str(DEFAULT_PPOCR_DIR))
    parser.add_argument("--timeout", type=float, default=35.0)
    parser.add_argument("--loop", action="store_true", help="keep recognizing frames")
    parser.add_argument("--interval", type=float, default=3.0, help="seconds between loop recognitions")
    return parser.parse_args()


def read_first_jpeg_from_stream(url, timeout=5.0, max_bytes=8 * 1024 * 1024):
    deadline = time.time() + float(timeout)
    data = bytearray()
    request = urllib.request.Request(url, headers={"User-Agent": "ocr-stream-terminal/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        while time.time() < deadline and len(data) < int(max_bytes):
            chunk = response.read(8192)
            if not chunk:
                break
            data.extend(chunk)
            start = data.find(b"\xff\xd8")
            if start < 0:
                if len(data) > 65536:
                    del data[:-2]
                continue
            end = data.find(b"\xff\xd9", start + 2)
            if end >= 0:
                return bytes(data[start : end + 2])
    raise RuntimeError(f"could not capture JPEG frame from {url}")


def parse_ppocr_output(output):
    ocr_text = ""
    direction = -1
    direction_text = "未能判断"

    match = re.search(r"提取结果:\s*(.*)", output)
    if match:
        ocr_text = match.group(1).strip()

    match = re.search(r"输出:\s*(-?\d+)", output)
    if match:
        direction = int(match.group(1))

    if direction == 1:
        direction_text = "向左"
    elif direction == 0:
        direction_text = "向右"

    return {
        "ocr_text": ocr_text,
        "direction": direction,
        "direction_text": direction_text,
    }


class OcrDirectionTerminal:
    def __init__(self, args):
        self.args = args
        self.project_dir = Path(args.project_dir)
        self.ppocr_dir = Path(args.ppocr_dir)
        self.work_dir = self.project_dir / "ocr_web_work"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.latest_frame = self.work_dir / "latest_ocr_frame.jpg"
        self.lock = threading.Lock()

    def capture_frame(self):
        jpeg = read_first_jpeg_from_stream(self.args.feed_url, timeout=5.0)
        tmp = tempfile.NamedTemporaryFile(
            prefix="ocr_frame_",
            suffix=".jpg",
            dir=str(self.work_dir),
            delete=False,
        )
        try:
            with tmp:
                tmp.write(jpeg)
            self.latest_frame.write_bytes(jpeg)
            return Path(tmp.name)
        except Exception:
            try:
                Path(tmp.name).unlink(missing_ok=True)
            except Exception:
                pass
            raise

    def run_ppocr_cpp(self, image_path):
        command = (
            "source fastdeploy_cpp_sdk/fastdeploy_init.sh >/dev/null && "
            "./build/ppocr_demo "
            "models/ch_PP-OCRv3_det_infer "
            "models/ch_ppocr_mobile_v2.0_cls_infer "
            "models/ch_PP-OCRv3_rec_infer "
            "models/ppocr_keys_v1.txt "
            f"{str(image_path)}"
        )
        result = subprocess.run(
            ["bash", "-lc", command],
            cwd=str(self.ppocr_dir),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=float(self.args.timeout),
        )
        output = result.stdout or ""
        if result.returncode != 0:
            raise RuntimeError(f"ppocr_demo failed with code {result.returncode}\n{output}")
        return output

    def recognize(self):
        with self.lock:
            start_t = time.time()
            image_path = None
            try:
                image_path = self.capture_frame()
                raw_output = self.run_ppocr_cpp(image_path)
                parsed = parse_ppocr_output(raw_output)
                result = {
                    "ok": True,
                    "message": "识别完成",
                    "ocr_text": parsed["ocr_text"],
                    "direction": parsed["direction"],
                    "direction_text": parsed["direction_text"],
                    "raw_output": raw_output,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "elapsed_ms": int((time.time() - start_t) * 1000),
                    "frame_path": str(self.latest_frame),
                }
            except Exception as exc:
                result = {
                    "ok": False,
                    "message": str(exc),
                    "ocr_text": "",
                    "direction": -1,
                    "direction_text": "异常",
                    "raw_output": "",
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "elapsed_ms": int((time.time() - start_t) * 1000),
                    "frame_path": str(self.latest_frame),
                }
            finally:
                if image_path is not None:
                    try:
                        image_path.unlink(missing_ok=True)
                    except Exception:
                        pass
            return result


def print_result(result):
    status = "OK" if result.get("ok") else "ERROR"
    print(
        f"[OCR {status}] {result.get('message', '')} "
        f"time={result.get('timestamp', '')} elapsed={result.get('elapsed_ms', 0)}ms",
        flush=True,
    )
    print(f"ocr_text={result.get('ocr_text', '')}", flush=True)
    print(
        f"direction={result.get('direction', -1)} "
        f"direction_text={result.get('direction_text', '')}",
        flush=True,
    )
    print(f"latest_frame={result.get('frame_path', '')}", flush=True)
    raw_output = (result.get("raw_output") or "").strip()
    if raw_output:
        print("[OCR RAW]", flush=True)
        print(raw_output, flush=True)


def main():
    args = parse_args()
    terminal = OcrDirectionTerminal(args)
    if args.loop:
        while True:
            try:
                print_result(terminal.recognize())
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                print(f"[OCR ERROR] {exc}", flush=True)
            time.sleep(max(0.0, float(args.interval)))
    else:
        print_result(terminal.recognize())


if __name__ == "__main__":
    main()
