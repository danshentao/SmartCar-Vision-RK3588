#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Web OCR trigger for the current AR feed frame.

Run on OrangePi:
    cd /home/orangepi/Desktop/417work/myproject_python
    python3 ocr_direction_web.py

Open:
    http://10.255.21.154:8092/
"""

import argparse
import html
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


DEFAULT_PROJECT_DIR = Path("/home/orangepi/Desktop/417work/myproject_python")
DEFAULT_PPOCR_DIR = Path("/home/orangepi/ppocr_clean")
DEFAULT_FEED_URL = "http://10.255.21.154:8080/ar_feed"


def parse_args():
    parser = argparse.ArgumentParser(description="OCR current ar_feed frame and judge left/right.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--feed-url", default=DEFAULT_FEED_URL)
    parser.add_argument("--project-dir", default=str(DEFAULT_PROJECT_DIR))
    parser.add_argument("--ppocr-dir", default=str(DEFAULT_PPOCR_DIR))
    parser.add_argument("--timeout", type=float, default=35.0)
    return parser.parse_args()


def read_first_jpeg_from_stream(url, timeout=5.0, max_bytes=8 * 1024 * 1024):
    deadline = time.time() + float(timeout)
    data = bytearray()
    request = urllib.request.Request(url, headers={"User-Agent": "ocr-direction-web/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        while time.time() < deadline and len(data) < max_bytes:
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


class OcrDirectionServer:
    def __init__(self, args):
        self.args = args
        self.project_dir = Path(args.project_dir)
        self.ppocr_dir = Path(args.ppocr_dir)
        self.work_dir = self.project_dir / "ocr_web_work"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.latest_frame = self.work_dir / "latest_ocr_frame.jpg"
        self.lock = threading.Lock()
        self.last_result = {
            "ok": False,
            "message": "还没有识别",
            "ocr_text": "",
            "direction": -1,
            "direction_text": "未识别",
            "raw_output": "",
            "timestamp": None,
            "elapsed_ms": 0,
        }

    def public_url(self):
        host = "10.255.21.154" if self.args.host in ("", "0.0.0.0") else self.args.host
        return f"http://{host}:{int(self.args.port)}/"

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
                }
            finally:
                if image_path is not None:
                    try:
                        image_path.unlink(missing_ok=True)
                    except Exception:
                        pass
            self.last_result = result
            return result

    def page_html(self):
        r = self.last_result
        status_class = "ok" if r.get("ok") else "bad"
        frame_tag = ""
        if self.latest_frame.exists():
            frame_tag = f"<img src='/latest_frame.jpg?t={int(time.time())}' alt='latest frame'>"
        return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>OCR 方向识别</title>
  <style>
    body {{
      margin: 0;
      background: #10131a;
      color: #eef3ff;
      font-family: Arial, "Microsoft YaHei", sans-serif;
    }}
    main {{
      max-width: 980px;
      margin: 0 auto;
      padding: 28px 20px 42px;
    }}
    h1 {{
      margin: 0 0 18px;
      font-size: 28px;
      font-weight: 800;
    }}
    .bar {{
      display: flex;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 18px;
    }}
    button {{
      border: 0;
      background: #18a7ff;
      color: #fff;
      font-size: 20px;
      font-weight: 800;
      padding: 12px 30px;
      border-radius: 8px;
      cursor: pointer;
    }}
    button:disabled {{
      opacity: 0.55;
      cursor: wait;
    }}
    .pill {{
      color: #9fb0c9;
      font-size: 14px;
    }}
    .panel {{
      border: 1px solid #263348;
      border-radius: 8px;
      padding: 18px;
      margin: 14px 0;
      background: #151b26;
    }}
    .ok {{ color: #1fe673; }}
    .bad {{ color: #ff6b73; }}
    .result {{
      font-size: 22px;
      line-height: 1.6;
    }}
    pre {{
      white-space: pre-wrap;
      word-break: break-word;
      color: #ced7e8;
      background: #0b0f17;
      border-radius: 6px;
      padding: 12px;
      max-height: 360px;
      overflow: auto;
    }}
    img {{
      display: block;
      width: 100%;
      max-height: 520px;
      object-fit: contain;
      background: #05070b;
      border-radius: 8px;
    }}
  </style>
</head>
<body>
<main>
  <h1>OCR 方向识别</h1>
  <div class="bar">
    <button id="recognizeBtn">识别</button>
    <span class="pill">画面来源: {html.escape(self.args.feed_url)}</span>
  </div>
  <section class="panel result">
    <div>状态: <strong id="status" class="{status_class}">{html.escape(str(r.get("message", "")))}</strong></div>
    <div>OCR: <strong id="ocrText">{html.escape(str(r.get("ocr_text", "")))}</strong></div>
    <div>判断: <strong id="directionText">{html.escape(str(r.get("direction_text", "")))}</strong>
      <span id="directionValue">({html.escape(str(r.get("direction", "")))})</span>
    </div>
    <div class="pill" id="meta">时间: {html.escape(str(r.get("timestamp", "")))} | 耗时: {html.escape(str(r.get("elapsed_ms", 0)))} ms</div>
  </section>
  <section class="panel" id="framePanel">{frame_tag}</section>
  <section class="panel">
    <h2>原始输出</h2>
    <pre id="rawOutput">{html.escape(str(r.get("raw_output", "")))}</pre>
  </section>
</main>
<script>
const btn = document.getElementById('recognizeBtn');
btn.addEventListener('click', async () => {{
  btn.disabled = true;
  btn.textContent = '识别中...';
  document.getElementById('status').textContent = '正在抓取当前帧并运行 OCR';
  try {{
    const res = await fetch('/recognize', {{ method: 'POST' }});
    const data = await res.json();
    const status = document.getElementById('status');
    status.textContent = data.message || '';
    status.className = data.ok ? 'ok' : 'bad';
    document.getElementById('ocrText').textContent = data.ocr_text || '';
    document.getElementById('directionText').textContent = data.direction_text || '';
    document.getElementById('directionValue').textContent = '(' + data.direction + ')';
    document.getElementById('meta').textContent = '时间: ' + (data.timestamp || '') + ' | 耗时: ' + data.elapsed_ms + ' ms';
    document.getElementById('rawOutput').textContent = data.raw_output || '';
    document.getElementById('framePanel').innerHTML = '<img src="/latest_frame.jpg?t=' + Date.now() + '" alt="latest frame">';
  }} catch (err) {{
    const status = document.getElementById('status');
    status.textContent = String(err);
    status.className = 'bad';
  }} finally {{
    btn.disabled = false;
    btn.textContent = '识别';
  }}
}});
</script>
</body>
</html>"""


def make_handler(server_state):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, data, code=200):
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            route = self.path.split("?", 1)[0]
            if route in ("/", "/index.html"):
                body = server_state.page_html().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if route == "/latest_frame.jpg" and server_state.latest_frame.exists():
                body = server_state.latest_frame.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if route == "/result":
                self._send_json(server_state.last_result)
                return
            self.send_error(404)

        def do_POST(self):
            route = self.path.split("?", 1)[0]
            if route != "/recognize":
                self.send_error(404)
                return
            self._send_json(server_state.recognize())

    return Handler


def main():
    args = parse_args()
    state = OcrDirectionServer(args)
    httpd = ThreadingHTTPServer((args.host, int(args.port)), make_handler(state))
    print(f"[INFO] OCR direction web: {state.public_url()}", flush=True)
    print(f"[INFO] AR feed: {args.feed_url}", flush=True)
    print(f"[INFO] PPOCR dir: {state.ppocr_dir}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        print("[INFO] OCR direction web stopped", flush=True)


if __name__ == "__main__":
    main()
