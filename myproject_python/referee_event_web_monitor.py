#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fetch SmartCar referee events and show them on a local web page.

Run on OrangePi:
    cd /home/orangepi/Desktop/417work/myproject_python
    python3 referee_event_web_monitor.py

Open on your PC:
    http://10.255.21.154:8091/events
"""

import argparse
import html
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


DEFAULT_JUDGE_HOST = "10.255.21.154"


def parse_args():
    parser = argparse.ArgumentParser(description="SmartCar referee event web monitor.")
    parser.add_argument("--judge-host", default=DEFAULT_JUDGE_HOST)
    parser.add_argument("--judge-port", type=int, default=5000)
    parser.add_argument("--request-timeout", type=float, default=3.0)
    parser.add_argument("--poll-interval", type=float, default=0.5)
    parser.add_argument("--max-events", type=int, default=300)
    parser.add_argument("--web-host", default="0.0.0.0")
    parser.add_argument("--web-port", type=int, default=8091)
    parser.add_argument("--web-path", default="/events")
    return parser.parse_args()


class RefereeEventState:
    def __init__(self, max_events=300):
        self.max_events = max(1, int(max_events))
        self.lock = threading.Lock()
        self.current_filename = ""
        self.current_match_date = ""
        self.total_events = 0
        self.event_count = 0
        self.events = deque(maxlen=self.max_events)
        self.status = "starting"
        self.last_error = ""
        self.last_update = ""

    def set_status(self, status, error=""):
        with self.lock:
            self.status = status
            self.last_error = str(error or "")
            self.last_update = time.strftime("%H:%M:%S")

    def reset_record(self, record):
        with self.lock:
            self.current_filename = str(record.get("filename", ""))
            self.current_match_date = str(record.get("match_date", ""))
            self.total_events = int(record.get("total_events", 0) or 0)
            self.event_count = 0
            self.events.clear()
            self.status = "record_changed"
            self.last_error = ""
            self.last_update = time.strftime("%H:%M:%S")

    def add_events(self, record, events):
        with self.lock:
            self.current_filename = str(record.get("filename", self.current_filename))
            self.current_match_date = str(record.get("match_date", self.current_match_date))
            self.total_events = int(record.get("total_events", len(events)) or len(events))
            self.event_count = len(events)
            for event in events:
                self.events.append(event)
            self.status = "ok"
            self.last_error = ""
            self.last_update = time.strftime("%H:%M:%S")

    def snapshot(self):
        with self.lock:
            return {
                "current_filename": self.current_filename,
                "current_match_date": self.current_match_date,
                "total_events": self.total_events,
                "event_count": self.event_count,
                "events": list(self.events),
                "status": self.status,
                "last_error": self.last_error,
                "last_update": self.last_update,
                "max_events": self.max_events,
            }


def fetch_json(url, timeout):
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
        charset = resp.headers.get_content_charset() or "utf-8"
        return json.loads(resp.read().decode(charset, errors="replace"))


def event_title(event):
    event_type = event.get("type", "?")
    message = event.get("message", "")
    return f"[{event_type}] {message}"


def event_meta(event):
    parts = [
        f"#{event.get('index', '?')}",
        str(event.get("time_str", "")),
        f"经过 {event.get('elapsed_seconds', '?')}s",
        f"ID: {event.get('obj_id', '')}",
    ]
    return " | ".join(part for part in parts if part)


class RefereePoller(threading.Thread):
    def __init__(self, state, args):
        super().__init__(daemon=True)
        self.state = state
        self.args = args
        self.stop_event = threading.Event()
        self.records_url = f"http://{args.judge_host}:{args.judge_port}/api/match_records"
        self.file_url = f"http://{args.judge_host}:{args.judge_port}/api/match_record/{{filename}}"

    def run(self):
        while not self.stop_event.is_set():
            try:
                self.poll_once()
            except Exception as exc:
                self.state.set_status("error", exc)
            self.stop_event.wait(float(self.args.poll_interval))

    def stop(self):
        self.stop_event.set()

    def poll_once(self):
        response = fetch_json(self.records_url, self.args.request_timeout)
        records = response.get("records") or []
        if not records:
            self.state.set_status("no_records")
            return

        latest_record = records[0]
        filename = latest_record.get("filename")
        if not filename:
            self.state.set_status("bad_record", "latest record has no filename")
            return

        snapshot = self.state.snapshot()
        if filename != snapshot["current_filename"]:
            print("\n" + "=" * 40, flush=True)
            print(f"当前文件: {filename}", flush=True)
            print(f"时间: {latest_record.get('match_date', '')}", flush=True)
            print("=" * 40 + "\n", flush=True)
            self.state.reset_record(latest_record)
            snapshot = self.state.snapshot()

        latest_total = int(latest_record.get("total_events", 0) or 0)
        if latest_total <= int(snapshot["event_count"]):
            self.state.set_status("ok")
            return

        file_response = fetch_json(
            self.file_url.format(filename=urllib.parse.quote(str(filename))),
            self.args.request_timeout,
        )
        events = ((file_response.get("data") or {}).get("events") or [])
        old_count = int(snapshot["event_count"])
        if len(events) < old_count:
            old_count = 0

        new_events = events[old_count:]
        for event in new_events:
            print(event_title(event), flush=True)
            print(event_meta(event), flush=True)
            for key, value in (event.get("data") or {}).items():
                print(f"{key}: {value}", flush=True)
            print("\n" + "=" * 40 + "\n", flush=True)

        self.state.add_events(latest_record, new_events)


def render_event(event):
    data = event.get("data") or {}
    data_rows = []
    for key, value in data.items():
        data_rows.append(
            "<div><span class='key'>{}</span><span>{}</span></div>".format(
                html.escape(str(key)),
                html.escape(str(value)),
            )
        )

    return """
    <article class="event-card">
      <div class="event-title">{title}</div>
      <div class="event-meta">{meta}</div>
      <div class="event-data">{data}</div>
    </article>
    """.format(
        title=html.escape(event_title(event)),
        meta=html.escape(event_meta(event)),
        data="".join(data_rows) or "<div class='muted'>无附加数据</div>",
    )


def render_page(snapshot, args):
    events = list(reversed(snapshot["events"]))
    event_html = "\n".join(render_event(event) for event in events)
    if not event_html:
        event_html = "<div class='empty'>暂无裁判事件</div>"

    status_text = snapshot["status"]
    if snapshot["last_error"]:
        status_text += f": {snapshot['last_error']}"

    return """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="refresh" content="1">
  <title>裁判事件监视器</title>
  <style>
    :root {{ color-scheme: dark; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #0d1117;
      color: #e6edf3;
    }}
    header {{
      position: sticky;
      top: 0;
      z-index: 2;
      padding: 14px 18px;
      background: rgba(13, 17, 23, 0.96);
      border-bottom: 1px solid #263241;
    }}
    h1 {{ margin: 0 0 8px; font-size: 20px; }}
    .stats {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      color: #9fb0c3;
      font-size: 14px;
    }}
    .pill {{
      padding: 5px 9px;
      border: 1px solid #263241;
      border-radius: 6px;
      background: #111927;
    }}
    main {{ padding: 16px; max-width: 980px; margin: 0 auto; }}
    .event-card {{
      border: 1px solid #263241;
      border-radius: 8px;
      padding: 12px 14px;
      margin-bottom: 12px;
      background: #111927;
    }}
    .event-title {{ font-weight: 700; font-size: 17px; color: #58a6ff; }}
    .event-meta {{ margin-top: 6px; color: #b8c4d4; font-size: 14px; }}
    .event-data {{ margin-top: 10px; display: grid; gap: 6px; }}
    .event-data div {{
      display: grid;
      grid-template-columns: minmax(90px, 180px) 1fr;
      gap: 8px;
      font-size: 14px;
    }}
    .key {{ color: #f2cc60; }}
    .empty {{ color: #9fb0c3; padding: 36px; text-align: center; }}
    .muted {{ color: #7d8998; }}
  </style>
</head>
<body>
  <header>
    <h1>裁判事件监视器</h1>
    <div class="stats">
      <span class="pill">状态: {status}</span>
      <span class="pill">文件: {filename}</span>
      <span class="pill">比赛时间: {match_date}</span>
      <span class="pill">事件: {event_count}/{total_events}</span>
      <span class="pill">更新: {last_update}</span>
      <span class="pill">来源: {judge_host}:{judge_port}</span>
    </div>
  </header>
  <main>{events}</main>
</body>
</html>
""".format(
        status=html.escape(status_text),
        filename=html.escape(snapshot["current_filename"] or "无"),
        match_date=html.escape(snapshot["current_match_date"] or "无"),
        event_count=int(snapshot["event_count"]),
        total_events=int(snapshot["total_events"]),
        last_update=html.escape(snapshot["last_update"] or "无"),
        judge_host=html.escape(str(args.judge_host)),
        judge_port=int(args.judge_port),
        events=event_html,
    )


class WebServer:
    def __init__(self, state, args):
        self.state = state
        self.args = args
        self.host = str(args.web_host or "0.0.0.0")
        self.port = int(args.web_port)
        self.path = str(args.web_path or "/events")
        if not self.path.startswith("/"):
            self.path = "/" + self.path
        self.httpd = None
        self.thread = None

    def start(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                route = self.path.split("?", 1)[0]
                if route not in ("/", owner.path):
                    self.send_error(404)
                    return
                body = render_page(owner.state.snapshot(), owner.args).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None
        if self.thread is not None:
            self.thread.join(timeout=1.0)
            self.thread = None

    def public_url(self):
        host = "10.255.21.154" if self.host in ("", "0.0.0.0") else self.host
        return f"http://{host}:{self.port}{self.path}"


def main():
    args = parse_args()
    state = RefereeEventState(max_events=args.max_events)
    poller = RefereePoller(state, args)
    server = WebServer(state, args)

    server.start()
    poller.start()
    print(f"[INFO] Judge API: http://{args.judge_host}:{args.judge_port}", flush=True)
    print(f"[INFO] Web page : {server.public_url()}", flush=True)

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[INFO] stopping", flush=True)
    finally:
        poller.stop()
        server.stop()


if __name__ == "__main__":
    main()
