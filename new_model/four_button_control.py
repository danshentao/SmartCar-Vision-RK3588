#!/usr/bin/env python3
"""
Four-button Web controller compatible with the X-Verse /api/sim_control payload.

Run on the Orange Pi:
  python3 four_button_control.py --host 0.0.0.0 --port 9010

If you want this page to forward commands to an existing WebUI backend:
  python3 four_button_control.py --host 0.0.0.0 --port 9010 --target-base http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no" />
  <title>四按钮遥控</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #07111f;
      --panel: #101b2d;
      --panel-2: #0c2630;
      --line: #1a8ca4;
      --text: #e7eef8;
      --muted: #8fa1b7;
      --green: #08ff4a;
      --red: #e8364c;
      --blue: #1494e8;
    }
    * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: Arial, "Microsoft YaHei", sans-serif;
      background:
        linear-gradient(rgba(20,148,232,0.06) 1px, transparent 1px),
        linear-gradient(90deg, rgba(20,148,232,0.06) 1px, transparent 1px),
        var(--bg);
      background-size: 40px 40px;
      color: var(--text);
      overflow: hidden;
      touch-action: none;
    }
    .page {
      min-height: 100vh;
      display: grid;
      grid-template-rows: auto 1fr auto;
      padding: 22px;
      gap: 16px;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
    }
    h1 {
      margin: 0;
      font-size: clamp(22px, 4vw, 34px);
      letter-spacing: 0;
    }
    .pill {
      border: 1px solid var(--line);
      color: var(--green);
      padding: 8px 12px;
      border-radius: 6px;
      background: rgba(0,0,0,0.22);
      font-family: Consolas, monospace;
      white-space: nowrap;
    }
    .stage {
      position: relative;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: rgba(12, 18, 31, 0.88);
      min-height: 430px;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
    }
    .hud {
      text-align: center;
      display: grid;
      gap: 14px;
      color: var(--muted);
      padding: 18px;
      max-width: 620px;
    }
    .hud strong {
      color: var(--green);
      font-size: 24px;
    }
    .readout {
      font-family: Consolas, monospace;
      font-size: clamp(18px, 3vw, 28px);
      color: var(--text);
      word-spacing: 12px;
    }
    .controls {
      position: absolute;
      inset: 0;
      pointer-events: none;
    }
    .pad {
      position: absolute;
      bottom: 34px;
      display: grid;
      gap: 16px;
      pointer-events: auto;
    }
    .pad-left {
      left: clamp(20px, 5vw, 70px);
      grid-template-rows: repeat(2, minmax(92px, 1fr));
    }
    .pad-right {
      right: clamp(20px, 5vw, 70px);
      grid-template-columns: repeat(2, minmax(92px, 1fr));
      align-items: center;
    }
    button.ctrl {
      width: clamp(92px, 17vw, 150px);
      height: clamp(92px, 17vw, 150px);
      border: 1px solid rgba(20, 148, 232, 0.95);
      border-radius: 8px;
      background: linear-gradient(180deg, #163b4c, #0a2730);
      color: var(--text);
      font-size: clamp(18px, 3vw, 28px);
      font-weight: 800;
      box-shadow: 0 10px 26px rgba(0, 0, 0, 0.36);
      cursor: pointer;
      user-select: none;
      touch-action: none;
    }
    button.ctrl span {
      display: block;
      margin-bottom: 6px;
      font-size: clamp(28px, 5vw, 48px);
      line-height: 1;
    }
    button.ctrl:active,
    button.ctrl.active {
      transform: translateY(2px) scale(0.98);
      background: linear-gradient(180deg, #0c7c57, #064434);
      border-color: var(--green);
      color: var(--green);
    }
    .bar {
      display: grid;
      grid-template-columns: 1fr 1fr auto;
      gap: 14px;
      align-items: center;
      padding: 14px;
      border: 1px solid rgba(26, 140, 164, 0.6);
      border-radius: 8px;
      background: var(--panel);
    }
    label {
      display: grid;
      grid-template-columns: auto 1fr auto;
      gap: 10px;
      align-items: center;
      color: var(--text);
    }
    input[type="range"] { width: 100%; accent-color: var(--blue); }
    .stop {
      border: 0;
      border-radius: 8px;
      background: var(--red);
      color: #fff;
      font-weight: 800;
      padding: 13px 18px;
      cursor: pointer;
    }
    @media (max-width: 760px) {
      .page { padding: 14px; }
      .stage { min-height: 520px; }
      .hud { align-self: start; margin-top: 16px; }
      .pad { bottom: 22px; }
      .pad-right {
        grid-template-columns: 1fr;
        grid-template-rows: repeat(2, minmax(88px, 1fr));
      }
      .bar { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <main class="page">
    <header>
      <h1>四按钮遥控</h1>
      <div class="pill" id="net">READY</div>
    </header>

    <section class="stage">
      <div class="hud">
        <strong id="mode">遥控已就绪</strong>
        <div class="readout" id="status">X: 0.00 Y: 0.00 Z: 0.00 YAW: 0.0°</div>
        <div>左边控制前进/后退，右边控制方向。按住持续发送，松开停止。</div>
      </div>

      <div class="controls">
        <div class="pad pad-left" aria-label="前进后退">
          <button class="ctrl" data-key="w" data-kind="move"><span>↑</span>前进</button>
          <button class="ctrl" data-key="s" data-kind="move"><span>↓</span>后退</button>
        </div>
        <div class="pad pad-right" aria-label="左右转向">
          <button class="ctrl" data-key="a" data-kind="turn"><span>←</span>左转</button>
          <button class="ctrl" data-key="d" data-kind="turn"><span>→</span>右转</button>
        </div>
      </div>
    </section>

    <section class="bar">
      <label>速度
        <input id="speed" type="range" min="0.01" max="0.30" step="0.01" value="0.05">
        <output id="speedOut">0.05</output>
      </label>
      <label>转向
        <input id="turn" type="range" min="0.5" max="20" step="0.5" value="5.0">
        <output id="turnOut">5.0</output>
      </label>
      <button class="stop" id="init">初始化/停止</button>
    </section>
  </main>

  <script>
    const statusEl = document.getElementById('status');
    const netEl = document.getElementById('net');
    const speed = document.getElementById('speed');
    const turn = document.getElementById('turn');
    const speedOut = document.getElementById('speedOut');
    const turnOut = document.getElementById('turnOut');
    let repeatTimer = null;
    let activeButton = null;

    function syncLabels() {
      speedOut.textContent = Number(speed.value).toFixed(2);
      turnOut.textContent = Number(turn.value).toFixed(1);
    }
    speed.oninput = syncLabels;
    turn.oninput = syncLabels;
    syncLabels();

    async function sendControl(key) {
      const payload = { key };
      if (key === 'w' || key === 's') payload.val = Number(speed.value);
      if (key === 'a' || key === 'd') payload.turn_val = Number(turn.value);
      try {
        const resp = await fetch('/api/sim_control', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await resp.json();
        if (!data.success) {
          netEl.textContent = data.error || 'ERROR';
          netEl.style.color = '#ff4d4f';
          return;
        }
        netEl.textContent = 'OK';
        netEl.style.color = 'var(--green)';
        if (data.pos) {
          const yaw = data.yaw ?? 0;
          statusEl.textContent = `X: ${data.pos[0].toFixed(2)} Y: ${data.pos[1].toFixed(2)} Z: ${data.pos[2].toFixed(2)} YAW: ${yaw.toFixed(1)}°`;
        }
      } catch (err) {
        netEl.textContent = 'OFFLINE';
        netEl.style.color = '#ff4d4f';
      }
    }

    function startPress(btn) {
      stopPress();
      activeButton = btn;
      btn.classList.add('active');
      const key = btn.dataset.key;
      sendControl(key);
      repeatTimer = setInterval(() => sendControl(key), 80);
    }

    function stopPress() {
      if (repeatTimer) clearInterval(repeatTimer);
      repeatTimer = null;
      if (activeButton) activeButton.classList.remove('active');
      activeButton = null;
    }

    document.querySelectorAll('button.ctrl').forEach(btn => {
      btn.addEventListener('pointerdown', e => { e.preventDefault(); startPress(btn); });
      btn.addEventListener('pointerup', stopPress);
      btn.addEventListener('pointercancel', stopPress);
      btn.addEventListener('pointerleave', stopPress);
    });

    document.getElementById('init').onclick = () => {
      stopPress();
      sendControl('init_app_system');
    };

    document.addEventListener('keydown', e => {
      const key = e.key.toLowerCase();
      if (!['w', 'a', 's', 'd'].includes(key)) return;
      const btn = document.querySelector(`button.ctrl[data-key="${key}"]`);
      if (btn && !repeatTimer) startPress(btn);
    });
    document.addEventListener('keyup', stopPress);
  </script>
</body>
</html>
"""


class ControlState:
    def __init__(self) -> None:
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.yaw = 0.0
        self.seq = 0

    def apply(self, payload: dict) -> dict:
        key = str(payload.get("key", "")).lower()
        val = float(payload.get("val", 0.05) or 0.05)
        turn_val = float(payload.get("turn_val", 5.0) or 5.0)

        if key == "init_app_system":
            self.x = self.y = self.z = self.yaw = 0.0
        elif key == "w":
            self.x += math.sin(math.radians(self.yaw)) * val
            self.z += math.cos(math.radians(self.yaw)) * val
        elif key == "s":
            self.x -= math.sin(math.radians(self.yaw)) * val
            self.z -= math.cos(math.radians(self.yaw)) * val
        elif key == "a":
            self.yaw = (self.yaw - turn_val) % 360
        elif key == "d":
            self.yaw = (self.yaw + turn_val) % 360
        elif key == "set_x":
            self.x = val
        elif key == "set_y":
            self.y = val
        elif key == "set_z":
            self.z = val
        elif key == "set_yaw":
            self.yaw = val % 360

        self.seq += 1
        return {
            "success": True,
            "pos": [self.x, self.y, self.z],
            "yaw": self.yaw,
            "seq": self.seq,
            "timestamp": time.time(),
        }


def make_handler(target_base: str | None):
    state = ControlState()

    class Handler(BaseHTTPRequestHandler):
        server_version = "FourButtonControl/1.0"

        def log_message(self, fmt: str, *args) -> None:
            print("[%s] %s" % (self.log_date_time_string(), fmt % args))

        def send_json(self, obj: dict, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/status":
                self.send_json({"success": True, "running": True})
                return
            self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/api/sim_control":
                self.send_error(404)
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                self.send_json({"success": False, "error": "invalid json"}, 400)
                return

            if target_base:
                try:
                    req = urllib.request.Request(
                        target_base.rstrip("/") + "/api/sim_control",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=2.0) as resp:
                        data = resp.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                except (urllib.error.URLError, TimeoutError) as exc:
                    self.send_json({"success": False, "error": f"forward failed: {exc}"}, 502)
                    return

            self.send_json(state.apply(payload))

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9010)
    parser.add_argument("--target-base", default=None, help="Existing WebUI base URL, for example http://127.0.0.1:8080")
    args = parser.parse_args()

    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(args.target_base))
    print(f"Four-button control page: http://{args.host}:{args.port}")
    if args.target_base:
        print(f"Forwarding /api/sim_control to: {args.target_base.rstrip('/')}/api/sim_control")
    else:
        print("No --target-base set; using local simulated position/yaw.")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
