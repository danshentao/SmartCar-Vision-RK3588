#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Baidu Qianfan / Wenxin direction-decision helper.

This file intentionally keeps the API key in-code because this car runs as a
standalone field script. It only calls Wenxin when OCR text is non-empty.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.error
import urllib.request


API_URL = "https://qianfan.baidubce.com/v2/chat/completions"
QIANFAN_API_KEY = __import__("os").environ.get("QIANFAN_API_KEY", "")
DEFAULT_MODEL = "ernie-3.5-8k"


def build_direction_prompt(ocr_text):
    return (
        "你是智能车路牌决策模块。根据OCR识别到的路牌文字判断车辆应该走左边还是右边。\n"
        "只输出一个数字，不要解释：\n"
        "1 表示走左边或向左转；0 表示走右边或向右转；-1 表示无法判断。\n"
        "注意：如果文字是“左道封闭/左侧封闭”，应该走右边，输出0；"
        "如果文字是“右道封闭/右侧封闭”，应该走左边，输出1。\n"
        f"OCR文字：{ocr_text}"
    )


def call_wenxin(prompt, model=DEFAULT_MODEL, api_key=None, timeout=30):
    api_key = api_key or QIANFAN_API_KEY
    if not api_key:
        raise RuntimeError("missing QIANFAN_API_KEY")

    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        API_URL,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc


def extract_text(payload):
    choices = payload.get("choices") or []
    if choices:
        message = choices[0].get("message") or {}
        return str(message.get("content", "")).strip()
    return str(payload.get("result", "")).strip()


def parse_direction(answer):
    text = str(answer or "").strip()
    match = re.search(r"-?\d+", text)
    if match:
        value = int(match.group(0))
        if value in (-1, 0, 1):
            return value
    if "右" in text:
        return 0
    if "左" in text:
        return 1
    return -1


def direction_text(direction):
    if int(direction) == 1:
        return "left"
    if int(direction) == 0:
        return "right"
    return "unknown"


def judge_direction_from_ocr_text(ocr_text, model=DEFAULT_MODEL, timeout=30):
    ocr_text = str(ocr_text or "").strip()
    if not ocr_text:
        return {
            "called": False,
            "ocr_text": "",
            "answer": "",
            "direction": -1,
            "direction_text": "unknown",
            "payload": None,
        }

    prompt = build_direction_prompt(ocr_text)
    payload = call_wenxin(prompt, model=model, timeout=timeout)
    answer = extract_text(payload)
    direction = parse_direction(answer)
    return {
        "called": True,
        "ocr_text": ocr_text,
        "answer": answer,
        "direction": direction,
        "direction_text": direction_text(direction),
        "payload": payload,
    }


def main():
    if len(sys.argv) > 1:
        ocr_text = " ".join(sys.argv[1:])
    else:
        ocr_text = ""
    result = judge_direction_from_ocr_text(ocr_text)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()