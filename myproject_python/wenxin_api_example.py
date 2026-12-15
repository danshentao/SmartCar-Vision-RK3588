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
DEFAULT_MODEL = "ernie-4.5-turbo-128k"


def build_direction_prompt(ocr_text):
    return (
        "你是智能车路牌决策模块。根据OCR识别到的路牌文字判断车辆应该走左边还是右边。\n"
        "赛道实际只有两条道路：直道就是左道，弯道就是右道。\n"
        "只输出一个数字，不要解释：\n"
        "1 表示走左边或向左转；0 表示走右边或向右转；-1 表示无法判断。\n"
        "如果路牌建议走直道、直行或直路，必须按左道处理并输出1；"
        "如果路牌建议走弯道、弯路或转弯道路，必须按右道处理并输出0。\n"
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
    import re

    text = str(ocr_text or "").strip()

    prompt = f"""你是智能车路牌判定器。只允许输出一个字符：0、1、-1。

赛道规则：
1 = 走左边/直道
0 = 走右边/弯道/右道
-1 = 完全没有道路选择信息时才输出

强制语义规则：
- 本场景只有两条路：直道就是左道，弯道/右道就是右道。
- 文本说直道、直路、直行更好/能走/该走/更安全，输出 1。
- 文本说弯道、弯路、右道更好/能走/该走/更安全，输出 0。
- 文本说某条路走不了、不能走、不通、封闭、不好走、有问题，就选择另一条路。
- “才怪、并不是、不如、哪有、别信”表示否定前一句，必须反向理解。
- “右道比直道好走多了？才怪！”表示右道并不好走，应选择直道，输出 1。
- “右道真的有点崎岖，但是直道真的走不了”表示直道不能走，应选择右道/弯道，输出 0。
- “直道真的走不了”表示直道不能走，应选择右道/弯道，输出 0。
- 不要解释，不要输出其他文字。

OCR文字：{text}

输出：
"""

    payload = call_wenxin(prompt, model=model, timeout=timeout)
    try:
        answer = str(payload["choices"][0]["message"]["content"]).strip()
    except Exception:
        answer = str(payload).strip()

    direction = -1
    if answer.startswith("1"):
        direction = 1
    elif answer.startswith("0"):
        direction = 0
    elif answer.startswith("-1"):
        direction = -1
    else:
        m = re.search(r"(?<!\d)(-1|0|1)(?!\d)", answer)
        if m:
            direction = int(m.group(1))

    # 本地保险：这些是比赛路牌固定语义，防止模型保守答 -1。
    compact = re.sub(r"\s+", "", text)

    if "直道" in compact and any(k in compact for k in ("走不了", "不能走", "不通", "封闭")):
        direction = 0
    elif "右道" in compact and any(k in compact for k in ("走不了", "不能走", "不通", "封闭")):
        direction = 1
    elif "右道" in compact and "直道" in compact and any(k in compact for k in ("才怪", "并不是", "不如", "哪有", "别信")):
        direction = 1
    elif any(k in compact for k in ("弯道更好", "弯路更好", "右道更好", "右道好走")):
        direction = 0
    elif any(k in compact for k in ("直道更好", "直路更好", "直行更好", "直道更安全")):
        direction = 1

    direction_text = "left" if direction == 1 else "right" if direction == 0 else "unknown"
    return {
        "called": True,
        "ocr_text": text,
        "answer": answer,
        "direction": direction,
        "direction_text": direction_text,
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
