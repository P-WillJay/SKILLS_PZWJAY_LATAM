# -*- coding: utf-8 -*-
"""
GLM-5.3 PaaS API compatibility & benchmark test suite.

Re-runs the functional test cases and latency benchmarks from the prior
"Model Benchmark Report" (summary.html, run 20260728T181817Z, glm-5.2)
against three new targets:

  1. alibaba-us-east      : Alibaba Cloud MaaS us-east-1, Anthropic-style API, glm-5.3
  2. alibaba-sg-prime     : Alibaba Cloud MaaS ap-southeast-1, OpenAI compatible-mode, glm-5.3-prime
  3. huawei               : Huawei Cloud ModelArts MaaS ap-southeast-1, Anthropic-style API, glm-5.3

Phases (mirroring the original report):
  - functional : 29 cases x 2 repetitions (core + messages categories)
  - sequential : 50 sequential streaming requests (Baloto prompt), TTFB/total latency
  - concurrent : 100 requests at concurrency 30 (Baloto prompt)

Usage:
  python test_suite.py --target huawei --phase functional
  python test_suite.py --target all --phase all
  python test_suite.py --target huawei --phase functional --reps 1 --smoke
"""

import argparse
import base64
import json
import os
import re
import struct
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

RUN_ID = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())

TARGETS = {
    "alibaba-us-east": {
        "style": "anthropic",
        "base": "https://ws-d2mtxf1vlkvacavr.us-east-1.maas.aliyuncs.com/apps/anthropic",
        "key": "",
        "model": "glm-5.3",
        "label": "Alibaba Cloud us-east-1 (Anthropic API) / GLM-5.3",
    },
    "alibaba-sg-prime": {
        "style": "openai",
        "base": "https://ws-drxh9t7e1nrl3u24.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
        "key": "",
        "model": "glm-5.3-prime",
        "label": "Alibaba Cloud ap-southeast-1 (OpenAI compatible-mode) / GLM-5.3 Prime",
    },
    "huawei": {
        "style": "anthropic",
        "base": "https://api-ap-southeast-1.modelarts-maas.com/anthropic",
        "key": "",
        "model": "glm-5.3",
        "label": "Huawei Cloud ModelArts ap-southeast-1 (Anthropic API) / GLM-5.3",
    },
}

BALOTO_PROMPT = (
    "El Baloto es un juego en el que se elige una combinaci贸n de 5 n煤meros del 1 al 43, "
    "sin importar el orden, y un n煤mero adicional del 1 al 16. Si cada apuesta cuesta 9 pesos "
    "y se tiene en cuenta que, como m谩ximo, 3 personas pueden jugar la misma combinaci贸n, "
    "驴de cu谩nto deber铆a ser el premio para que una persona que compre todas las combinaciones "
    "posibles no pierda dinero?"
)

FIRST_BYTE_TIMEOUT_MS = 180000
RESPONSE_DEADLINE_MS = 300000
MAX_RETRIES = 3
RETRY_DELAY_S = 20.0

# Frugal mode: cap request sizes to minimize token consumption.
FRUGAL = False
FRUGAL_MAX_TOKENS_CAP = 1024
FRUGAL_THINKING_BUDGET_CAP = 768


def _apply_frugal(body):
    """Cap max_tokens / thinking budget to limit token usage (frugal mode)."""
    if not FRUGAL or not isinstance(body, dict):
        return body
    mt = body.get("max_tokens")
    if isinstance(mt, int) and mt > FRUGAL_MAX_TOKENS_CAP:
        body["max_tokens"] = FRUGAL_MAX_TOKENS_CAP
    thinking = body.get("thinking")
    if isinstance(thinking, dict) and isinstance(thinking.get("budget_tokens"), int):
        if thinking["budget_tokens"] > FRUGAL_THINKING_BUDGET_CAP:
            thinking["budget_tokens"] = FRUGAL_THINKING_BUDGET_CAP
        if isinstance(body.get("max_tokens"), int) and thinking["budget_tokens"] >= body["max_tokens"]:
            thinking["budget_tokens"] = max(256, body["max_tokens"] - 256)
    return body

# ---------------------------------------------------------------------------
# Minimal PNG decoder (for the multimodal test image, 32x32 RGB, no PIL needed)
# ---------------------------------------------------------------------------

def decode_png_rgb(png_bytes):
    """Decode a non-interlaced RGB (color type 2) PNG. Returns (w, h, rows of (r,g,b))."""
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    pos = 8
    width = height = None
    bit_depth = color_type = None
    idat = b""
    while pos < len(png_bytes):
        (length,) = struct.unpack(">I", png_bytes[pos:pos + 4])
        ctype = png_bytes[pos + 4:pos + 8]
        data = png_bytes[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", data[:10])
        elif ctype == b"IDAT":
            idat += data
        elif ctype == b"IEND":
            break
    assert color_type == 2, f"unsupported color type {color_type}"
    assert bit_depth == 8, f"unsupported bit depth {bit_depth}"
    raw = zlib.decompress(idat)
    bpp = 3
    stride = width * bpp
    rows = []
    prev = bytearray(stride)
    p = 0
    for _ in range(height):
        filt = raw[p]
        p += 1
        line = bytearray(raw[p:p + stride])
        p += stride
        if filt == 1:  # Sub
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 0xFF
        elif filt == 2:  # Up
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif filt == 3:  # Average
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif filt == 4:  # Paeth
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pr) & 0xFF
        rows.append(bytes(line))
        prev = line
    return width, height, rows


MULTIMODAL_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAMklEQVR4nGK5IyLCQEvARFPTRy0YtWDUglEL"
    "Ri0YtWDUglELRi0YtWDUAioCQAAAAP//BJIBR/UiBvwAAAAASUVORK5CYII="
)


def image_color_name():
    """Decode the test PNG and return its dominant color name."""
    w, h, rows = decode_png_rgb(base64.b64decode(MULTIMODAL_PNG_B64))
    counts = {}
    for row in rows:
        for i in range(0, len(row), 3):
            counts[row[i:i + 3]] = counts.get(row[i:i + 3], 0) + 1
    (rgb, _) = max(counts.items(), key=lambda kv: kv[1])
    r, g, b = rgb[0], rgb[1], rgb[2]
    # map to a basic color name
    if r > 200 and g < 100 and b < 100:
        return "red"
    if r > 200 and g > 150 and b < 100:
        return "orange"
    if r > 200 and g > 200 and b < 100:
        return "yellow"
    if r < 100 and g > 180 and b < 100:
        return "green"
    if r < 100 and g < 100 and b > 200:
        return "blue"
    if r < 100 and g < 100 and b < 150:
        return "black"
    if r > 200 and g > 200 and b > 200:
        return "white"
    if r > 150 and g < 100 and b > 150:
        return "purple"
    if r > 150 and g > 100 and b < 100:
        return "brown"
    return f"rgb({r},{g},{b})"


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------

class RateLimiter:
    """Simple token bucket: `rpm` requests per minute with burst."""

    def __init__(self, rpm=150, burst=20):
        self.capacity = float(burst)
        self.tokens = float(burst)
        self.rate = rpm / 60.0
        self.lock = threading.Lock()
        self.updated = time.monotonic()

    def acquire(self):
        while True:
            with self.lock:
                now = time.monotonic()
                self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
                self.updated = now
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                wait = (1.0 - self.tokens) / self.rate
            time.sleep(min(wait, 5.0))


class ApiError(Exception):
    def __init__(self, status, body, message):
        super().__init__(message)
        self.status = status
        self.body = body


class BaseClient:
    def __init__(self, cfg):
        self.cfg = cfg
        self.base = cfg["base"].rstrip("/")
        self.key = cfg["key"]
        self.model = cfg["model"]
        self.style = cfg["style"]
        self.limiter = RateLimiter(rpm=120, burst=20)
        self._local = threading.local()
        self.stats = {"requests": 0, "retries": 0, "rate_limited": 0}
        self._stats_lock = threading.Lock()

    @property
    def session(self):
        """One requests.Session per thread (Session is not fully thread-safe)."""
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
        return self._local.session

    def _bump(self, key):
        with self._stats_lock:
            self.stats[key] += 1

    def _send(self, method, path, payload, stream=False):
        """POST with retry on 429/5xx. Returns (response, ttfb_s, total_s)."""
        headers = self._headers()
        url = self.base + path
        deadline = FIRST_BYTE_TIMEOUT_MS / 1000.0
        for attempt in range(MAX_RETRIES + 1):
            self.limiter.acquire()
            self._bump("requests")
            self._local.req_t0 = time.monotonic()
            start = time.monotonic()
            try:
                if stream:
                    r = self.session.post(url, headers=headers, json=payload, stream=True,
                                           timeout=(deadline, RESPONSE_DEADLINE_MS / 1000.0))
                else:
                    r = self.session.post(url, headers=headers, json=payload,
                                           timeout=(deadline, RESPONSE_DEADLINE_MS / 1000.0))
            except (requests.Timeout, requests.ConnectionError) as e:
                if attempt < MAX_RETRIES:
                    self._bump("retries")
                    time.sleep(RETRY_DELAY_S)
                    continue
                raise ApiError(0, "", f"transport error: {type(e).__name__}: {e}")
            if r.status_code == 429 or r.status_code >= 500:
                if attempt < MAX_RETRIES:
                    self._bump("retries")
                    retry_after = r.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after else RETRY_DELAY_S
                    self._bump("rate_limited")
                    time.sleep(min(delay, 120.0))
                    continue
            return r
        raise ApiError(0, "", "unreachable")

    def _read_stream(self, response):
        """Consume an SSE stream; returns (events, raw_lines, ttfb_event_s, ttfb_content_s, total_s).

        events: list of (event_name_or_None, data_str_or_None, raw_line)
        ttfb_event_s: time from request dispatch to the first SSE line received.
        ttfb_content_s: time from request dispatch to the first content-bearing event
        (first generated token), which is the TTFB definition used by the original report.
        """
        events = []
        raw_lines = []
        timed = []  # (elapsed_s, line)
        ttfb_event = None
        start = getattr(self._local, "req_t0", None) or time.monotonic()
        for raw in response.iter_lines(decode_unicode=True):
            if raw is None:
                continue
            elapsed = time.monotonic() - start
            if ttfb_event is None and raw != "":
                ttfb_event = elapsed
            raw_lines.append(raw)
            timed.append((elapsed, raw))
        total = time.monotonic() - start
        # parse SSE, keeping each data line's elapsed time
        cur_event = None
        for elapsed, line in timed:
            if line.startswith("event:"):
                cur_event = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data = line[len("data:"):].strip()
                events.append((cur_event, data, line))
                cur_event = None
        # first content token: first event that carries generated content
        ttfb_content = None
        for ev, data, raw in events:
            if self._event_has_content(ev, data):
                for elapsed, line in timed:
                    if line is raw:
                        ttfb_content = elapsed
                        break
                break
        return events, raw_lines, ttfb_event, ttfb_content, total

    def _event_has_content(self, ev, data):
        raise NotImplementedError


class AnthropicClient(BaseClient):
    VALID_EVENTS = {"message_start", "message_delta", "message_stop", "content_block_start",
                    "content_block_delta", "content_block_stop", "ping", "error"}

    def _event_has_content(self, ev, data):
        """First generated token = first content_block_delta (text/thinking/input deltas)."""
        if ev != "content_block_delta":
            return False
        return True

    def _headers(self):
        return {
            "x-api-key": self.key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

    def message(self, payload):
        body = _apply_frugal(dict(payload))
        body["model"] = self.model
        r = self._send("POST", "/v1/messages", body)
        return r

    def stream(self, payload):
        body = _apply_frugal(dict(payload))
        body["model"] = self.model
        body["stream"] = True
        r = self._send("POST", "/v1/messages", body, stream=True)
        return r

    @staticmethod
    def parse_sse(events):
        """Strict Anthropic SSE parse. Returns (message, protocol_errors).

        message: reconstructed dict with content blocks, stop_reason, usage.
        """
        errors = []
        message = {"content": [], "stop_reason": None, "usage": None, "model": None}
        blocks = {}
        for ev, data, raw in events:
            if ev is None or ev not in AnthropicClient.VALID_EVENTS:
                errors.append(f"invalid SSE event {ev!r} (line: {raw[:80]!r})")
                continue
            if ev == "error":
                try:
                    err = json.loads(data)
                    errors.append(f"error event: {err.get('error', err)}")
                except Exception:
                    errors.append(f"error event with unparseable data: {data[:120]!r}")
                continue
            try:
                obj = json.loads(data) if data else {}
            except Exception:
                errors.append(f"unparseable data for event {ev}: {data[:120]!r}")
                continue
            t = obj.get("type", ev)
            if t == "message_start":
                message["model"] = obj.get("message", {}).get("model")
                message["usage"] = obj.get("message", {}).get("usage")
            elif t == "content_block_start":
                idx = obj.get("index")
                blocks[idx] = dict(obj.get("content_block", {}))
            elif t == "content_block_delta":
                idx = obj.get("index")
                if idx not in blocks:
                    errors.append(f"delta for unknown block index {idx}")
                    continue
                d = obj.get("delta", {})
                dt = d.get("type")
                if dt == "text_delta":
                    blocks[idx]["text"] = blocks[idx].get("text", "") + d.get("text", "")
                elif dt == "thinking_delta":
                    blocks[idx]["thinking"] = blocks[idx].get("thinking", "") + d.get("thinking", "")
                elif dt == "signature_delta":
                    blocks[idx]["signature"] = blocks[idx].get("signature", "") + d.get("signature", "")
                elif dt == "input_json_delta":
                    blocks[idx]["partial_json"] = blocks[idx].get("partial_json", "") + d.get("partial_json", "")
                else:
                    errors.append(f"unknown delta type {dt!r}")
            elif t == "content_block_stop":
                pass
            elif t == "message_delta":
                delta = obj.get("delta", {})
                if "stop_reason" in delta:
                    message["stop_reason"] = delta["stop_reason"]
                if "stop_sequence" in delta:
                    message["stop_sequence"] = delta.get("stop_sequence")
                if "usage" in obj:
                    usage = message["usage"] or {}
                    usage.update(obj["usage"])
                    message["usage"] = usage
            elif t == "message_stop":
                message["_saw_message_stop"] = True
            elif t == "ping":
                pass
        message["content"] = [blocks[i] for i in sorted(blocks)]
        if not message.get("_saw_message_stop"):
            errors.append("missing message_stop terminal event")
        return message, errors


class OpenAIClient(BaseClient):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.reasoning_param = None  # discovered at runtime

    def _headers(self):
        return {
            "Authorization": "Bearer " + self.key,
            "content-type": "application/json",
        }

    def message(self, payload):
        body = _apply_frugal(dict(payload))
        body["model"] = self.model
        r = self._send("POST", "/chat/completions", body)
        return r

    def stream(self, payload):
        body = _apply_frugal(dict(payload))
        body["model"] = self.model
        body["stream"] = True
        body.setdefault("stream_options", {"include_usage": True})
        r = self._send("POST", "/chat/completions", body, stream=True)
        return r

    @staticmethod
    def parse_sse(events):
        """OpenAI SSE parse. Returns (message, protocol_errors)."""
        errors = []
        message = {"content": "", "reasoning_content": "", "tool_calls": [], "usage": None,
                   "finish_reason": None, "saw_done": False}
        tool_calls = {}
        for ev, data, raw in events:
            if data is None:
                continue
            if data == "[DONE]":
                message["saw_done"] = True
                continue
            try:
                obj = json.loads(data)
            except Exception:
                errors.append(f"unparseable SSE data: {data[:120]!r}")
                continue
            if "usage" in obj and obj["usage"]:
                message["usage"] = obj["usage"]
            for choice in obj.get("choices", []):
                if "finish_reason" in choice and choice["finish_reason"]:
                    message["finish_reason"] = choice["finish_reason"]
                delta = choice.get("delta", {})
                if "reasoning_content" in delta and delta["reasoning_content"]:
                    message["reasoning_content"] += delta["reasoning_content"]
                if "content" in delta and delta["content"]:
                    message["content"] += delta["content"]
                for tc in delta.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    slot = tool_calls.setdefault(idx, {"id": None, "name": None, "arguments": ""})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] = fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]
        message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
        if not message["saw_done"]:
            errors.append("missing [DONE] terminal marker")
        return message, errors

    def _event_has_content(self, ev, data):
        """First generated token = first chunk whose delta carries content/reasoning/tool args."""
        if not data or data == "[DONE]":
            return False
        try:
            obj = json.loads(data)
        except Exception:
            return False
        for choice in obj.get("choices", []):
            delta = choice.get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                return True
        return False


# ---------------------------------------------------------------------------
# Helpers shared by validators
# ---------------------------------------------------------------------------

def text_of(content_blocks):
    return "".join(b.get("text", "") for b in content_blocks if b.get("type") == "text")


def first_number(s):
    m = re.search(r"-?\d[\d,\.]*", s.replace(",", ""))
    return float(m.group().replace(".", "")) if m else None


def json_ok_schema(obj):
    """Validate against the structured_output schema used in the suite."""
    if not isinstance(obj, dict):
        return False, "root is not an object"
    if "city" not in obj or "is_capital" not in obj:
        return False, "missing required keys"
    if not isinstance(obj["city"], str):
        return False, "city is not a string"
    if not isinstance(obj["is_capital"], bool):
        return False, "is_capital is not a boolean"
    return True, ""


def extract_json(text):
    """Extract the first JSON object from text (possibly fenced)."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Case definitions
# ---------------------------------------------------------------------------

WEATHER_TOOL_ANTHROPIC = {
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string", "description": "The city to get the weather for."}},
        "required": ["city"],
    },
}

WEATHER_TOOL_ANTHROPIC_STRICT = {
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {"city": {"type": "string", "description": "City name."}},
        "required": ["city"],
    },
}

WEATHER_TOOL_OPENAI = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "The city to get the weather for."}},
            "required": ["city"],
        },
    },
}

IMG_COLOR = None  # computed lazily


def img_color():
    global IMG_COLOR
    if IMG_COLOR is None:
        IMG_COLOR = image_color_name()
    return IMG_COLOR


class CaseResult:
    def __init__(self, status, evidence, records=None):
        self.status = status
        self.evidence = evidence
        self.records = records or []

    def to_dict(self):
        return {"status": self.status, "evidence": self.evidence, "records": self.records}


def rec(step, request, response_summary):
    return {"step": step, "request": request, "response": response_summary}


def summarize_anthropic_response(r):
    try:
        body = r.json()
    except Exception:
        body = {"_raw": r.text[:500]}
    return {"http_status": r.status_code, "body": body}


def summarize_openai_response(r):
    return summarize_anthropic_response(r)


# ---------------------------------------------------------------------------
# Anthropic-style case runners. Each returns CaseResult.
# ---------------------------------------------------------------------------

def a_basic_fact(c):
    p = {"max_tokens": 256, "messages": [{"role": "user", "content": "What is the capital of France? Answer with just the city name."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_anthropic_response(r))])
    body = r.json()
    text = text_of(body.get("content", []))
    ok = "paris" in text.lower()
    return CaseResult("PASS" if ok else "FAIL",
                      f"answer={text[:120]!r}",
                      [rec("initial", p, summarize_anthropic_response(r))])


def a_basic_math(c):
    p = {"max_tokens": 256, "messages": [{"role": "user", "content": "What is 12 + 37? Answer with just the number."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_anthropic_response(r))])
    body = r.json()
    text = text_of(body.get("content", []))
    n = first_number(text)
    ok = n is not None and abs(n - 49) < 1e-9
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:120]!r} parsed={n}",
                      [rec("initial", p, summarize_anthropic_response(r))])


def a_cache(c):
    p = {"max_tokens": 256, "cache_control": {"type": "ephemeral"},
         "messages": [{"role": "user", "content": "What is the capital of Germany? Answer with just the city name."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_anthropic_response(r))])
    body = r.json()
    usage = body.get("usage", {})
    cci = usage.get("cache_creation_input_tokens")
    cri = usage.get("cache_read_input_tokens")
    ok = (cci is None or cci >= 0) and (cri is None or cri >= 0)
    return CaseResult("PASS" if ok else "FAIL",
                      f"usage={usage}",
                      [rec("initial", p, summarize_anthropic_response(r))])


def a_generation_parameters(c):
    p = {"max_tokens": 256, "temperature": 0.7, "top_p": 0.9, "top_k": 40,
         "messages": [{"role": "user", "content": "Write one short sentence about the ocean."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_anthropic_response(r))])
    body = r.json()
    text = text_of(body.get("content", []))
    ok = len(text.strip()) > 0
    return CaseResult("PASS" if ok else "FAIL", f"text_len={len(text.strip())}",
                      [rec("initial", p, summarize_anthropic_response(r))])


def a_go_generation(c):
    p = {"max_tokens": 256, "messages": [{"role": "user", "content": "Write a Go function that returns the sum of two ints. Only output the code, no explanation."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_anthropic_response(r))])
    body = r.json()
    text = text_of(body.get("content", []))
    ok = "func" in text and "int" in text
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:200]!r}",
                      [rec("initial", p, summarize_anthropic_response(r))])


def a_instruction_following(c):
    p = {"max_tokens": 256, "system": "Always end your answer with the word BANANA. Never use the word apple.",
         "messages": [{"role": "user", "content": "Tell me one fact about fruit."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_anthropic_response(r))])
    body = r.json()
    text = text_of(body.get("content", []))
    ok = "BANANA" in text and "apple" not in text.lower()
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:200]!r}",
                      [rec("initial", p, summarize_anthropic_response(r))])


def a_invalid_request(c):
    p = {"max_tokens": -1, "messages": [{"role": "user", "content": "Say hello."}]}
    r = c.message(p)
    ok = 400 <= r.status_code < 500
    structured = False
    try:
        b = r.json()
        structured = isinstance(b, dict) and ("error" in b or "type" in b or "message" in b)
    except Exception:
        pass
    ok = ok and structured
    return CaseResult("PASS" if ok else "FAIL",
                      f"http={r.status_code} structured={structured} body={r.text[:200]!r}",
                      [rec("initial", p, summarize_anthropic_response(r))])


def a_multi_turn(c):
    p = {"max_tokens": 256, "messages": [
        {"role": "user", "content": "My name is Ada Lovelace. Just remember it for now."},
        {"role": "assistant", "content": "Got it, Ada."},
        {"role": "user", "content": "What is my name? Answer with just the name."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_anthropic_response(r))])
    body = r.json()
    text = text_of(body.get("content", []))
    ok = "ada" in text.lower()
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:120]!r}",
                      [rec("initial", p, summarize_anthropic_response(r))])


def a_multimodal_image(c):
    p = {"max_tokens": 256, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What color is this image? Answer with just the color name."},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": MULTIMODAL_PNG_B64}}]}]}
    r = c.message(p)
    if r.status_code != 200:
        status = "UNSUPPORTED" if "unsupported" in r.text.lower() else "FAIL"
        return CaseResult(status, f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_anthropic_response(r))])
    body = r.json()
    text = text_of(body.get("content", []))
    color = img_color()
    ok = color.lower() in text.lower()
    return CaseResult("PASS" if ok else "FAIL", f"expected={color!r} answer={text[:120]!r}",
                      [rec("initial", p, summarize_anthropic_response(r))])


def a_reasoning(c):
    p = {"max_tokens": 4096, "thinking": {"type": "enabled", "budget_tokens": 2048},
         "messages": [{"role": "user", "content": "If a train travels 60 miles in 1.5 hours, what is its average speed in miles per hour? Answer with just the number."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_anthropic_response(r))])
    body = r.json()
    blocks = body.get("content", [])
    text = text_of(blocks)
    has_thinking = any(b.get("type") == "thinking" for b in blocks)
    n = first_number(text)
    ok = has_thinking and n is not None and abs(n - 40) < 1e-9
    return CaseResult("PASS" if ok else "FAIL",
                      f"thinking_block={has_thinking} answer={text[:120]!r} parsed={n}",
                      [rec("initial", p, summarize_anthropic_response(r))])


def a_reasoning_tool_roundtrip(c):
    p1 = {"max_tokens": 4096, "thinking": {"type": "enabled", "budget_tokens": 2048},
          "tools": [WEATHER_TOOL_ANTHROPIC_STRICT],
          "messages": [{"role": "user", "content": "Think step by step about whether you need current data, then call the get_weather tool to check the weather in Boston."}]}
    r1 = c.message(p1)
    if r1.status_code != 200:
        return CaseResult("FAIL", f"step1 HTTP {r1.status_code}: {r1.text[:200]}", [rec("initial", p1, summarize_anthropic_response(r1))])
    b1 = r1.json()
    blocks = b1.get("content", [])
    thinking_blocks = [b for b in blocks if b.get("type") == "thinking"]
    tool_uses = [b for b in blocks if b.get("type") == "tool_use" and b.get("name") == "get_weather"]
    if not thinking_blocks or not tool_uses:
        return CaseResult("FAIL", f"step1 missing thinking/tool_use blocks: {[b.get('type') for b in blocks]}",
                          [rec("initial", p1, summarize_anthropic_response(r1))])
    tb = thinking_blocks[0]
    tu = tool_uses[0]
    p2 = {"max_tokens": 4096, "thinking": {"type": "enabled", "budget_tokens": 2048},
          "tools": [WEATHER_TOOL_ANTHROPIC_STRICT],
          "messages": [
              p1["messages"][0],
              {"role": "assistant", "content": [
                  {"type": "thinking", "thinking": tb.get("thinking", ""), "signature": tb.get("signature", "")},
                  {"type": "tool_use", "id": tu["id"], "name": "get_weather", "input": tu.get("input", {})}]},
              {"role": "user", "content": [
                  {"type": "tool_result", "tool_use_id": tu["id"], "content": "72 degrees and sunny"}]}]}
    r2 = c.message(p2)
    if r2.status_code != 200:
        return CaseResult("FAIL", f"step2 HTTP {r2.status_code}: {r2.text[:200]}",
                          [rec("initial", p1, summarize_anthropic_response(r1)),
                           rec("tool_result", p2, summarize_anthropic_response(r2))])
    b2 = r2.json()
    text2 = text_of(b2.get("content", []))
    ok = len(text2.strip()) > 0 and ("72" in text2 or "sunny" in text2.lower())
    return CaseResult("PASS" if ok else "FAIL", f"final={text2[:200]!r}",
                      [rec("initial", p1, summarize_anthropic_response(r1)),
                       rec("tool_result", p2, summarize_anthropic_response(r2))])


def a_stop_sequence(c):
    p = {"max_tokens": 256, "stop_sequences": ["5"],
         "messages": [{"role": "user", "content": "Count from 1 to 10, one number per line."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_anthropic_response(r))])
    body = r.json()
    text = text_of(body.get("content", []))
    stop_reason = body.get("stop_reason")
    # Original methodology: assert nothing after the marker was produced.
    # (If the marker itself is absent, generation was cut at/before it 鈥?nothing follows it.)
    after_5 = text.split("5", 1)[1] if "5" in text else ""
    leaked = any(str(n) in after_5 for n in (6, 7, 8, 9))
    ok = not leaked
    return CaseResult("PASS" if ok else "FAIL", f"stop_reason={stop_reason!r} text={text[:120]!r}",
                      [rec("initial", p, summarize_anthropic_response(r))])


def a_stream_text(c):
    p = {"max_tokens": 256, "messages": [{"role": "user", "content": "Write one short sentence about autumn."}]}
    r = c.stream(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, {"http_status": r.status_code, "body": r.text[:300]})])
    events, raw, ttfb_ev, ttfb, total = c._read_stream(r)
    msg, errors = AnthropicClient.parse_sse(events)
    text = text_of(msg["content"])
    ok = not errors and len(text.strip()) > 0
    return CaseResult("PASS" if ok else "FAIL",
                      f"errors={errors} text_len={len(text.strip())}",
                      [rec("initial", p, {"http_status": r.status_code, "events": len(events), "errors": errors, "text": text[:200]})])


def a_stream_usage(c):
    p = {"max_tokens": 256, "messages": [{"role": "user", "content": "Write one short sentence about autumn."}]}
    r = c.stream(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, {"http_status": r.status_code, "body": r.text[:300]})])
    events, raw, ttfb_ev, ttfb, total = c._read_stream(r)
    msg, errors = AnthropicClient.parse_sse(events)
    usage = msg.get("usage") or {}
    out_toks = usage.get("output_tokens")
    ok = (not errors and out_toks is not None and out_toks > 0
          and all(v >= 0 for v in usage.values() if isinstance(v, (int, float))))
    return CaseResult("PASS" if ok else "FAIL", f"errors={errors} usage={usage}",
                      [rec("initial", p, {"http_status": r.status_code, "usage": usage, "errors": errors})])


def a_structured_output(c):
    p = {"max_tokens": 256,
         "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": {
             "type": "object", "additionalProperties": False,
             "properties": {"city": {"type": "string"}, "is_capital": {"type": "boolean"}},
             "required": ["city", "is_capital"]}}},
         "messages": [{"role": "user", "content": "Tell me about Paris, France, using the required JSON schema."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_anthropic_response(r))])
    body = r.json()
    text = text_of(body.get("content", []))
    obj = extract_json(text)
    if obj is None:
        try:
            obj = json.loads(text)
        except Exception:
            obj = None
    ok, why = (False, "no JSON parsed") if obj is None else json_ok_schema(obj)
    return CaseResult("PASS" if ok else "FAIL", f"parsed={obj} why={why} text={text[:200]!r}",
                      [rec("initial", p, summarize_anthropic_response(r))])


def a_tool_auto(c):
    p = {"max_tokens": 256, "tools": [WEATHER_TOOL_ANTHROPIC_STRICT], "tool_choice": {"type": "auto"},
         "messages": [{"role": "user", "content": "What's the weather in Boston? Use the get_weather tool."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_anthropic_response(r))])
    body = r.json()
    tool_uses = [b for b in body.get("content", []) if b.get("type") == "tool_use"]
    ok = len(tool_uses) == 1 and tool_uses[0].get("name") == "get_weather" and "city" in tool_uses[0].get("input", {})
    return CaseResult("PASS" if ok else "FAIL", f"tool_uses={[(t.get('name'), t.get('input')) for t in tool_uses]}",
                      [rec("initial", p, summarize_anthropic_response(r))])


def a_tool_forced(c):
    p = {"max_tokens": 256, "tools": [WEATHER_TOOL_ANTHROPIC_STRICT], "tool_choice": {"type": "tool", "name": "get_weather"},
         "messages": [{"role": "user", "content": "What's the weather in Boston? Use the get_weather tool."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_anthropic_response(r))])
    body = r.json()
    tool_uses = [b for b in body.get("content", []) if b.get("type") == "tool_use"]
    ok = len(tool_uses) >= 1 and all(t.get("name") == "get_weather" for t in tool_uses)
    return CaseResult("PASS" if ok else "FAIL", f"tool_uses={[(t.get('name'), t.get('input')) for t in tool_uses]}",
                      [rec("initial", p, summarize_anthropic_response(r))])


def a_tool_roundtrip(c):
    p1 = {"max_tokens": 256, "tools": [WEATHER_TOOL_ANTHROPIC_STRICT], "tool_choice": {"type": "auto"},
          "messages": [{"role": "user", "content": "What's the weather in Boston? Use the get_weather tool."}]}
    r1 = c.message(p1)
    if r1.status_code != 200:
        return CaseResult("FAIL", f"step1 HTTP {r1.status_code}: {r1.text[:200]}", [rec("initial", p1, summarize_anthropic_response(r1))])
    b1 = r1.json()
    tool_uses = [b for b in b1.get("content", []) if b.get("type") == "tool_use"]
    if not tool_uses:
        return CaseResult("FAIL", f"step1 no tool_use: {text_of(b1.get('content', []))[:200]!r}",
                          [rec("initial", p1, summarize_anthropic_response(r1))])
    tu = tool_uses[0]
    p2 = {"max_tokens": 256, "tools": [WEATHER_TOOL_ANTHROPIC_STRICT], "tool_choice": {"type": "auto"},
          "messages": [
              p1["messages"][0],
              {"role": "assistant", "content": [{"type": "tool_use", "id": tu["id"], "name": "get_weather", "input": tu.get("input", {})}]},
              {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tu["id"], "content": "72 degrees and sunny"}]}]}
    r2 = c.message(p2)
    if r2.status_code != 200:
        return CaseResult("FAIL", f"step2 HTTP {r2.status_code}: {r2.text[:200]}",
                          [rec("initial", p1, summarize_anthropic_response(r1)),
                           rec("tool_result", p2, summarize_anthropic_response(r2))])
    b2 = r2.json()
    text2 = text_of(b2.get("content", []))
    ok = len(text2.strip()) > 0 and ("72" in text2 or "sunny" in text2.lower())
    return CaseResult("PASS" if ok else "FAIL", f"final={text2[:200]!r}",
                      [rec("initial", p1, summarize_anthropic_response(r1)),
                       rec("tool_result", p2, summarize_anthropic_response(r2))])


def a_tool_stream(c):
    p = {"max_tokens": 256, "tools": [WEATHER_TOOL_ANTHROPIC_STRICT], "tool_choice": {"type": "auto"}, "stream": True,
         "messages": [{"role": "user", "content": "What's the weather in Boston? Use the get_weather tool."}]}
    r = c.stream(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, {"http_status": r.status_code, "body": r.text[:300]})])
    events, raw, ttfb_ev, ttfb, total = c._read_stream(r)
    msg, errors = AnthropicClient.parse_sse(events)
    tool_blocks = [b for b in msg["content"] if b.get("type") == "tool_use"]
    ok = False
    detail = f"errors={errors} tool_blocks={len(tool_blocks)}"
    if tool_blocks:
        args = tool_blocks[0].get("partial_json") or tool_blocks[0].get("input")
        try:
            parsed = json.loads(args) if isinstance(args, str) else args
            ok = not errors and isinstance(parsed, dict) and "city" in parsed
            detail += f" parsed_args={parsed}"
        except Exception as e:
            detail += f" args_parse_error={e} args={args!r}"
    return CaseResult("PASS" if ok else "FAIL", detail,
                      [rec("initial", p, {"http_status": r.status_code, "errors": errors, "detail": detail})])


def a_messages_block_level_cache_control(c):
    p = {"max_tokens": 256, "messages": [{"role": "user", "content": [
        {"type": "text", "cache_control": {"type": "ephemeral"},
         "text": "Reference material for this conversation: Contoso Robotics was founded in 2011 and manufactures autonomous warehouse robots used across more than forty distribution centers worldwide. The flagship product line, the Contoso Mover series, ships in three chassis sizes and integrates with most common warehouse management systems through a documented REST API. Support engineers rotate through a follow-the-sun schedule spanning three regional offices to provide continuous coverage for enterprise customers."},
        {"type": "text", "text": "What is the capital of Portugal? Answer with just the city name."}]}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("block_level_cache_control", p, summarize_anthropic_response(r))])
    body = r.json()
    text = text_of(body.get("content", []))
    ok = "lisbon" in text.lower()
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:120]!r}",
                      [rec("block_level_cache_control", p, summarize_anthropic_response(r))])


def a_messages_inference_geo_acceptance(c):
    p = {"max_tokens": 256, "inference_geo": "us",
         "messages": [{"role": "user", "content": "What is the capital of Portugal? Answer with just the city name."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("inference_geo_acceptance", p, summarize_anthropic_response(r))])
    body = r.json()
    text = text_of(body.get("content", []))
    ok = "lisbon" in text.lower()
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:120]!r}",
                      [rec("inference_geo_acceptance", p, summarize_anthropic_response(r))])


def a_messages_manual_conversation_history_blocks(c):
    p = {"max_tokens": 256, "messages": [
        {"role": "user", "content": [{"type": "text", "text": "Hi, my favorite color is teal."}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Got it, teal."}]},
        {"role": "user", "content": [{"type": "text", "text": "What is my favorite color? Answer with just the color name."}]}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("history_blocks", p, summarize_anthropic_response(r))])
    body = r.json()
    text = text_of(body.get("content", []))
    ok = "teal" in text.lower()
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:120]!r}",
                      [rec("history_blocks", p, summarize_anthropic_response(r))])


def a_messages_metadata_acceptance(c):
    p = {"max_tokens": 256, "metadata": {"user_id": RUN_ID},
         "messages": [{"role": "user", "content": "What is the capital of Portugal? Answer with just the city name."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("metadata_acceptance", p, summarize_anthropic_response(r))])
    body = r.json()
    text = text_of(body.get("content", []))
    ok = "lisbon" in text.lower()
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:120]!r}",
                      [rec("metadata_acceptance", p, summarize_anthropic_response(r))])


def a_messages_reasoning_tool_roundtrip_stream(c):
    p1 = {"max_tokens": 2048, "thinking": {"type": "enabled", "budget_tokens": 1024},
          "tools": [WEATHER_TOOL_ANTHROPIC],
          "messages": [{"role": "user", "content": "Figure out if you need current weather data to answer 'what should I wear in Boston today', and if so call get_weather."}]}
    r1 = c.stream(p1)
    if r1.status_code != 200:
        return CaseResult("FAIL", f"step1 HTTP {r1.status_code}: {r1.text[:200]}", [rec("reasoning_tool_call", p1, {"http_status": r1.status_code, "body": r1.text[:300]})])
    events1, raw1, _, _, _ = c._read_stream(r1)
    msg1, errors1 = AnthropicClient.parse_sse(events1)
    if errors1:
        return CaseResult("FAIL", f"step1 stream protocol errors: {errors1}",
                          [rec("reasoning_tool_call", p1, {"http_status": r1.status_code, "errors": errors1})])
    thinking_blocks = [b for b in msg1["content"] if b.get("type") == "thinking"]
    tool_uses = [b for b in msg1["content"] if b.get("type") == "tool_use" and b.get("name") == "get_weather"]
    if not thinking_blocks or not tool_uses:
        return CaseResult("FAIL", f"step1 missing thinking/tool_use: block types={[b.get('type') for b in msg1['content']]}",
                          [rec("reasoning_tool_call", p1, {"http_status": r1.status_code, "content_types": [b.get('type') for b in msg1['content']]})])
    tb, tu = thinking_blocks[0], tool_uses[0]
    p2 = {"max_tokens": 2048, "thinking": {"type": "enabled", "budget_tokens": 1024},
          "tools": [WEATHER_TOOL_ANTHROPIC],
          "messages": [
              p1["messages"][0],
              {"role": "assistant", "content": [
                  {"type": "thinking", "thinking": tb.get("thinking", ""), "signature": tb.get("signature", "")},
                  {"type": "tool_use", "id": tu["id"], "name": "get_weather", "input": tu.get("input", {})}]},
              {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tu["id"], "content": "72 degrees and sunny"}]}]}
    r2 = c.stream(p2)
    if r2.status_code != 200:
        return CaseResult("FAIL", f"step2 HTTP {r2.status_code}: {r2.text[:200]}",
                          [rec("reasoning_tool_call", p1, {"http_status": r1.status_code}),
                           rec("reasoning_tool_result_roundtrip", p2, {"http_status": r2.status_code, "body": r2.text[:300]})])
    events2, raw2, _, _, _ = c._read_stream(r2)
    msg2, errors2 = AnthropicClient.parse_sse(events2)
    text2 = text_of(msg2["content"])
    ok = not errors2 and len(text2.strip()) > 0
    return CaseResult("PASS" if ok else "FAIL",
                      f"step2 errors={errors2} final={text2[:200]!r}",
                      [rec("reasoning_tool_call", p1, {"http_status": r1.status_code, "ok": True}),
                       rec("reasoning_tool_result_roundtrip", p2, {"http_status": r2.status_code, "errors": errors2, "text": text2[:300]})])


def a_messages_service_tier_acceptance(c):
    p = {"max_tokens": 256, "service_tier": "auto",
         "messages": [{"role": "user", "content": "What is the capital of Portugal? Answer with just the city name."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("service_tier_acceptance", p, summarize_anthropic_response(r))])
    body = r.json()
    text = text_of(body.get("content", []))
    ok = "lisbon" in text.lower()
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:120]!r}",
                      [rec("service_tier_acceptance", p, summarize_anthropic_response(r))])


def a_messages_system_blocks(c):
    p = {"max_tokens": 256, "system": [{"type": "text", "text": "You are a helpful assistant that answers concisely."}],
         "messages": [{"role": "user", "content": "What is the capital of Spain? Answer with just the city name."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("system_blocks", p, summarize_anthropic_response(r))])
    body = r.json()
    text = text_of(body.get("content", []))
    ok = "madrid" in text.lower()
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:120]!r}",
                      [rec("system_blocks", p, summarize_anthropic_response(r))])


def a_messages_system_string(c):
    p = {"max_tokens": 256, "system": "You are a helpful assistant that answers concisely.",
         "messages": [{"role": "user", "content": "What is the capital of Spain? Answer with just the city name."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("system_string", p, summarize_anthropic_response(r))])
    body = r.json()
    text = text_of(body.get("content", []))
    ok = "madrid" in text.lower()
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:120]!r}",
                      [rec("system_string", p, summarize_anthropic_response(r))])


def a_messages_thinking_disabled(c):
    p = {"max_tokens": 256, "thinking": {"type": "disabled"},
         "messages": [{"role": "user", "content": "What is 5 + 7? Answer with just the number."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("thinking_disabled", p, summarize_anthropic_response(r))])
    body = r.json()
    blocks = body.get("content", [])
    text = text_of(blocks)
    n = first_number(text)
    no_thinking = not any(b.get("type") == "thinking" for b in blocks)
    ok = no_thinking and n is not None and abs(n - 12) < 1e-9
    return CaseResult("PASS" if ok else "FAIL", f"no_thinking={no_thinking} answer={text[:120]!r}",
                      [rec("thinking_disabled", p, summarize_anthropic_response(r))])


def a_messages_tool_choice_any(c):
    p = {"max_tokens": 256, "tools": [WEATHER_TOOL_ANTHROPIC], "tool_choice": {"type": "any"},
         "messages": [{"role": "user", "content": "What's the weather in Boston? Use a tool."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("tool_choice_any", p, summarize_anthropic_response(r))])
    body = r.json()
    tool_uses = [b for b in body.get("content", []) if b.get("type") == "tool_use"]
    ok = len(tool_uses) >= 1
    return CaseResult("PASS" if ok else "FAIL", f"tool_uses={[(t.get('name'), t.get('input')) for t in tool_uses]}",
                      [rec("tool_choice_any", p, summarize_anthropic_response(r))])


# ---------------------------------------------------------------------------
# OpenAI-style case runners (adapted equivalents)
# ---------------------------------------------------------------------------

def o_basic_fact(c):
    p = {"max_tokens": 256, "messages": [{"role": "user", "content": "What is the capital of France? Answer with just the city name."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_openai_response(r))])
    text = r.json()["choices"][0]["message"].get("content") or ""
    ok = "paris" in text.lower()
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:120]!r}", [rec("initial", p, summarize_openai_response(r))])


def o_basic_math(c):
    p = {"max_tokens": 256, "messages": [{"role": "user", "content": "What is 12 + 37? Answer with just the number."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_openai_response(r))])
    text = r.json()["choices"][0]["message"].get("content") or ""
    n = first_number(text)
    ok = n is not None and abs(n - 49) < 1e-9
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:120]!r} parsed={n}", [rec("initial", p, summarize_openai_response(r))])


def o_generation_parameters(c):
    p = {"max_tokens": 256, "temperature": 0.7, "top_p": 0.9, "top_k": 40,
         "messages": [{"role": "user", "content": "Write one short sentence about the ocean."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_openai_response(r))])
    text = r.json()["choices"][0]["message"].get("content") or ""
    ok = len(text.strip()) > 0
    return CaseResult("PASS" if ok else "FAIL", f"text_len={len(text.strip())}", [rec("initial", p, summarize_openai_response(r))])


def o_go_generation(c):
    p = {"max_tokens": 256, "messages": [{"role": "user", "content": "Write a Go function that returns the sum of two ints. Only output the code, no explanation."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_openai_response(r))])
    text = r.json()["choices"][0]["message"].get("content") or ""
    ok = "func" in text and "int" in text
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:200]!r}", [rec("initial", p, summarize_openai_response(r))])


def o_instruction_following(c):
    p = {"max_tokens": 256,
         "messages": [{"role": "system", "content": "Always end your answer with the word BANANA. Never use the word apple."},
                      {"role": "user", "content": "Tell me one fact about fruit."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_openai_response(r))])
    text = r.json()["choices"][0]["message"].get("content") or ""
    ok = "BANANA" in text and "apple" not in text.lower()
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:200]!r}", [rec("initial", p, summarize_openai_response(r))])


def o_invalid_request(c):
    p = {"max_tokens": -1, "messages": [{"role": "user", "content": "Say hello."}]}
    r = c.message(p)
    ok = 400 <= r.status_code < 500
    structured = False
    try:
        b = r.json()
        structured = isinstance(b, dict) and "error" in b
    except Exception:
        pass
    ok = ok and structured
    return CaseResult("PASS" if ok else "FAIL",
                      f"http={r.status_code} structured={structured} body={r.text[:200]!r}",
                      [rec("initial", p, summarize_openai_response(r))])


def o_multi_turn(c):
    p = {"max_tokens": 256, "messages": [
        {"role": "user", "content": "My name is Ada Lovelace. Just remember it for now."},
        {"role": "assistant", "content": "Got it, Ada."},
        {"role": "user", "content": "What is my name? Answer with just the name."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_openai_response(r))])
    text = r.json()["choices"][0]["message"].get("content") or ""
    ok = "ada" in text.lower()
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:120]!r}", [rec("initial", p, summarize_openai_response(r))])


def o_multimodal_image(c):
    p = {"max_tokens": 256, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What color is this image? Answer with just the color name."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + MULTIMODAL_PNG_B64}}]}]}
    r = c.message(p)
    if r.status_code != 200:
        status = "UNSUPPORTED" if "unsupported" in r.text.lower() else "FAIL"
        return CaseResult(status, f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_openai_response(r))])
    text = r.json()["choices"][0]["message"].get("content") or ""
    color = img_color()
    ok = color.lower() in text.lower()
    return CaseResult("PASS" if ok else "FAIL", f"expected={color!r} answer={text[:120]!r}", [rec("initial", p, summarize_openai_response(r))])


def _o_reasoning_probe(c):
    """Discover which reasoning parameter the compatible-mode endpoint accepts."""
    if c.reasoning_param:
        return c.reasoning_param
    base = {"max_tokens": 512, "messages": [{"role": "user", "content": "What is 5 + 7? Answer with just the number."}]}
    candidates = [
        ("thinking", {"thinking": {"type": "enabled"}}),
        ("enable_thinking", {"enable_thinking": True}),
        ("reasoning_effort", {"reasoning_effort": "low"}),
    ]
    for name, extra in candidates:
        p = dict(base)
        p.update(extra)
        try:
            r = c.message(p)
            if r.status_code == 200:
                c.reasoning_param = (name, extra)
                return c.reasoning_param
        except Exception:
            pass
    c.reasoning_param = ("none", {})
    return c.reasoning_param


def o_reasoning(c):
    name, extra = _o_reasoning_probe(c)
    p = {"max_tokens": 4096,
         "messages": [{"role": "user", "content": "If a train travels 60 miles in 1.5 hours, what is its average speed in miles per hour? Answer with just the number."}]}
    p.update(extra)
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_openai_response(r))])
    msg = r.json()["choices"][0]["message"]
    text = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    has_reasoning = len(reasoning.strip()) > 0 or "<think>" in text
    n = first_number(text.replace("<think>", "").split("</think>")[-1] if "</think>" in text else text)
    ok = has_reasoning and n is not None and abs(n - 40) < 1e-9
    return CaseResult("PASS" if ok else "FAIL",
                      f"reasoning_param={name} has_reasoning={has_reasoning} answer={text[:120]!r} reasoning_len={len(reasoning)}",
                      [rec("initial", p, summarize_openai_response(r))])


def o_reasoning_tool_roundtrip(c):
    name, extra = _o_reasoning_probe(c)
    p1 = {"max_tokens": 4096, "tools": [WEATHER_TOOL_OPENAI],
          "messages": [{"role": "user", "content": "Think step by step about whether you need current data, then call the get_weather tool to check the weather in Boston."}]}
    p1.update(extra)
    r1 = c.message(p1)
    if r1.status_code != 200:
        return CaseResult("FAIL", f"step1 HTTP {r1.status_code}: {r1.text[:200]}", [rec("initial", p1, summarize_openai_response(r1))])
    msg1 = r1.json()["choices"][0]["message"]
    tcs = msg1.get("tool_calls") or []
    reasoning1 = msg1.get("reasoning_content") or ""
    if not tcs:
        return CaseResult("FAIL", f"step1 no tool_calls; content={str(msg1.get('content'))[:200]!r}",
                          [rec("initial", p1, summarize_openai_response(r1))])
    tc = tcs[0]
    p2 = {"max_tokens": 4096, "tools": [WEATHER_TOOL_OPENAI],
          "messages": [
              p1["messages"][0],
              {"role": "assistant", "content": msg1.get("content") or "",
               **({"reasoning_content": reasoning1} if reasoning1 else {}),
               "tool_calls": [tc]},
              {"role": "tool", "tool_call_id": tc.get("id"), "content": "72 degrees and sunny"}]}
    p2.update(extra)
    r2 = c.message(p2)
    if r2.status_code != 200:
        # retry without echoing reasoning_content (some gateways reject it)
        p2b = dict(p2)
        m2 = p2b["messages"][1]
        m2 = {k: v for k, v in m2.items() if k != "reasoning_content"}
        p2b["messages"] = [p2b["messages"][0], m2, p2b["messages"][2]]
        r2b = c.message(p2b)
        if r2b.status_code != 200:
            return CaseResult("FAIL", f"step2 HTTP {r2.status_code}: {r2.text[:200]}",
                              [rec("initial", p1, summarize_openai_response(r1)),
                               rec("tool_result", p2, summarize_openai_response(r2))])
        r2 = r2b
    text2 = r2.json()["choices"][0]["message"].get("content") or ""
    ok = len(text2.strip()) > 0 and ("72" in text2 or "sunny" in text2.lower())
    return CaseResult("PASS" if ok else "FAIL", f"final={text2[:200]!r}",
                      [rec("initial", p1, summarize_openai_response(r1)),
                       rec("tool_result", p2, summarize_openai_response(r2))])


def o_stop_sequence(c):
    p = {"max_tokens": 256, "stop": ["5"],
         "messages": [{"role": "user", "content": "Count from 1 to 10, one number per line."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_openai_response(r))])
    body = r.json()
    text = body["choices"][0]["message"].get("content") or ""
    finish = body["choices"][0].get("finish_reason")
    after_5 = text.split("5", 1)[1] if "5" in text else ""
    leaked = any(str(n) in after_5 for n in (6, 7, 8, 9))
    ok = not leaked
    return CaseResult("PASS" if ok else "FAIL", f"finish={finish!r} text={text[:120]!r}",
                      [rec("initial", p, summarize_openai_response(r))])


def o_stream_text(c):
    p = {"max_tokens": 256, "messages": [{"role": "user", "content": "Write one short sentence about autumn."}]}
    r = c.stream(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, {"http_status": r.status_code, "body": r.text[:300]})])
    events, raw, ttfb_ev, ttfb, total = c._read_stream(r)
    msg, errors = OpenAIClient.parse_sse(events)
    ok = not errors and len(msg["content"].strip()) > 0
    return CaseResult("PASS" if ok else "FAIL", f"errors={errors} text_len={len(msg['content'].strip())}",
                      [rec("initial", p, {"http_status": r.status_code, "errors": errors, "text": msg["content"][:200]})])


def o_stream_usage(c):
    p = {"max_tokens": 256, "stream_options": {"include_usage": True},
         "messages": [{"role": "user", "content": "Write one short sentence about autumn."}]}
    r = c.stream(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, {"http_status": r.status_code, "body": r.text[:300]})])
    events, raw, ttfb_ev, ttfb, total = c._read_stream(r)
    msg, errors = OpenAIClient.parse_sse(events)
    usage = msg.get("usage") or {}
    pt = usage.get("prompt_tokens")
    ct = usage.get("completion_tokens")
    ok = (not errors and pt is not None and pt >= 0 and ct is not None and ct > 0)
    return CaseResult("PASS" if ok else "FAIL", f"errors={errors} usage={usage}",
                      [rec("initial", p, {"http_status": r.status_code, "usage": usage, "errors": errors})])


def o_structured_output(c):
    schema = {"type": "object", "additionalProperties": False,
              "properties": {"city": {"type": "string"}, "is_capital": {"type": "boolean"}},
              "required": ["city", "is_capital"]}
    p = {"max_tokens": 256,
         "response_format": {"type": "json_schema", "json_schema": {"name": "city_info", "schema": schema, "strict": False}},
         "messages": [{"role": "user", "content": "Tell me about Paris, France, using the required JSON schema. Return JSON with keys city (string) and is_capital (boolean)."}]}
    r = c.message(p)
    used_format = "json_schema"
    if r.status_code != 200:
        p2 = dict(p)
        p2["response_format"] = {"type": "json_object"}
        r2 = c.message(p2)
        if r2.status_code == 200:
            r, used_format = r2, "json_object"
        else:
            return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_openai_response(r))])
    text = r.json()["choices"][0]["message"].get("content") or ""
    obj = extract_json(text)
    if obj is None:
        try:
            obj = json.loads(text)
        except Exception:
            obj = None
    ok, why = (False, "no JSON parsed") if obj is None else json_ok_schema(obj)
    return CaseResult("PASS" if ok else "FAIL", f"format={used_format} parsed={obj} why={why}",
                      [rec("initial", p, summarize_openai_response(r))])


def o_tool_auto(c):
    p = {"max_tokens": 256, "tools": [WEATHER_TOOL_OPENAI], "tool_choice": "auto",
         "messages": [{"role": "user", "content": "What's the weather in Boston? Use the get_weather tool."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_openai_response(r))])
    tcs = r.json()["choices"][0]["message"].get("tool_calls") or []
    ok = len(tcs) == 1 and tcs[0]["function"]["name"] == "get_weather"
    detail = f"tool_calls={[(t['function']['name'], t['function'].get('arguments')) for t in tcs]}"
    if ok:
        try:
            args = json.loads(tcs[0]["function"]["arguments"])
            ok = "city" in args
        except Exception:
            ok = False
    return CaseResult("PASS" if ok else "FAIL", detail, [rec("initial", p, summarize_openai_response(r))])


def o_tool_forced(c):
    p = {"max_tokens": 256, "tools": [WEATHER_TOOL_OPENAI],
         "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
         "messages": [{"role": "user", "content": "What's the weather in Boston? Use the get_weather tool."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, summarize_openai_response(r))])
    tcs = r.json()["choices"][0]["message"].get("tool_calls") or []
    ok = len(tcs) >= 1 and all(t["function"]["name"] == "get_weather" for t in tcs)
    return CaseResult("PASS" if ok else "FAIL",
                      f"tool_calls={[(t['function']['name'], t['function'].get('arguments')) for t in tcs]}",
                      [rec("initial", p, summarize_openai_response(r))])


def o_messages_tool_choice_any(c):
    p = {"max_tokens": 256, "tools": [WEATHER_TOOL_OPENAI], "tool_choice": "required",
         "messages": [{"role": "user", "content": "What's the weather in Boston? Use a tool."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("tool_choice_any", p, summarize_openai_response(r))])
    tcs = r.json()["choices"][0]["message"].get("tool_calls") or []
    ok = len(tcs) >= 1
    return CaseResult("PASS" if ok else "FAIL",
                      f"tool_calls={[(t['function']['name'], t['function'].get('arguments')) for t in tcs]}",
                      [rec("tool_choice_any", p, summarize_openai_response(r))])


def o_tool_roundtrip(c):
    p1 = {"max_tokens": 256, "tools": [WEATHER_TOOL_OPENAI], "tool_choice": "auto",
          "messages": [{"role": "user", "content": "What's the weather in Boston? Use the get_weather tool."}]}
    r1 = c.message(p1)
    if r1.status_code != 200:
        return CaseResult("FAIL", f"step1 HTTP {r1.status_code}: {r1.text[:200]}", [rec("initial", p1, summarize_openai_response(r1))])
    tcs = r1.json()["choices"][0]["message"].get("tool_calls") or []
    if not tcs:
        return CaseResult("FAIL", "step1 no tool_calls", [rec("initial", p1, summarize_openai_response(r1))])
    tc = tcs[0]
    p2 = {"max_tokens": 256, "tools": [WEATHER_TOOL_OPENAI], "tool_choice": "auto",
          "messages": [
              p1["messages"][0],
              {"role": "assistant", "content": r1.json()["choices"][0]["message"].get("content") or "", "tool_calls": [tc]},
              {"role": "tool", "tool_call_id": tc["id"], "content": "72 degrees and sunny"}]}
    r2 = c.message(p2)
    if r2.status_code != 200:
        return CaseResult("FAIL", f"step2 HTTP {r2.status_code}: {r2.text[:200]}",
                          [rec("initial", p1, summarize_openai_response(r1)),
                           rec("tool_result", p2, summarize_openai_response(r2))])
    text2 = r2.json()["choices"][0]["message"].get("content") or ""
    ok = len(text2.strip()) > 0 and ("72" in text2 or "sunny" in text2.lower())
    return CaseResult("PASS" if ok else "FAIL", f"final={text2[:200]!r}",
                      [rec("initial", p1, summarize_openai_response(r1)),
                       rec("tool_result", p2, summarize_openai_response(r2))])


def o_tool_stream(c):
    p = {"max_tokens": 256, "tools": [WEATHER_TOOL_OPENAI], "tool_choice": "auto",
         "messages": [{"role": "user", "content": "What's the weather in Boston? Use the get_weather tool."}]}
    r = c.stream(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("initial", p, {"http_status": r.status_code, "body": r.text[:300]})])
    events, raw, ttfb_ev, ttfb, total = c._read_stream(r)
    msg, errors = OpenAIClient.parse_sse(events)
    ok = False
    detail = f"errors={errors} tool_calls={msg['tool_calls']}"
    if msg["tool_calls"]:
        try:
            args = json.loads(msg["tool_calls"][0]["arguments"])
            ok = not errors and isinstance(args, dict) and "city" in args
            detail += f" parsed={args}"
        except Exception as e:
            detail += f" parse_error={e}"
    return CaseResult("PASS" if ok else "FAIL", detail,
                      [rec("initial", p, {"http_status": r.status_code, "errors": errors, "detail": detail})])


def o_messages_system_blocks(c):
    p = {"max_tokens": 256,
         "messages": [{"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant that answers concisely."}]},
                      {"role": "user", "content": "What is the capital of Spain? Answer with just the city name."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("system_blocks", p, summarize_openai_response(r))])
    text = r.json()["choices"][0]["message"].get("content") or ""
    ok = "madrid" in text.lower()
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:120]!r}", [rec("system_blocks", p, summarize_openai_response(r))])


def o_messages_system_string(c):
    p = {"max_tokens": 256,
         "messages": [{"role": "system", "content": "You are a helpful assistant that answers concisely."},
                      {"role": "user", "content": "What is the capital of Spain? Answer with just the city name."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("system_string", p, summarize_openai_response(r))])
    text = r.json()["choices"][0]["message"].get("content") or ""
    ok = "madrid" in text.lower()
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:120]!r}", [rec("system_string", p, summarize_openai_response(r))])


def o_messages_manual_conversation_history_blocks(c):
    p = {"max_tokens": 256, "messages": [
        {"role": "user", "content": [{"type": "text", "text": "Hi, my favorite color is teal."}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Got it, teal."}]},
        {"role": "user", "content": [{"type": "text", "text": "What is my favorite color? Answer with just the color name."}]}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("history_blocks", p, summarize_openai_response(r))])
    text = r.json()["choices"][0]["message"].get("content") or ""
    ok = "teal" in text.lower()
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:120]!r}", [rec("history_blocks", p, summarize_openai_response(r))])


def o_messages_metadata_acceptance(c):
    p = {"max_tokens": 256, "user": RUN_ID,
         "messages": [{"role": "user", "content": "What is the capital of Portugal? Answer with just the city name."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("metadata_acceptance", p, summarize_openai_response(r))])
    text = r.json()["choices"][0]["message"].get("content") or ""
    ok = "lisbon" in text.lower()
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:120]!r}", [rec("metadata_acceptance", p, summarize_openai_response(r))])


def o_messages_service_tier_acceptance(c):
    p = {"max_tokens": 256, "service_tier": "auto",
         "messages": [{"role": "user", "content": "What is the capital of Portugal? Answer with just the city name."}]}
    r = c.message(p)
    if r.status_code != 200:
        return CaseResult("FAIL", f"HTTP {r.status_code}: {r.text[:200]}", [rec("service_tier_acceptance", p, summarize_openai_response(r))])
    text = r.json()["choices"][0]["message"].get("content") or ""
    ok = "lisbon" in text.lower()
    return CaseResult("PASS" if ok else "FAIL", f"answer={text[:120]!r}", [rec("service_tier_acceptance", p, summarize_openai_response(r))])


def o_messages_thinking_disabled(c):
    # OpenAI compatible-mode: try explicit disable params; fall back to default behavior.
    base = {"max_tokens": 256, "messages": [{"role": "user", "content": "What is 5 + 7? Answer with just the number."}]}
    variants = [
        {"thinking": {"type": "disabled"}},
        {"enable_thinking": False},
        {"reasoning_effort": "none"},
    ]
    last = None
    for extra in variants:
        p = dict(base)
        p.update(extra)
        r = c.message(p)
        last = (p, r)
        if r.status_code == 200:
            msg = r.json()["choices"][0]["message"]
            text = msg.get("content") or ""
            no_reasoning = not (msg.get("reasoning_content") or "").strip() and "<think>" not in text
            n = first_number(text)
            ok = no_reasoning and n is not None and abs(n - 12) < 1e-9
            return CaseResult("PASS" if ok else "FAIL",
                              f"param={extra} no_reasoning={no_reasoning} answer={text[:120]!r}",
                              [rec("thinking_disabled", p, summarize_openai_response(r))])
    p, r = last
    return CaseResult("FAIL", f"no disable-variant accepted; last HTTP {r.status_code}: {r.text[:200]}",
                      [rec("thinking_disabled", p, summarize_openai_response(r))])


def o_messages_reasoning_tool_roundtrip_stream(c):
    name, extra = _o_reasoning_probe(c)
    p1 = {"max_tokens": 2048, "tools": [WEATHER_TOOL_OPENAI],
          "messages": [{"role": "user", "content": "Figure out if you need current weather data to answer 'what should I wear in Boston today', and if so call get_weather."}]}
    p1.update(extra)
    r1 = c.stream(p1)
    if r1.status_code != 200:
        return CaseResult("FAIL", f"step1 HTTP {r1.status_code}: {r1.text[:200]}", [rec("reasoning_tool_call", p1, {"http_status": r1.status_code, "body": r1.text[:300]})])
    events1, _, _, _, _ = c._read_stream(r1)
    msg1, errors1 = OpenAIClient.parse_sse(events1)
    if errors1:
        return CaseResult("FAIL", f"step1 stream errors: {errors1}",
                          [rec("reasoning_tool_call", p1, {"http_status": r1.status_code, "errors": errors1})])
    if not msg1["tool_calls"]:
        return CaseResult("FAIL", f"step1 no tool_calls (content={msg1['content'][:150]!r})",
                          [rec("reasoning_tool_call", p1, {"http_status": r1.status_code, "content": msg1["content"][:200]})])
    tc = msg1["tool_calls"][0]
    reasoning1 = msg1["reasoning_content"]
    p2 = {"max_tokens": 2048, "tools": [WEATHER_TOOL_OPENAI],
          "messages": [
              p1["messages"][0],
              {"role": "assistant", "content": msg1["content"] or "",
               **({"reasoning_content": reasoning1} if reasoning1 else {}),
               "tool_calls": [{"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}}]},
              {"role": "tool", "tool_call_id": tc["id"], "content": "72 degrees and sunny"}]}
    p2.update(extra)
    r2 = c.stream(p2)
    if r2.status_code != 200:
        return CaseResult("FAIL", f"step2 HTTP {r2.status_code}: {r2.text[:200]}",
                          [rec("reasoning_tool_call", p1, {"http_status": r1.status_code}),
                           rec("reasoning_tool_result_roundtrip", p2, {"http_status": r2.status_code, "body": r2.text[:300]})])
    events2, _, _, _, _ = c._read_stream(r2)
    msg2, errors2 = OpenAIClient.parse_sse(events2)
    ok = not errors2 and len(msg2["content"].strip()) > 0
    return CaseResult("PASS" if ok else "FAIL", f"step2 errors={errors2} final={msg2['content'][:200]!r}",
                      [rec("reasoning_tool_call", p1, {"http_status": r1.status_code, "ok": True}),
                       rec("reasoning_tool_result_roundtrip", p2, {"http_status": r2.status_code, "errors": errors2, "text": msg2["content"][:300]})])


# ---------------------------------------------------------------------------
# Case registry
# ---------------------------------------------------------------------------

ANTHROPIC_CASES = [
    ("basic_fact", "core", "Simple known-answer prompt; asserts the canonical answer is present.", a_basic_fact),
    ("basic_math", "core", "Small arithmetic problem; asserts the parsed numeric answer is exact.", a_basic_math),
    ("cache", "core", "Exercises signature-specific cache fields; asserts the request succeeds and any returned cache usage is non-negative.", a_cache),
    ("generation_parameters", "core", "Exercises supported sampling/length fields; asserts only that the request is accepted with non-empty output.", a_generation_parameters),
    ("go_generation", "core", "Generates a small Go function; asserts non-empty, code-shaped output.", a_go_generation),
    ("instruction_following", "core", "System/instructions plus an output constraint; asserts the required token is present and the forbidden token is absent.", a_instruction_following),
    ("invalid_request", "core", "Sends a deliberately signature-invalid payload; expects a structured 4xx rejection.", a_invalid_request),
    ("multi_turn", "core", "Two-turn conversation; asserts the model recalls in-context facts.", a_multi_turn),
    ("multimodal_image", "core", "Asks about an embedded deterministic image; asserts the answer identifies the known color.", a_multimodal_image),
    ("reasoning", "core", "Enables reasoning/thinking for a problem with a known answer; asserts the answer is correct and a reasoning block was produced.", a_reasoning),
    ("reasoning_tool_roundtrip", "core", "Combines reasoning with a tool roundtrip, preserving the provider's thought signature through the follow-up request.", a_reasoning_tool_roundtrip),
    ("stop_sequence", "core", "Stops generation at a unique marker; asserts nothing after the marker was produced.", a_stop_sequence),
    ("stream_text", "core", "Streams a normal answer; asserts a valid terminal event and non-empty reconstructed text.", a_stream_text),
    ("stream_usage", "core", "Streams with usage requested; asserts structurally valid, non-negative usage.", a_stream_usage),
    ("structured_output", "core", "Requests the fixed known JSON schema; asserts the output parses and validates against it.", a_structured_output),
    ("tool_auto", "core", "Offers one function tool with tool_choice=auto; asserts exactly one valid call to it.", a_tool_auto),
    ("tool_forced", "core", "Forces a specific function tool; asserts only the forced tool is called.", a_tool_forced),
    ("tool_roundtrip", "core", "Feeds a synthetic tool result back to the model; asserts the final answer uses it.", a_tool_roundtrip),
    ("tool_stream", "core", "Streams a tool call; asserts the reconstructed arguments parse as valid JSON.", a_tool_stream),
    ("messages_block_level_cache_control", "messages", "cache_control set on a specific content block rather than the top-level request field.", a_messages_block_level_cache_control),
    ("messages_inference_geo_acceptance", "messages", "inference_geo=us acceptance.", a_messages_inference_geo_acceptance),
    ("messages_manual_conversation_history_blocks", "messages", "Manually constructed conversation history using content block arrays.", a_messages_manual_conversation_history_blocks),
    ("messages_metadata_acceptance", "messages", "Synthetic user metadata acceptance.", a_messages_metadata_acceptance),
    ("messages_reasoning_tool_roundtrip_stream", "messages", "Streaming reasoning + tool roundtrip: extended thinking decides on a tool call, then the thought signature and tool result are round-tripped in a second streamed request.", a_messages_reasoning_tool_roundtrip_stream),
    ("messages_service_tier_acceptance", "messages", "service_tier=auto acceptance.", a_messages_service_tier_acceptance),
    ("messages_system_blocks", "messages", "System prompt encoded as an array of system content blocks.", a_messages_system_blocks),
    ("messages_system_string", "messages", "System prompt encoded as a plain JSON string.", a_messages_system_string),
    ("messages_thinking_disabled", "messages", "thinking.type=disabled still answers a simple prompt normally.", a_messages_thinking_disabled),
    ("messages_tool_choice_any", "messages", "tool_choice type=any forces the model to use some tool, not necessarily a specific one.", a_messages_tool_choice_any),
]

OPENAI_CASES = [
    ("basic_fact", "core", "Simple known-answer prompt; asserts the canonical answer is present.", o_basic_fact),
    ("basic_math", "core", "Small arithmetic problem; asserts the parsed numeric answer is exact.", o_basic_math),
    ("generation_parameters", "core", "Exercises sampling fields (temperature/top_p/top_k); asserts acceptance with non-empty output.", o_generation_parameters),
    ("go_generation", "core", "Generates a small Go function; asserts non-empty, code-shaped output.", o_go_generation),
    ("instruction_following", "core", "System message plus an output constraint; asserts the required token is present and the forbidden token is absent.", o_instruction_following),
    ("invalid_request", "core", "Sends a deliberately invalid payload (max_tokens=-1); expects a structured 4xx rejection.", o_invalid_request),
    ("multi_turn", "core", "Two-turn conversation; asserts the model recalls in-context facts.", o_multi_turn),
    ("multimodal_image", "core", "Asks about an embedded deterministic image (image_url data URL); asserts the answer identifies the known color.", o_multimodal_image),
    ("reasoning", "core", "Enables reasoning (discovered param) for a known-answer problem; asserts correct answer plus reasoning content.", o_reasoning),
    ("reasoning_tool_roundtrip", "core", "Combines reasoning with a tool roundtrip; asserts the final answer uses the tool result.", o_reasoning_tool_roundtrip),
    ("stop_sequence", "core", "stop=[...] stops generation at a unique marker; asserts nothing after the marker.", o_stop_sequence),
    ("stream_text", "core", "Streams a normal answer (SSE chunks); asserts [DONE] terminal marker and non-empty text.", o_stream_text),
    ("stream_usage", "core", "Streams with stream_options.include_usage; asserts valid non-negative usage.", o_stream_usage),
    ("structured_output", "core", "Requests a fixed JSON schema via response_format; asserts the output parses and validates.", o_structured_output),
    ("tool_auto", "core", "Offers one function tool with tool_choice=auto; asserts exactly one valid call.", o_tool_auto),
    ("tool_forced", "core", "Forces a specific function tool (tool_choice={type:function}); asserts only the forced tool is called.", o_tool_forced),
    ("tool_roundtrip", "core", "Feeds a synthetic tool result back (role=tool); asserts the final answer uses it.", o_tool_roundtrip),
    ("tool_stream", "core", "Streams a tool call; asserts the reconstructed arguments parse as valid JSON.", o_tool_stream),
    ("messages_manual_conversation_history_blocks", "messages", "Conversation history using content-part arrays.", o_messages_manual_conversation_history_blocks),
    ("messages_metadata_acceptance", "messages", "user field (metadata equivalent) acceptance.", o_messages_metadata_acceptance),
    ("messages_reasoning_tool_roundtrip_stream", "messages", "Streaming reasoning + tool roundtrip in two streamed requests.", o_messages_reasoning_tool_roundtrip_stream),
    ("messages_service_tier_acceptance", "messages", "service_tier=auto acceptance.", o_messages_service_tier_acceptance),
    ("messages_system_blocks", "messages", "System prompt encoded as an array of content parts.", o_messages_system_blocks),
    ("messages_system_string", "messages", "System prompt encoded as a plain string.", o_messages_system_string),
    ("messages_thinking_disabled", "messages", "Explicit thinking-disable param still answers normally with no reasoning content.", o_messages_thinking_disabled),
    ("messages_tool_choice_any", "messages", "tool_choice=required forces the model to use some tool.", o_messages_tool_choice_any),
]

OPENAI_NA = [
    ("cache", "core", "Anthropic top-level cache_control field has no OpenAI equivalent (prompt caching is implicit)."),
    ("messages_block_level_cache_control", "messages", "Anthropic block-level cache_control has no OpenAI equivalent."),
    ("messages_inference_geo_acceptance", "messages", "inference_geo is an Anthropic-specific request field."),
]


def make_client(target_id):
    cfg = TARGETS[target_id]
    if cfg["style"] == "anthropic":
        return AnthropicClient(cfg)
    return OpenAIClient(cfg)


# ---------------------------------------------------------------------------
# Functional phase
# ---------------------------------------------------------------------------

def run_functional(target_id, reps=2, smoke=False, only=None):
    client = make_client(target_id)
    cases = ANTHROPIC_CASES if client.style == "anthropic" else OPENAI_CASES
    if smoke:
        cases = [c for c in cases if c[0] in ("basic_fact", "stream_text", "tool_auto")]
    if only:
        cases = [c for c in cases if c[0] in only]
    results = []
    for name, category, desc, fn in cases:
        execs = []
        statuses = []
        for rep in range(1, reps + 1):
            try:
                cr = fn(client)
                status, evidence, records = cr.status, cr.evidence, cr.records
            except ApiError as e:
                status, evidence, records = "FAIL", f"ApiError: {e}", []
            except Exception as e:
                status, evidence, records = "FAIL", f"harness error: {type(e).__name__}: {e}", []
            execs.append({"repetition": rep, "status": status, "evidence": evidence, "records": records})
            statuses.append(status)
            print(f"  [{target_id}] {name} rep{rep}: {status} | {evidence[:140]}")
        n_pass = sum(1 for s in statuses if s == "PASS")
        n_unsupported = sum(1 for s in statuses if s == "UNSUPPORTED")
        if n_pass == len(statuses):
            agg = "PASS"
        elif n_unsupported == len(statuses):
            agg = "UNSUPPORTED"
        elif n_pass + n_unsupported == len(statuses):
            agg = "FLAKY"
        elif n_pass == 0 and n_unsupported == 0:
            agg = "FAIL"
        else:
            agg = "FLAKY"
        results.append({"case": name, "category": category, "description": desc,
                        "status": agg, "executions": execs})
    # N/A cases for openai
    if client.style == "openai" and not smoke:
        for name, category, why in OPENAI_NA:
            results.append({"case": name, "category": category, "description": why,
                            "status": "N/A", "executions": []})
    return {"target_id": target_id, "label": TARGETS[target_id]["label"],
            "style": client.style, "model": client.model,
            "cases": results, "http_stats": client.stats}


# ---------------------------------------------------------------------------
# Benchmark phases
# ---------------------------------------------------------------------------

def _bench_one(client, prompt, max_tokens):
    """One streaming benchmark request. Returns dict with latency + answer."""
    if client.style == "anthropic":
        p = {"max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]}
    else:
        p = {"max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}],
             "stream_options": {"include_usage": True}}
    t0 = time.monotonic()
    try:
        r = client.stream(p)
    except ApiError as e:
        return {"ok": False, "error": str(e), "ttfb_ms": None, "total_ms": (time.monotonic() - t0) * 1000}
    if r.status_code != 200:
        return {"ok": False, "error": f"HTTP {r.status_code}: {r.text[:200]}",
                "ttfb_ms": None, "total_ms": (time.monotonic() - t0) * 1000}
    try:
        events, raw, ttfb_ev, ttfb, total = client._read_stream(r)
    except requests.RequestException as e:
        return {"ok": False, "error": f"stream interrupted: {type(e).__name__}: {str(e)[:200]}",
                "ttfb_ms": None, "total_ms": (time.monotonic() - t0) * 1000}
    if client.style == "anthropic":
        msg, errors = AnthropicClient.parse_sse(events)
        text = text_of(msg["content"])
        stop = msg.get("stop_reason")
        usage = msg.get("usage")
        err = "; ".join(errors) if errors else None
    else:
        msg, errors = OpenAIClient.parse_sse(events)
        text = msg["content"]
        stop = msg.get("finish_reason")
        usage = msg.get("usage")
        err = "; ".join(errors) if errors else None
    return {"ok": True, "ttfb_ms": (ttfb * 1000) if ttfb else None,
            "ttfb_event_ms": (ttfb_ev * 1000) if ttfb_ev else None,
            "total_ms": total * 1000, "text": text, "stop_reason": stop,
            "usage": usage, "stream_errors": err}


def percentile(values, p):
    if not values:
        return None
    vs = sorted(values)
    k = (len(vs) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(vs) - 1)
    if f == c:
        return vs[f]
    return vs[f] + (vs[c] - vs[f]) * (k - f)


def summarize_bench(samples):
    ok = [s for s in samples if s and s.get("ok")]
    fail = [s for s in samples if not (s and s.get("ok"))]
    ttfb = [s["ttfb_ms"] for s in ok if s["ttfb_ms"] is not None]
    ttfb_ev = [s["ttfb_event_ms"] for s in ok if s.get("ttfb_event_ms") is not None]
    total = [s["total_ms"] for s in ok if s["total_ms"] is not None]

    def stats(values):
        if not values:
            return {"mean": None, "p50": None, "p90": None, "p95": None, "p99": None}
        return {
            "mean": round(sum(values) / len(values), 1),
            "p50": round(percentile(values, 50), 1),
            "p90": round(percentile(values, 90), 1),
            "p95": round(percentile(values, 95), 1),
            "p99": round(percentile(values, 99), 1),
        }

    return {
        "requests": len(samples),
        "success": len(ok),
        "failures": len(fail),
        "ttfb_ms": stats(ttfb),
        "ttfb_event_ms": stats(ttfb_ev),
        "total_ms": stats(total),
        "failure_details": [{"error": s.get("error")} for s in fail[:10]],
        "answers": [s.get("text", "")[:2000] for s in ok],
    }


def run_sequential(target_id, n=50, max_tokens=4096):
    client = make_client(target_id)
    samples = []
    for i in range(n):
        s = _bench_one(client, BALOTO_PROMPT, max_tokens)
        samples.append(s)
        print(f"  [{target_id}] seq {i+1}/{n}: {'ok' if s['ok'] else 'FAIL'} ttfb={s['ttfb_ms'] and int(s['ttfb_ms'])}ms total={int(s['total_ms'])}ms")
    return {"phase": "sequential", **summarize_bench(samples), "raw": samples}


def run_concurrent(target_id, n=100, concurrency=30, max_tokens=4096):
    client = make_client(target_id)
    samples = [None] * n
    lock = threading.Lock()
    idx = {"i": 0}

    def worker():
        while True:
            with lock:
                i = idx["i"]
                if i >= n:
                    return
                idx["i"] += 1
            try:
                s = _bench_one(client, BALOTO_PROMPT, max_tokens)
            except Exception as e:
                s = {"ok": False, "error": f"harness error: {type(e).__name__}: {e}",
                     "ttfb_ms": None, "total_ms": None}
            with lock:
                samples[i] = s
                done = idx["i"]
            status = "ok" if s["ok"] else f"FAIL ({s.get('error', '')[:80]})"
            total = int(s["total_ms"]) if s.get("total_ms") else -1
            print(f"  [{target_id}] conc {done}/{n}: {status} total={total}ms")

    with ThreadPoolExecutor(max_workers=concurrency):
        threads = []
        for _ in range(concurrency):
            t = threading.Thread(target=worker)
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
    return {"phase": "concurrent", **summarize_bench(samples), "raw": samples}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, help="target id or 'all'")
    ap.add_argument("--phase", default="all", choices=["all", "functional", "sequential", "concurrent"])
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--seq-n", type=int, default=50)
    ap.add_argument("--conc-n", type=int, default=100)
    ap.add_argument("--conc-c", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--frugal", action="store_true", help="cap max_tokens/thinking budgets to minimize token usage")
    ap.add_argument("--only", default=None, help="comma-separated case names")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.frugal:
        global FRUGAL
        FRUGAL = True

    target_ids = list(TARGETS.keys()) if args.target == "all" else [args.target]
    only = args.only.split(",") if args.only else None
    outdir = args.out or os.path.join("results", RUN_ID)
    os.makedirs(outdir, exist_ok=True)

    for tid in target_ids:
        print(f"\n===== TARGET {tid} ({TARGETS[tid]['label']}) =====")
        path = os.path.join(outdir, f"{tid}.json")
        result = {"target_id": tid, "label": TARGETS[tid]["label"],
                  "model": TARGETS[tid]["model"], "style": TARGETS[tid]["style"],
                  "run_id": RUN_ID, "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        # merge with an existing result file so single-phase re-runs keep other phases
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    result.update(json.load(f))
                print(f"(merged existing results from {path})")
            except Exception:
                pass

        def save():
            with open(path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=1)
            print(f"[checkpoint saved -> {path}]")

        if args.phase in ("all", "functional"):
            print(f"-- functional phase (reps={args.reps}, smoke={args.smoke})")
            result["functional"] = run_functional(tid, reps=args.reps, smoke=args.smoke, only=only)
            save()
        if args.phase in ("all", "sequential") and not args.smoke:
            print(f"-- sequential benchmark (n={args.seq_n})")
            result["sequential"] = run_sequential(tid, n=args.seq_n)
            save()
        if args.phase in ("all", "concurrent") and not args.smoke:
            print(f"-- concurrent benchmark (n={args.conc_n}, c={args.conc_c})")
            result["concurrent"] = run_concurrent(tid, n=args.conc_n, concurrency=args.conc_c)
            save()
        result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        save()


if __name__ == "__main__":
    main()

