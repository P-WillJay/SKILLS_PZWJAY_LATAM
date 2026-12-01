# -*- coding: utf-8 -*-
"""Agentic / tool-use cases (ported from the proven bench_agentic.py suite).

Each case takes a target dict {id, style, base, key, model} and returns
{status, evidence, ...}. Statuses: PASS / FAIL / SKIP / LENIENT / ERROR.

LENIENT is used for "accepted but should arguably be rejected" (e.g.
mismatched tool id) - the runner maps it to FLAKY with a note, since all
three measured vendors were lenient here and clients must self-check.
"""
import json
import time

import requests

MAX_TOK_TOOLS = 2048   # forced thinking needs headroom
MAX_TOK_PLAIN = 1024

# ---- shared tool definitions ----
WX = {"name": "get_weather", "description": "Get the current weather for a city",
      "input_schema": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}
TM = {"name": "get_time", "description": "Get the current local time for a city",
      "input_schema": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}
TOOLS_A = [WX, TM]
TOOLS_O = [{"type": "function", "function": {"name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                           "required": ["city"]}}},
           {"type": "function", "function": {"name": "get_time",
            "description": "Get the current local time for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                           "required": ["city"]}}}]


def big_tools_a():
    extra = [{"name": "tool_%02d" % i,
              "description": "Utility function number %d for file management tasks. Not related to weather or time." % i,
              "input_schema": {"type": "object", "properties": {"path": {"type": "string"}},
                               "required": ["path"]}} for i in range(1, 15)]
    return extra + [WX]


def big_tools_o():
    return [{"type": "function", "function": {"name": "tool_%02d" % i,
             "description": "Utility function number %d for file management tasks. Not related to weather or time." % i,
             "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                            "required": ["path"]}}} for i in range(1, 15)] + [TOOLS_O[0]]


LONG_SYSTEM = ("You are a coding assistant embedded in an agentic CLI tool. " +
               "You help software engineers by reading files, editing code, running commands and answering questions. "
               "Be concise and precise. Follow the user's instructions exactly. "
               "When you need information you cannot know, call the provided tools instead of guessing. ") * 40


# ---- request/response recorder --------------------------------------------
# Enabled per case by run_agentic() / run_extra() / run_forced_matrix():
# every post() call inside a case appends {step, request, response} to a
# buffer, so the report can show the complete input/output of EVERY case
# (PASS included), not just non-PASS evidence strings. Streamed responses
# are captured as raw SSE lines through a transparent proxy, bounded by
# STREAM_LINE_CAP. Perf runs and probes keep recording off.
_REC = {"on": False, "buf": None}
STREAM_LINE_CAP = 300


def rec_start():
    _REC["on"] = True
    _REC["buf"] = []


def rec_stop():
    buf = _REC["buf"] or []
    _REC["on"] = False
    _REC["buf"] = None
    return buf


class _RecStream:
    """Transparent proxy over a streamed response; collects SSE lines."""

    def __init__(self, r, sink):
        self._r = r
        self._sink = sink

    def iter_lines(self, **kw):
        for line in self._r.iter_lines(**kw):
            if len(self._sink) < STREAM_LINE_CAP:
                self._sink.append(line if isinstance(line, str)
                                   else line.decode("utf-8", "replace"))
            elif len(self._sink) == STREAM_LINE_CAP:
                self._sink.append("... (SSE stream truncated at %d lines)" % STREAM_LINE_CAP)
            yield line

    def __getattr__(self, name):
        return getattr(self._r, name)


def _rec_note(body, r, err, stream):
    """Record one request/response pair when recording is on; returns the
    response object the caller should use (a recording proxy for streams)."""
    if not _REC["on"]:
        return r
    resp = {"error": err} if err else None
    if r is not None:
        resp = {"http_status": r.status_code}
        if stream:
            sink = []
            resp["stream"] = True
            resp["stream_events"] = sink
        else:
            try:
                resp["body"] = r.json()
            except ValueError:
                resp["body_raw"] = (r.text or "")[:4000]
    _REC["buf"].append({"step": "req%d" % (len(_REC["buf"]) + 1),
                        "request": body, "response": resp})
    if r is not None and stream:
        return _RecStream(r, resp["stream_events"])
    return r


def post(t, body, stream=False):
    if t["style"] == "anthropic":
        url = t["base"].rstrip("/") + "/v1/messages"
        headers = {"x-api-key": t["key"], "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
    else:
        url = t["base"].rstrip("/") + "/chat/completions"
        headers = {"Authorization": "Bearer " + t["key"], "content-type": "application/json"}
    for attempt in range(3):
        try:
            r = requests.post(url, headers=headers, json=body, stream=stream,
                              timeout=(180, 300))
        except requests.RequestException as e:
            if attempt == 2:
                return _rec_note(body, None, repr(e), stream), None
            time.sleep(10)
            continue
        if r.status_code in (429, 500, 502, 503) and attempt < 2:
            time.sleep(15)
            continue
        return _rec_note(body, r, None, stream), None
    return _rec_note(body, None, "exhausted retries", stream), None


def a_body(t, **kw):
    b = {"model": t["model"], "max_tokens": kw.pop("max_tokens", MAX_TOK_TOOLS),
         "messages": kw.pop("messages")}
    b.update(kw)
    return b


def o_body(t, **kw):
    b = {"model": t["model"], "max_tokens": kw.pop("max_tokens", MAX_TOK_TOOLS),
         "messages": kw.pop("messages")}
    b.update(kw)
    return b


# ============ Anthropic-style cases ============

def a_case_parallel(t):
    body = a_body(t, tools=TOOLS_A, tool_choice={"type": "auto"},
                  messages=[{"role": "user", "content":
                             "What is the current weather and the current local time in Paris? Use the tools for both."}])
    r, err = post(t, body)
    if err:
        return {"status": "FAIL", "evidence": "request error: " + err}
    if r.status_code != 200:
        return {"status": "FAIL", "evidence": "HTTP %d: %s" % (r.status_code, r.text[:300])}
    b = r.json()
    tu = [c for c in b.get("content", []) if c.get("type") == "tool_use"]
    ok = len(tu) >= 2 and b.get("stop_reason") == "tool_use"
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "tool_use blocks=%d names=%s stop_reason=%s usage=%s" % (
                len(tu), [x["name"] for x in tu], b.get("stop_reason"), b.get("usage")),
            "tool_uses": tu, "usage": b.get("usage")}


def a_case_roundtrip(t, prev):
    if not prev or prev.get("status") != "PASS":
        return {"status": "SKIP", "evidence": "parallel case did not pass"}
    tu = prev["tool_uses"]
    msgs = [{"role": "user", "content":
             "What is the current weather and the current local time in Paris? Use the tools for both."},
            {"role": "assistant", "content": tu},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": tu[0]["id"],
                 "content": "18C, light rain, humidity 80%"},
                {"type": "tool_result", "tool_use_id": tu[1]["id"] if len(tu) > 1 else tu[0]["id"],
                 "content": "14:30 local time"}]}]
    body = a_body(t, tools=TOOLS_A, max_tokens=MAX_TOK_PLAIN, messages=msgs)
    r, err = post(t, body)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    b = r.json()
    text = "".join(c.get("text", "") for c in b.get("content", []) if c.get("type") == "text")
    ok = ("18" in text or "rain" in text.lower()) and "14:30" in text
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "final text: %r (mentions both results: %s)" % (text[:250], ok)}


def a_case_choice_none(t):
    body = a_body(t, tools=TOOLS_A, tool_choice={"type": "none"}, max_tokens=MAX_TOK_PLAIN,
                  messages=[{"role": "user", "content": "What is the capital of France? Answer directly."}])
    r, err = post(t, body)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s body=%s" % (
            err, getattr(r, "status_code", None), (r.text[:200] if r is not None else ""))}
    b = r.json()
    tu = [c for c in b.get("content", []) if c.get("type") == "tool_use"]
    text = "".join(c.get("text", "") for c in b.get("content", []) if c.get("type") == "text")
    ok = len(tu) == 0 and "paris" in text.lower()
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "tool_use=%d text=%r stop=%s" % (len(tu), text[:200], b.get("stop_reason"))}


def a_case_is_error(t):
    msgs = [{"role": "user", "content": "What is the weather in Paris?"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_01ERR", "name": "get_weather",
                 "input": {"city": "Paris"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_01ERR",
                 "content": "ERROR: weather service temporarily unavailable (timeout)",
                 "is_error": True}]}]
    body = a_body(t, tools=TOOLS_A, max_tokens=MAX_TOK_PLAIN, messages=msgs)
    r, err = post(t, body)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    b = r.json()
    text = "".join(c.get("text", "") for c in b.get("content", []) if c.get("type") == "text")
    ok = len(text.strip()) > 0
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "is_error tool_result accepted, model replied: %r" % text[:250]}


def a_case_bad_id(t):
    msgs = [{"role": "user", "content": "What is the weather in Paris?"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_01AAA", "name": "get_weather",
                 "input": {"city": "Paris"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_01MISMATCH",
                 "content": "18C, light rain"}]}]
    body = a_body(t, tools=TOOLS_A, max_tokens=MAX_TOK_PLAIN, messages=msgs)
    r, err = post(t, body)
    if err:
        return {"status": "FAIL", "evidence": "request error: " + err}
    if r.status_code == 400:
        return {"status": "PASS", "evidence": "HTTP 400 (strict id validation): %s" % r.text[:250]}
    if r.status_code == 200:
        b = r.json()
        text = "".join(c.get("text", "") for c in b.get("content", []) if c.get("type") == "text")
        return {"status": "LENIENT", "evidence": "HTTP 200 - mismatched tool_use_id silently accepted; reply: %r" % text[:200]}
    return {"status": "FAIL", "evidence": "HTTP %d: %s" % (r.status_code, r.text[:250])}


def a_case_large_tools(t):
    body = a_body(t, tools=big_tools_a(), tool_choice={"type": "auto"},
                  messages=[{"role": "user", "content": "What is the current weather in Paris?"}])
    r, err = post(t, body)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    b = r.json()
    tu = [c for c in b.get("content", []) if c.get("type") == "tool_use"]
    ok = len(tu) == 1 and tu[0]["name"] == "get_weather"
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "16 tool defs; selected=%s (expected get_weather) stop=%s" % (
                [x["name"] for x in tu], b.get("stop_reason"))}


def a_case_stream_delta(t):
    body = a_body(t, tools=TOOLS_A, tool_choice={"type": "auto"}, stream=True,
                  messages=[{"role": "user", "content": "What is the weather in Paris? Use the tool."}])
    t0 = time.monotonic()
    r, err = post(t, body, stream=True)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    event_types = []
    t_first_delta = None
    n_json_deltas = 0
    for raw in r.iter_lines(decode_unicode=True):
        if not raw or not raw.startswith("data:"):
            continue
        try:
            obj = json.loads(raw[5:].strip())
        except ValueError:
            continue
        et = obj.get("type")
        if et:
            if et not in event_types:
                event_types.append(et)
        if et == "content_block_delta" and obj.get("delta", {}).get("type") == "input_json_delta":
            n_json_deltas += 1
            if t_first_delta is None:
                t_first_delta = (time.monotonic() - t0) * 1000
    total = (time.monotonic() - t0) * 1000
    ok = n_json_deltas >= 1
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "input_json_delta chunks=%d, time-to-first-tool-arg-delta=%s, total=%.1fs, events=%s" % (
                n_json_deltas, ("%.2fs" % (t_first_delta / 1000)) if t_first_delta else "none",
                total / 1000, event_types),
            "ttfd_ms": t_first_delta, "total_ms": total}


def a_case_cache(t):
    sys_block = [{"type": "text", "text": LONG_SYSTEM, "cache_control": {"type": "ephemeral"}}]
    body = a_body(t, max_tokens=MAX_TOK_PLAIN, system=sys_block,
                  messages=[{"role": "user", "content": "Name one color. One word."}])
    u1 = u2 = None
    for i in range(2):
        r, err = post(t, body)
        if err or r.status_code != 200:
            return {"status": "FAIL", "evidence": "req %d err=%s http=%s" % (
                i + 1, err, getattr(r, "status_code", None))}
        u = r.json().get("usage") or {}
        if i == 0:
            u1 = u
        else:
            u2 = u
    read2 = u2.get("cache_read_input_tokens")
    ok = read2 is not None and read2 > 0
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "req1 usage=%s ; req2 usage=%s (cache_read on 2nd: %s)" % (u1, u2, read2)}


def a_case_thinking_tools(t):
    body = a_body(t, tools=TOOLS_A, thinking={"type": "enabled", "budget_tokens": 1024},
                  messages=[{"role": "user", "content": "What is the weather in Paris? Use the tool."}])
    r, err = post(t, body)
    if err:
        return {"status": "FAIL", "evidence": "request error: " + err}
    if r.status_code != 200:
        return {"status": "FAIL", "evidence": "HTTP %d: %s" % (r.status_code, r.text[:300])}
    b = r.json()
    types = [c.get("type") for c in b.get("content", [])]
    ok = "thinking" in types and "tool_use" in types
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "content block types=%s stop=%s usage=%s" % (types, b.get("stop_reason"), b.get("usage"))}


# ============ OpenAI-style cases ============

def o_msg_tool_uses(m):
    return m.get("tool_calls") or []


def o_case_parallel(t):
    body = o_body(t, tools=TOOLS_O, tool_choice="auto", parallel_tool_calls=True,
                  messages=[{"role": "user", "content":
                             "What is the current weather and the current local time in Paris? Use the tools for both."}])
    r, err = post(t, body)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s %s" % (
            err, getattr(r, "status_code", None), (r.text[:200] if r is not None else ""))}
    b = r.json()
    m = b["choices"][0]["message"]
    tc = o_msg_tool_uses(m)
    ok = len(tc) >= 2 and b["choices"][0].get("finish_reason") == "tool_calls"
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "tool_calls=%d names=%s finish=%s usage=%s" % (
                len(tc), [x["function"]["name"] for x in tc],
                b["choices"][0].get("finish_reason"), b.get("usage")),
            "tool_calls": tc}


def o_case_roundtrip(t, prev):
    if not prev or prev.get("status") != "PASS":
        return {"status": "SKIP", "evidence": "parallel case did not pass"}
    tc = prev["tool_calls"]
    msgs = [{"role": "user", "content":
             "What is the current weather and the current local time in Paris? Use the tools for both."},
            {"role": "assistant", "content": None, "tool_calls": tc}]
    for x, res in zip(tc, ["18C, light rain, humidity 80%", "14:30 local time"]):
        msgs.append({"role": "tool", "tool_call_id": x["id"], "content": res})
    body = o_body(t, tools=TOOLS_O, max_tokens=MAX_TOK_PLAIN, messages=msgs)
    r, err = post(t, body)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    b = r.json()
    text = b["choices"][0]["message"].get("content") or ""
    ok = ("18" in text or "rain" in text.lower()) and "14:30" in text
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "final text: %r (mentions both: %s)" % (text[:250], ok)}


def o_case_choice_none(t):
    body = o_body(t, tools=TOOLS_O, tool_choice="none", max_tokens=MAX_TOK_PLAIN,
                  messages=[{"role": "user", "content": "What is the capital of France? Answer directly."}])
    r, err = post(t, body)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s %s" % (
            err, getattr(r, "status_code", None), (r.text[:200] if r is not None else ""))}
    b = r.json()
    m = b["choices"][0]["message"]
    text = m.get("content") or ""
    ok = not o_msg_tool_uses(m) and "paris" in text.lower()
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "tool_calls=%d text=%r finish=%s" % (
                len(o_msg_tool_uses(m)), text[:200], b["choices"][0].get("finish_reason"))}


def o_case_is_error(t):
    # OpenAI protocol has no is_error field - emulate with ERROR text in tool content
    msgs = [{"role": "user", "content": "What is the weather in Paris?"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_ERR1", "type": "function",
                 "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "call_ERR1",
             "content": "ERROR: weather service temporarily unavailable (timeout)"}]
    body = o_body(t, tools=TOOLS_O, max_tokens=MAX_TOK_PLAIN, messages=msgs)
    r, err = post(t, body)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    text = r.json()["choices"][0]["message"].get("content") or ""
    return {"status": "PASS" if text.strip() else "FAIL",
            "evidence": "(is_error emulated via ERROR text - no native field) reply: %r" % text[:250]}


def o_case_bad_id(t):
    msgs = [{"role": "user", "content": "What is the weather in Paris?"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_AAA1", "type": "function",
                 "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "call_MISMATCH", "content": "18C, light rain"}]
    body = o_body(t, tools=TOOLS_O, max_tokens=MAX_TOK_PLAIN, messages=msgs)
    r, err = post(t, body)
    if err:
        return {"status": "FAIL", "evidence": "request error: " + err}
    if r.status_code == 400:
        return {"status": "PASS", "evidence": "HTTP 400 (strict id validation): %s" % r.text[:250]}
    if r.status_code == 200:
        text = r.json()["choices"][0]["message"].get("content") or ""
        return {"status": "LENIENT", "evidence": "HTTP 200 - mismatched tool_call_id silently accepted; reply: %r" % text[:200]}
    return {"status": "FAIL", "evidence": "HTTP %d: %s" % (r.status_code, r.text[:250])}


def o_case_large_tools(t):
    body = o_body(t, tools=big_tools_o(), tool_choice="auto",
                  messages=[{"role": "user", "content": "What is the current weather in Paris?"}])
    r, err = post(t, body)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    b = r.json()
    tc = o_msg_tool_uses(b["choices"][0]["message"])
    ok = len(tc) == 1 and tc[0]["function"]["name"] == "get_weather"
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "16 tool defs; selected=%s (expected get_weather) finish=%s" % (
                [x["function"]["name"] for x in tc], b["choices"][0].get("finish_reason"))}


def o_case_stream_delta(t):
    body = o_body(t, tools=TOOLS_O, tool_choice="auto", stream=True,
                  stream_options={"include_usage": True},
                  messages=[{"role": "user", "content": "What is the weather in Paris? Use the tool."}])
    t0 = time.monotonic()
    r, err = post(t, body, stream=True)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    n_arg_chunks = 0
    t_first = None
    for raw in r.iter_lines(decode_unicode=True):
        if not raw or not raw.startswith("data:"):
            continue
        try:
            obj = json.loads(raw[5:].strip())
        except ValueError:
            continue
        for ch in obj.get("choices", []):
            d = ch.get("delta") or {}
            if d.get("tool_calls"):
                n_arg_chunks += 1
                if t_first is None:
                    t_first = (time.monotonic() - t0) * 1000
    total = (time.monotonic() - t0) * 1000
    ok = n_arg_chunks >= 1
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "tool_calls delta chunks=%d, time-to-first-tool-delta=%s, total=%.1fs" % (
                n_arg_chunks, ("%.2fs" % (t_first / 1000)) if t_first else "none", total / 1000),
            "ttfd_ms": t_first, "total_ms": total}


def o_case_cache(t):
    msgs = [{"role": "system", "content": LONG_SYSTEM},
            {"role": "user", "content": "Name one color. One word."}]
    body = o_body(t, max_tokens=MAX_TOK_PLAIN, messages=msgs)
    us = []
    for i in range(2):
        r, err = post(t, body)
        if err or r.status_code != 200:
            return {"status": "FAIL", "evidence": "req %d err=%s http=%s" % (
                i + 1, err, getattr(r, "status_code", None))}
        us.append(r.json().get("usage") or {})
    cached2 = ((us[1].get("prompt_tokens_details") or {}).get("cached_tokens"))
    ok = cached2 is not None and cached2 > 0
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "req1 usage=%s ; req2 usage=%s (cached_tokens on 2nd: %s)" % (us[0], us[1], cached2)}


def o_case_thinking_tools(t):
    body = o_body(t, tools=TOOLS_O, tool_choice="auto",
                  messages=[{"role": "user", "content": "What is the weather in Paris? Use the tool."}])
    r, err = post(t, body)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    m = r.json()["choices"][0]["message"]
    has_reason = bool(m.get("reasoning_content"))
    has_tc = bool(o_msg_tool_uses(m))
    ok = has_tc  # thinking is forced anyway; main check: tool call still emitted
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "reasoning_content present=%s, tool_calls=%s finish=%s" % (
                has_reason, [x["function"]["name"] for x in o_msg_tool_uses(m)],
                r.json()["choices"][0].get("finish_reason"))}


# ============ registry ============
# (id, layer, desc_zh, desc_en, anthropic_fn, openai_fn, needs_prev)
AGENTIC_CASES = [
    ("tools_parallel", "L4", "一次回复中并行调用 >=2 个工具",
     "Two or more tool calls in one assistant turn", a_case_parallel, o_case_parallel, False),
    ("parallel_roundtrip", "L9", "多工具结果一次回传，最终答案使用两个结果",
     "Multiple tool results fed back in one turn; final answer uses both", a_case_roundtrip, o_case_roundtrip, True),
    ("tool_choice_none", "L4", "提供工具但 tool_choice=none，应直接回答",
     "Tools offered but tool_choice=none; direct answer expected", a_case_choice_none, o_case_choice_none, False),
    ("tool_result_is_error", "L4", "is_error 工具结果被优雅处理",
     "is_error tool result handled gracefully", a_case_is_error, o_case_is_error, False),
    ("tool_result_bad_id", "L9", "错配 tool id：400（严格）或 200（宽松，需客户端自检）",
     "Mismatched tool id: 400 (strict) or 200 (lenient; clients must self-check)", a_case_bad_id, o_case_bad_id, False),
    ("tools_large_array", "L4", "16 个工具定义中正确选择",
     "Correct selection among 16 tool definitions", a_case_large_tools, o_case_large_tools, False),
    ("stream_tool_delta", "L2", "流式工具调用参数增量（input_json_delta）",
     "Streamed tool-arg deltas (input_json_delta)", a_case_stream_delta, o_case_stream_delta, False),
    ("cache_hit_verification", "L7", "相同请求二次命中缓存（cache_read > 0）",
     "Second identical request hits cache (cache_read > 0)", a_case_cache, o_case_cache, False),
    ("thinking_with_tools", "L5", "思考块与工具调用共存",
     "Thinking blocks coexist with tool_use", a_case_thinking_tools, o_case_thinking_tools, False),
]


def run_agentic(target, only=None, log=print):
    """Run the agentic suite against one target dict. Returns list of
    {case, layer, status, evidence, records}."""
    style = target["style"]
    results = []
    prev = None
    for cid, layer, _dz, _de, a_fn, o_fn, needs_prev in AGENTIC_CASES:
        if only and cid not in only:
            continue
        fn = a_fn if style == "anthropic" else o_fn
        rec_start()
        try:
            res = fn(target, prev) if needs_prev else fn(target)
        except Exception as e:
            res = {"status": "ERROR", "evidence": repr(e)}
        records = rec_stop()
        if res.get("status") == "PASS":
            prev = res if cid == "tools_parallel" else prev
        rec = {"case": cid, "layer": layer, "status": res["status"],
               "evidence": res.get("evidence", ""), "records": records}
        results.append(rec)
        log("  %-24s %-8s %s" % (cid, res["status"], rec["evidence"][:140]))
    return results
