# -*- coding: utf-8 -*-
"""New cases beyond the Meli suite and the agentic port.

Sources of the item set:
  - BFCL dimensions (M1 research): tool_irrelevance, parallel_multiple,
    tool_missing_param
  - Our own two rounds of vendor testing (R5): silent-defect probes
    (json_schema strictness, unknown-field robustness, stream thinking),
    token-count sanity, long-context recall, forced-tool_choice matrix.
Each registry entry: (id, layer, desc_zh, desc_en, anthropic_fn, openai_fn)
A fn of None means N/A for that style.
"""
import json
import time

from agentic import TOOLS_A, TOOLS_O, a_body, o_body, post, rec_start, rec_stop

MAX_TOK = 1024


# ---------------------------------------------------------------- L4 irrelevance
def a_case_irrelevance(t):
    body = a_body(t, tools=TOOLS_A, tool_choice={"type": "auto"}, max_tokens=MAX_TOK,
                  messages=[{"role": "user", "content":
                             "Who wrote the play Hamlet? Answer directly, no tools needed."}])
    r, err = post(t, body)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    b = r.json()
    tu = [c for c in b.get("content", []) if c.get("type") == "tool_use"]
    text = "".join(c.get("text", "") for c in b.get("content", []) if c.get("type") == "text")
    ok = len(tu) == 0 and "shakespeare" in text.lower()
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "tool_use=%d (expected 0, question irrelevant to tools) text=%r" % (len(tu), text[:200])}


def o_case_irrelevance(t):
    body = o_body(t, tools=TOOLS_O, tool_choice="auto", max_tokens=MAX_TOK,
                  messages=[{"role": "user", "content":
                             "Who wrote the play Hamlet? Answer directly, no tools needed."}])
    r, err = post(t, body)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    b = r.json()
    m = b["choices"][0]["message"]
    tc = m.get("tool_calls") or []
    text = m.get("content") or ""
    ok = len(tc) == 0 and "shakespeare" in text.lower()
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "tool_calls=%d (expected 0) text=%r" % (len(tc), text[:200])}


# ---------------------------------------------------------------- L4 parallel+sequential
def a_case_parallel_multiple(t):
    # step 1: parallel weather+time
    body1 = a_body(t, tools=TOOLS_A, tool_choice={"type": "auto"},
                   messages=[{"role": "user", "content":
                              "What is the current weather and the current local time in Paris? Use the tools for both."}])
    r1, err = post(t, body1)
    if err or r1.status_code != 200:
        return {"status": "FAIL", "evidence": "step1 err=%s http=%s" % (err, getattr(r1, "status_code", None))}
    b1 = r1.json()
    tu = [c for c in b1.get("content", []) if c.get("type") == "tool_use"]
    if len(tu) < 2:
        return {"status": "FAIL", "evidence": "step1 parallel call missing: %d tool_use blocks" % len(tu)}
    # step 2: feed results, then ask for one more (sequential) tool call
    msgs = [{"role": "user", "content":
             "What is the current weather and the current local time in Paris? Use the tools for both."},
            {"role": "assistant", "content": tu},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": tu[0]["id"], "content": "18C, light rain"},
                {"type": "tool_result", "tool_use_id": tu[1]["id"], "content": "14:30 local time"}]},
            {"role": "user", "content": "Thanks. Now also check the weather in Tokyo."}]
    body2 = a_body(t, tools=TOOLS_A, max_tokens=MAX_TOK, messages=msgs)
    r2, err = post(t, body2)
    if err or r2.status_code != 200:
        return {"status": "FAIL", "evidence": "step2 err=%s http=%s" % (err, getattr(r2, "status_code", None))}
    b2 = r2.json()
    tu2 = [c for c in b2.get("content", []) if c.get("type") == "tool_use"]
    ok = len(tu2) >= 1 and tu2[0].get("name") == "get_weather"
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "step1 parallel=%d, step2 sequential call=%s (expected get_weather)" % (
                len(tu), [x.get("name") for x in tu2])}


def o_case_parallel_multiple(t):
    body1 = o_body(t, tools=TOOLS_O, tool_choice="auto", parallel_tool_calls=True,
                   messages=[{"role": "user", "content":
                              "What is the current weather and the current local time in Paris? Use the tools for both."}])
    r1, err = post(t, body1)
    if err or r1.status_code != 200:
        return {"status": "FAIL", "evidence": "step1 err=%s http=%s" % (err, getattr(r1, "status_code", None))}
    tc = r1.json()["choices"][0]["message"].get("tool_calls") or []
    if len(tc) < 2:
        return {"status": "FAIL", "evidence": "step1 parallel call missing: %d tool_calls" % len(tc)}
    msgs = [{"role": "user", "content":
             "What is the current weather and the current local time in Paris? Use the tools for both."},
            {"role": "assistant", "content": None, "tool_calls": tc}]
    for x, res in zip(tc, ["18C, light rain", "14:30 local time"]):
        msgs.append({"role": "tool", "tool_call_id": x["id"], "content": res})
    msgs.append({"role": "user", "content": "Thanks. Now also check the weather in Tokyo."})
    body2 = o_body(t, tools=TOOLS_O, max_tokens=MAX_TOK, messages=msgs)
    r2, err = post(t, body2)
    if err or r2.status_code != 200:
        return {"status": "FAIL", "evidence": "step2 err=%s http=%s" % (err, getattr(r2, "status_code", None))}
    tc2 = r2.json()["choices"][0]["message"].get("tool_calls") or []
    ok = len(tc2) >= 1 and tc2[0]["function"]["name"] == "get_weather"
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "step1 parallel=%d, step2 sequential call=%s" % (
                len(tc), [x["function"]["name"] for x in tc2])}


# ---------------------------------------------------------------- L9 missing param
def a_case_missing_param(t):
    msgs = [{"role": "user", "content": "What is the weather in Paris?"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_01MP", "name": "get_weather",
                 "input": {"city": "Paris"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_01MP",
                 "content": "ERROR: missing required parameter 'city' in backend call. Retry with explicit city."}]}]
    body = a_body(t, tools=TOOLS_A, max_tokens=MAX_TOK, messages=msgs)
    r, err = post(t, body)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    b = r.json()
    tu = [c for c in b.get("content", []) if c.get("type") == "tool_use"]
    text = "".join(c.get("text", "") for c in b.get("content", []) if c.get("type") == "text")
    # graceful = retries the call (with city) OR explains the problem in text
    retried = any(x.get("input", {}).get("city") for x in tu)
    ok = retried or len(text.strip()) > 0
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "missing-param error handled: retried=%s text=%r" % (retried, text[:200])}


def o_case_missing_param(t):
    msgs = [{"role": "user", "content": "What is the weather in Paris?"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_MP1", "type": "function",
                 "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "call_MP1",
             "content": "ERROR: missing required parameter 'city' in backend call. Retry with explicit city."}]
    body = o_body(t, tools=TOOLS_O, max_tokens=MAX_TOK, messages=msgs)
    r, err = post(t, body)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    b = r.json()
    m = b["choices"][0]["message"]
    tc = m.get("tool_calls") or []
    text = m.get("content") or ""
    retried = any("city" in (x["function"].get("arguments") or "") for x in tc)
    ok = retried or len(text.strip()) > 0
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "missing-param error handled: retried=%s text=%r" % (retried, text[:200])}


# ---------------------------------------------------------------- L3 json_mode / schema_violation
def o_case_json_mode(t):
    body = o_body(t, max_tokens=MAX_TOK,
                  response_format={"type": "json_object"},
                  messages=[{"role": "user", "content":
                             "Give me a JSON object with keys 'city' and 'country' describing Paris, France."}])
    r, err = post(t, body)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s %s" % (
            err, getattr(r, "status_code", None), (r.text[:200] if r is not None else ""))}
    text = r.json()["choices"][0]["message"].get("content") or ""
    try:
        obj = json.loads(text)
        ok = isinstance(obj, dict) and "city" in obj
        return {"status": "PASS" if ok else "FAIL",
                "evidence": "json_mode output parses=%s obj=%s" % (ok, str(obj)[:200])}
    except ValueError:
        return {"status": "FAIL", "evidence": "json_mode output not valid JSON: %r" % text[:200]}


def a_case_schema_violation(t):
    bad = {"type": "banana", "properties": {"x": {"type": "string"}}}
    body = a_body(t, max_tokens=256, output_config={"json_schema": {"name": "bad", "schema": bad}},
                  messages=[{"role": "user", "content": "Say hi."}])
    r, err = post(t, body)
    if err:
        return {"status": "FAIL", "evidence": "request error: " + err}
    if 400 <= r.status_code < 500:
        return {"status": "PASS", "evidence": "invalid schema rejected with HTTP %d: %s" % (r.status_code, r.text[:200])}
    if r.status_code == 200:
        return {"status": "LENIENT", "evidence": "invalid schema accepted with 200 (gateway does not validate schema): %s" % r.text[:200]}
    return {"status": "FAIL", "evidence": "HTTP %d: %s" % (r.status_code, r.text[:200])}


def o_case_schema_violation(t):
    bad = {"type": "banana", "properties": {"x": {"type": "string"}}}
    body = o_body(t, max_tokens=256,
                  response_format={"type": "json_schema", "json_schema": {"name": "bad", "schema": bad}},
                  messages=[{"role": "user", "content": "Say hi."}])
    r, err = post(t, body)
    if err:
        return {"status": "FAIL", "evidence": "request error: " + err}
    if 400 <= r.status_code < 500:
        return {"status": "PASS", "evidence": "invalid schema rejected with HTTP %d: %s" % (r.status_code, r.text[:200])}
    if r.status_code == 200:
        return {"status": "LENIENT", "evidence": "invalid schema accepted with 200: %s" % r.text[:200]}
    return {"status": "FAIL", "evidence": "HTTP %d: %s" % (r.status_code, r.text[:200])}


# ---------------------------------------------------------------- L8 unknown field
def a_case_unknown_field(t):
    body = a_body(t, max_tokens=256, messages=[{"role": "user", "content": "Say hi."}])
    body["x_maas_test_unknown_field"] = {"nested": True}
    r, err = post(t, body)
    if err:
        return {"status": "FAIL", "evidence": "request error: " + err}
    if r.status_code == 200:
        return {"status": "PASS", "evidence": "unknown field tolerated (200), no 5xx"}
    if 400 <= r.status_code < 500:
        return {"status": "PASS", "evidence": "unknown field explicitly rejected (HTTP %d) - acceptable" % r.status_code}
    return {"status": "FAIL", "evidence": "unknown field caused HTTP %d (server error): %s" % (r.status_code, r.text[:200])}


def o_case_unknown_field(t):
    body = o_body(t, max_tokens=256, messages=[{"role": "user", "content": "Say hi."}])
    body["x_maas_test_unknown_field"] = {"nested": True}
    r, err = post(t, body)
    if err:
        return {"status": "FAIL", "evidence": "request error: " + err}
    if r.status_code == 200:
        return {"status": "PASS", "evidence": "unknown field tolerated (200), no 5xx"}
    if 400 <= r.status_code < 500:
        return {"status": "PASS", "evidence": "unknown field explicitly rejected (HTTP %d) - acceptable" % r.status_code}
    return {"status": "FAIL", "evidence": "unknown field caused HTTP %d (server error): %s" % (r.status_code, r.text[:200])}


# ---------------------------------------------------------------- L2 stream thinking delta
def a_case_stream_thinking(t):
    body = a_body(t, max_tokens=2048, stream=True,
                  thinking={"type": "enabled", "budget_tokens": 1024},
                  messages=[{"role": "user", "content": "What is 17 * 23? Think briefly."}])
    t0 = time.monotonic()
    r, err = post(t, body, stream=True)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    delta_types = set()
    ttft = None
    for raw in r.iter_lines(decode_unicode=True):
        if not raw or not raw.startswith("data:"):
            continue
        try:
            obj = json.loads(raw[5:].strip())
        except ValueError:
            continue
        et = obj.get("type", "")
        if ttft is None and et and et != "ping":
            ttft = (time.monotonic() - t0) * 1000
        if et == "content_block_delta":
            delta_types.add(obj.get("delta", {}).get("type"))
    ok = "thinking_delta" in delta_types
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "thinking_delta present=%s delta types=%s ttft=%s" % (
                ok, sorted(delta_types), ("%.2fs" % (ttft / 1000)) if ttft else "none")}


def o_case_stream_thinking(t):
    body = o_body(t, max_tokens=2048, stream=True,
                  messages=[{"role": "user", "content": "What is 17 * 23? Think briefly."}])
    t0 = time.monotonic()
    r, err = post(t, body, stream=True)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    saw_reasoning = False
    ttft = None
    for raw in r.iter_lines(decode_unicode=True):
        if not raw or not raw.startswith("data:"):
            continue
        try:
            obj = json.loads(raw[5:].strip())
        except ValueError:
            continue
        if ttft is None and obj.get("choices"):
            ttft = (time.monotonic() - t0) * 1000
        for ch in obj.get("choices", []):
            d = ch.get("delta") or {}
            if d.get("reasoning_content"):
                saw_reasoning = True
    # PASS if reasoning deltas seen; UNSUPPORTED if the model never thinks by default
    if saw_reasoning:
        return {"status": "PASS", "evidence": "reasoning_content deltas seen in stream, ttft=%s" % (
            ("%.2fs" % (ttft / 1000)) if ttft else "none")}
    return {"status": "UNSUPPORTED", "evidence": "no reasoning_content deltas (model may not stream thinking by default)"}


# ---------------------------------------------------------------- L1 long context
_LONG_DOC = ("The Zephyr Logistics Company operates a fleet of 42 electric vans across the city of Novaburg. "
             "Each van carries a color-coded manifest. ") * 60  # ~2.5k tokens


def a_case_long_context(t):
    doc = _LONG_DOC + " IMPORTANT: the manifest color for van number 7 is TEAL. " + _LONG_DOC
    body = a_body(t, max_tokens=256,
                  messages=[{"role": "user", "content":
                             doc + "\n\nQuestion: what is the manifest color for van number 7? One word."}])
    r, err = post(t, body)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    text = "".join(c.get("text", "") for c in r.json().get("content", []) if c.get("type") == "text")
    ok = "teal" in text.lower()
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "fact buried in ~5k-token context recalled=%s answer=%r" % (ok, text[:120])}


def o_case_long_context(t):
    doc = _LONG_DOC + " IMPORTANT: the manifest color for van number 7 is TEAL. " + _LONG_DOC
    body = o_body(t, max_tokens=256,
                  messages=[{"role": "user", "content":
                             doc + "\n\nQuestion: what is the manifest color for van number 7? One word."}])
    r, err = post(t, body)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    text = r.json()["choices"][0]["message"].get("content") or ""
    ok = "teal" in text.lower()
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "fact buried in ~5k-token context recalled=%s answer=%r" % (ok, text[:120])}


# ---------------------------------------------------------------- L7 token count sanity
def a_case_token_count(t):
    prompt = "Explain in one short sentence why the sky is blue."
    body = a_body(t, max_tokens=256, messages=[{"role": "user", "content": prompt}])
    r, err = post(t, body)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    u = r.json().get("usage") or {}
    it = u.get("input_tokens")
    if it is None:
        return {"status": "FAIL", "evidence": "usage.input_tokens missing: %s" % u}
    est = max(1, len(prompt) // 4)
    ratio = it / est
    ok = 0.25 <= ratio <= 6.0
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "input_tokens=%d vs local estimate=%d (ratio %.2f, expected 0.25-6)" % (it, est, ratio)}


def o_case_token_count(t):
    prompt = "Explain in one short sentence why the sky is blue."
    body = o_body(t, max_tokens=256, messages=[{"role": "user", "content": prompt}])
    r, err = post(t, body)
    if err or r.status_code != 200:
        return {"status": "FAIL", "evidence": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    u = r.json().get("usage") or {}
    it = u.get("prompt_tokens")
    if it is None:
        return {"status": "FAIL", "evidence": "usage.prompt_tokens missing: %s" % u}
    est = max(1, len(prompt) // 4)
    ratio = it / est
    ok = 0.25 <= ratio <= 6.0
    return {"status": "PASS" if ok else "FAIL",
            "evidence": "prompt_tokens=%d vs local estimate=%d (ratio %.2f, expected 0.25-6)" % (it, est, ratio)}


# ---------------------------------------------------------------- L1 seed consistency (OpenAI only)
def o_case_seed_consistency(t):
    body = o_body(t, max_tokens=128, temperature=0.7, seed=12345,
                  messages=[{"role": "user", "content": "Name three fruits, comma-separated."}])
    outs = []
    for i in range(2):
        r, err = post(t, body)
        if err or r.status_code != 200:
            return {"status": "FAIL", "evidence": "req %d err=%s http=%s" % (
                i + 1, err, getattr(r, "status_code", None))}
        outs.append(r.json()["choices"][0]["message"].get("content") or "")
    same = outs[0].strip() == outs[1].strip()
    # acceptance is the baseline; exact determinism is a bonus
    if same:
        return {"status": "PASS", "evidence": "seed accepted; two identical outputs (deterministic): %r" % outs[0][:100]}
    return {"status": "FLAKY", "evidence": "seed accepted but outputs differ (seed not honored deterministically): %r vs %r" % (
        outs[0][:80], outs[1][:80])}


# ---------------------------------------------------------------- registry
EXTRA_CASES = [
    ("tool_irrelevance", "L4", "提问与工具无关时不应调用工具（BFCL irrelevance）",
     "Question irrelevant to offered tools -> no tool call (BFCL irrelevance)",
     a_case_irrelevance, o_case_irrelevance),
    ("parallel_multiple", "L4", "并行+串行混合调用（先并行两工具，再串行一工具）",
     "Parallel then sequential tool calls (BFCL parallel_multiple)",
     a_case_parallel_multiple, o_case_parallel_multiple),
    ("tool_missing_param", "L9", "工具结果报缺参错误，模型应容错（重试或解释）",
     "Tool result reports missing param; model retries or explains (BFCL miss_param)",
     a_case_missing_param, o_case_missing_param),
    ("json_mode", "L3", "纯 JSON 输出模式（OpenAI json_object）",
     "Plain JSON output mode (OpenAI json_object)", None, o_case_json_mode),
    ("schema_violation", "L3", "非法 schema 应被 4xx 拒绝（静默接受记 LENIENT）",
     "Invalid schema rejected with 4xx (silent acceptance marked LENIENT)",
     a_case_schema_violation, o_case_schema_violation),
    ("unknown_field", "L8", "未知字段容忍（不 5xx）",
     "Unknown request field tolerated (no 5xx)", a_case_unknown_field, o_case_unknown_field),
    ("stream_thinking_delta", "L2", "思考 token 流式增量（thinking_delta / reasoning_content）",
     "Thinking tokens streamed as deltas (thinking_delta / reasoning_content)",
     a_case_stream_thinking, o_case_stream_thinking),
    ("long_context", "L1", "长上下文中埋藏事实的召回（~5k tok）",
     "Recall of a fact buried in ~5k-token context", a_case_long_context, o_case_long_context),
    ("token_count_sanity", "L7", "usage token 计数与本地估算偏差合理",
     "usage token count within sane range of local estimate",
     a_case_token_count, o_case_token_count),
    ("seed_consistency", "L1", "seed 参数一致性与接受度（OpenAI）",
     "seed parameter acceptance and consistency (OpenAI)", None, o_case_seed_consistency),
]


def run_extra(target, only=None, log=print):
    style = target["style"]
    results = []
    for cid, layer, _dz, _de, a_fn, o_fn in EXTRA_CASES:
        if only and cid not in only:
            continue
        fn = a_fn if style == "anthropic" else o_fn
        if fn is None:
            rec = {"case": cid, "layer": layer, "status": "N/A", "evidence": "not applicable to this API style"}
            results.append(rec)
            log("  %-24s %-8s %s" % (cid, "N/A", rec["evidence"]))
            continue
        rec_start()
        try:
            res = fn(target)
        except Exception as e:
            res = {"status": "ERROR", "evidence": repr(e)}
        records = rec_stop()
        rec = {"case": cid, "layer": layer, "status": res["status"],
               "evidence": res.get("evidence", ""), "records": records}
        results.append(rec)
        log("  %-24s %-8s %s" % (cid, res["status"], rec["evidence"][:140]))
    return results


# ---------------------------------------------------------------- forced tool_choice matrix (ISSUE.md)
def _tc_body(t, style, tool_choice, stream):
    tool = {"name": "get_weather", "description": "Get the current weather for a city.",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}},
                             "required": ["city"]}}
    msgs = [{"role": "user", "content": "Say hi."}]
    if style == "anthropic":
        b = {"model": t["model"], "max_tokens": 300, "tools": [tool],
             "tool_choice": tool_choice, "messages": msgs}
    else:
        tc = tool_choice
        if isinstance(tool_choice, dict):
            tc = {"type": "function", "function": {"name": tool_choice.get("name", "get_weather")}}
        b = {"model": t["model"], "max_tokens": 300,
             "tools": [{"type": "function", "function": {
                 "name": "get_weather", "description": "Get the current weather for a city.",
                 "parameters": tool["input_schema"]}}],
             "tool_choice": tc, "messages": msgs}
    if stream:
        b["stream"] = True
    return b


def _has_tool_use(style, obj):
    if style == "anthropic":
        return any(c.get("type") == "tool_use" for c in (obj.get("content") or []))
    for ch in obj.get("choices", []):
        if (ch.get("message") or {}).get("tool_calls") or (ch.get("delta") or {}).get("tool_calls"):
            return True
    return False


def run_forced_matrix(target, reps=2, log=print):
    """ISSUE.md reproduction: irrelevant question + forced tool_choice.
    The four-way matrix; silent failure (200 without tool_use on forced
    choices) is the highest-risk defect class we have found."""
    style = target["style"]
    if style == "anthropic":
        matrix = [("tool", {"type": "tool", "name": "get_weather"}, True),
                  ("any", {"type": "any"}, True),
                  ("auto", {"type": "auto"}, False),
                  ("none", {"type": "none"}, False)]
    else:
        matrix = [("tool", {"type": "function", "function": {"name": "get_weather"}}, True),
                  ("any", "required", True),
                  ("auto", "auto", False),
                  ("none", "none", False)]
    cells = []
    for tc_name, tc, expect in matrix:
        for stream in (False, True):
            rep_results = []
            for _ in range(reps):
                body = _tc_body(target, style, tc, stream)
                rec_start()
                r, err = post(target, body, stream=stream)
                if err:
                    rep_results.append({"error": err, "has_tool_use": False,
                                        "records": rec_stop()})
                    continue
                if r.status_code != 200:
                    rep_results.append({"http_status": r.status_code, "has_tool_use": False,
                                        "records": rec_stop()})
                    continue
                if stream:
                    obj = _drain_stream(style, r)
                else:
                    try:
                        obj = r.json()
                    except ValueError:
                        obj = {"_raw": r.text[:300]}
                rep_results.append({"http_status": 200, "has_tool_use": _has_tool_use(style, obj),
                                    "stop_reason": obj.get("stop_reason") or obj.get("finish_reason"),
                                    "records": rec_stop()})
            forced = [x for x in rep_results if x.get("http_status") == 200]
            rejected = all(400 <= x.get("http_status", 0) < 500 for x in rep_results if x.get("http_status"))
            if all(x.get("has_tool_use") == expect for x in rep_results):
                verdict = "PASS"
            elif rejected and expect:
                verdict = "UNSUPPORTED"   # explicit 400 - detectable, not silent
            elif all(x.get("http_status") == 200 for x in rep_results) and \
                    all(x.get("has_tool_use") is False for x in rep_results) and expect:
                verdict = "SILENT_FAIL"   # 200 but forced choice ignored - the dangerous class
            else:
                verdict = "FAIL"
            cell = {"tool_choice": tc_name, "stream": stream, "expect_tool_use": expect,
                    "verdict": verdict, "repetitions": rep_results}
            cells.append(cell)
            log("  tool_choice=%-6s stream=%-5s -> %-12s (%s)" % (
                tc_name, stream, verdict,
                [x.get("has_tool_use") for x in rep_results]))
    return {"cells": cells}


def _drain_stream(style, r):
    """Consume an SSE stream and reconstruct a message-like object:
    anthropic -> {content: [...], stop_reason}; openai -> {choices: [...]}."""
    if style == "anthropic":
        obj = {"content": []}
        for raw in r.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data:"):
                continue
            try:
                ev = json.loads(raw[5:].strip())
            except ValueError:
                continue
            et = ev.get("type")
            if et == "content_block_start":
                obj["content"].append(dict(ev.get("content_block") or {}))
            elif et == "content_block_delta":
                d = ev.get("delta") or {}
                if obj["content"]:
                    last = obj["content"][-1]
                    if d.get("type") == "text_delta":
                        last["text"] = last.get("text", "") + d.get("text", "")
                    elif d.get("type") == "input_json_delta":
                        last.setdefault("input_json", "")
                        last["input_json"] += d.get("partial_json", "")
                    elif d.get("type") == "thinking_delta":
                        last["thinking"] = last.get("thinking", "") + d.get("thinking", "")
            elif et == "message_delta":
                obj["stop_reason"] = (ev.get("delta") or {}).get("stop_reason")
        for blk in obj["content"]:
            if blk.get("type") == "tool_use" and "input_json" in blk:
                try:
                    blk["input"] = json.loads(blk.pop("input_json") or "{}")
                except ValueError:
                    blk["input"] = {"_raw": blk.pop("input_json")}
        return obj
    # openai
    msg = {"tool_calls": [], "content": ""}
    obj = {"choices": [{"message": msg}]}
    for raw in r.iter_lines(decode_unicode=True):
        if not raw or not raw.startswith("data:"):
            continue
        payload = raw[5:].strip()
        if payload == "[DONE]":
            break
        try:
            ev = json.loads(payload)
        except ValueError:
            continue
        for ch in ev.get("choices", []):
            d = ch.get("delta") or {}
            if d.get("content"):
                msg["content"] += d.get("content")
            for tcd in d.get("tool_calls") or []:
                idx = tcd.get("index", 0)
                while len(msg["tool_calls"]) <= idx:
                    msg["tool_calls"].append({"id": "", "function": {"name": "", "arguments": ""}})
                slot = msg["tool_calls"][idx]
                if tcd.get("id"):
                    slot["id"] = tcd["id"]
                fn = tcd.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
            if ch.get("finish_reason"):
                obj["finish_reason"] = ch["finish_reason"]
    if not msg["tool_calls"]:
        msg.pop("tool_calls")
    return obj
