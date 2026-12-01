# -*- coding: utf-8 -*-
"""Bilingual (zh/en) HTML report generation.

Language handling: ONE html file carries both languages; every text node is
wrapped as <span class="i18n"><span class="zh">..</span><span class="en">..</span></span>
and a toggle button switches document.documentElement.dataset.lang. The
wizard-selected language is the initial state.
"""
import html
import json
import os


def esc(s):
    return html.escape(str(s if s is not None else ""))


def T(zh, en):
    """Bilingual text node."""
    return ('<span class="i18n"><span class="zh">%s</span>'
            '<span class="en">%s</span></span>' % (esc(zh), esc(en)))


def pill(status):
    colors = {"PASS": "var(--olive)", "FAIL": "var(--rust)", "FLAKY": "var(--clay)",
              "UNSUPPORTED": "var(--gray-2)", "SILENT_FAIL": "var(--rust)",
              "SILENT-FAIL": "var(--rust)", "MIXED": "var(--clay)",
              "LENIENT": "var(--clay)", "N/A": "var(--gray-2)", "SKIP": "var(--gray-2)",
              "ERROR": "var(--rust)"}
    c = colors.get(status, "var(--gray-2)")
    label = {"SILENT_FAIL": "SILENT-FAIL", "N/A": "N/A"}.get(status, status)
    return ('<span class="pill" style="background:%s">%s</span>' % (c, esc(label)))


STYLE = """
:root{--bg:#f6f5f2;--fg:#1a1a18;--rule:#e3e0da;--white:#fff;--gray-1:#5c5a54;
--gray-2:#98948b;--accent:#8a5a2b;--olive:#5c7a3a;--rust:#a8442e;--clay:#b07d2e;
--font-serif:"Songti SC","Noto Serif CJK SC",Georgia,serif;
--font-sans:"PingFang SC","Segoe UI",system-ui,sans-serif;--mono:Consolas,"Courier New",monospace}
html[data-lang="zh"] .en{display:none} html[data-lang="en"] .zh{display:none}
body{margin:0;background:var(--bg);color:var(--fg);font-family:var(--font-sans);font-size:14px;line-height:1.65}
.wrap{max-width:1100px;margin:0 auto;padding:28px 20px 60px}
.hero{border-bottom:3px solid var(--fg);padding:18px 0 14px}
.eyebrow{font-size:11px;letter-spacing:.18em;text-transform:uppercase;color:var(--gray-1);margin:0 0 8px}
h1{font-family:var(--font-serif);font-size:34px;margin:0 0 6px}
.hero-meta{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
.badge{font-size:11px;border:1px solid var(--rule);background:var(--white);border-radius:20px;padding:3px 10px}
.lang-toggle{position:sticky;top:0;float:right;z-index:5;background:var(--white);
border:1px solid var(--rule);border-radius:20px;padding:4px 12px;font-size:12px;cursor:pointer}
.report-section{margin-top:34px}
.section-head{display:flex;align-items:baseline;gap:10px;border-bottom:1px solid var(--rule);padding-bottom:6px}
h2{font-family:var(--font-serif);font-size:21px;margin:0}
.section-desc{color:var(--gray-1);font-size:13px;margin:8px 0}
.verdict-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px;margin-top:14px}
.verdict-card{background:var(--white);border:1px solid var(--rule);border-left:4px solid var(--gray-2);
border-radius:8px;padding:14px 16px}
.vc-name{font-weight:600;font-size:15px}
.vc-sub{color:var(--gray-1);font-size:12px;margin-bottom:8px}
.vc-metrics{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:10px}
.vc-metric-label{font-size:11px;color:var(--gray-2)}
.vc-metric-value{font-size:14px;font-weight:600}
.data-table{border-collapse:collapse;width:100%;background:var(--white);font-size:12.5px}
.data-table th{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--gray-1);
text-align:left;padding:8px 10px;border-bottom:2px solid var(--fg)}
.data-table td{padding:7px 10px;border-bottom:1px solid var(--rule);vertical-align:top}
.data-table td.num{font-family:var(--mono);font-size:12px}
.cat-divider td{background:#efece7;font-weight:600;font-size:11px;letter-spacing:.08em;text-transform:uppercase}
.pill{display:inline-block;font-size:10.5px;font-weight:700;color:#fff;border-radius:10px;padding:2px 9px}
.mono{font-family:var(--mono);font-size:12px}
.finding{border-left:4px solid var(--rule);padding:10px 16px;margin:0 0 12px;background:var(--white);
border-radius:8px;border-top:1px solid var(--rule);border-right:1px solid var(--rule);border-bottom:1px solid var(--rule)}
.finding b{font-family:var(--font-serif)}
.finding.crit{border-left-color:var(--rust)} .finding.ok{border-left-color:var(--olive)}
.finding.warn{border-left-color:var(--clay)}
.failure-item{background:var(--white);border:1px solid var(--rule);border-radius:8px;margin-bottom:10px;padding:12px 16px}
.fh-title{font-weight:600;font-family:var(--mono);font-size:13px}
.fh-sub{color:var(--gray-1);font-size:12px}
.evidence{font-family:var(--mono);font-size:11px;color:var(--gray-1);white-space:pre-wrap;word-break:break-all;
max-height:420px;overflow:auto;background:#faf9f7;border:1px solid var(--rule);border-radius:6px;padding:8px 10px;margin:4px 0}
.silent-flag{color:var(--rust);font-weight:700}
details.case-detail{background:var(--white);border:1px solid var(--rule);border-radius:8px;margin-bottom:8px;padding:8px 14px}
details.case-detail summary{cursor:pointer;font-weight:600;font-size:13px}
details.case-detail.crit{border-left:4px solid var(--rust)}
details.rep{margin:8px 0;border-top:1px dashed var(--rule);padding-top:6px}
details.rep summary{cursor:pointer;font-size:12px;color:var(--gray-1)}
.record{margin:2px 0}
.ev-label{font-size:10.5px;letter-spacing:.06em;text-transform:uppercase;color:var(--gray-2);margin-top:10px}
@media(max-width:600px){.wrap{padding:16px 12px 40px}h1{font-size:26px}.vc-metrics{grid-template-columns:1fr}}
"""


def fmt_s(v):
    return "—" if v is None else "%.2fs" % (v / 1000)


def _jdump(obj):
    try:
        return json.dumps(obj, ensure_ascii=False, indent=1, default=str)
    except Exception:
        return str(obj)


def _render_records(records):
    """Render [{step, request, response}] as collapsible request/response
    blocks. Handles both plain JSON responses and captured SSE streams."""
    if not records:
        return "<div class='evidence'>%s</div>" % T(
            "（该用例无请求/响应记录：旧版数据或请求未发出）",
            "(no request/response records for this case: legacy data or request never sent)")
    parts = []
    for rec in records:
        resp = rec.get("response") or {}
        req_html = "<div class='ev-label'>%s · %s</div><pre class='evidence'>%s</pre>" % (
            T("请求", "Request"), esc(rec.get("step", "")), esc(_jdump(rec.get("request"))))
        if resp.get("stream"):
            shown = "\n".join(resp.get("stream_events") or [])
            resp_html = ("<div class='ev-label'>%s · HTTP %s</div>"
                         "<pre class='evidence'>%s</pre>" % (
                             T("响应（SSE 事件流）", "Response (SSE events)"),
                             esc(resp.get("http_status", "")), esc(shown)))
        else:
            resp_html = "<div class='ev-label'>%s</div><pre class='evidence'>%s</pre>" % (
                T("响应", "Response"), esc(_jdump(resp)))
        parts.append("<div class='record'>%s%s</div>" % (req_html, resp_html))
    return "".join(parts)


def _count_statuses(cases):
    c = {"PASS": 0, "FLAKY": 0, "FAIL": 0, "UNSUPPORTED": 0, "N/A": 0, "SKIP": 0, "ERROR": 0}
    for case in cases:
        st = case.get("status")
        if st in c:
            c[st] += 1
    return c


def _silent_count(results):
    """Count silent defects: SILENT_FAIL matrix cells + LENIENT schema cases."""
    n = 0
    for cell in results.get("forced_matrix", {}).get("cells", []):
        if cell.get("verdict") == "SILENT_FAIL":
            n += 1
    for case in results.get("extra", []):
        if case.get("case") == "schema_violation" and case.get("status") == "LENIENT":
            n += 1
    return n


def generate_report(run, out_path):
    """run: the full run dict (meta, targets: {tid: results}, perf, datasets).
    Writes a single bilingual HTML file. Returns out_path."""
    lang = run.get("meta", {}).get("language", "zh")
    targets = run["targets"]
    tids = list(targets.keys())

    # ---- verdict cards ----
    cards = []
    for tid in tids:
        tr = targets[tid]
        all_cases = tr.get("functional", []) + tr.get("agentic", []) + tr.get("extra", [])
        c = _count_statuses(all_cases)
        n_scored = c["PASS"] + c["FLAKY"] + c["FAIL"]
        rate = ("%.0f%%" % (100.0 * c["PASS"] / n_scored)) if n_scored else "—"
        silent = _silent_count(tr)
        fm = tr.get("forced_matrix", {}).get("cells", [])
        forced = [x for x in fm if x.get("expect_tool_use")]
        if not forced:
            fm_verdict, fm_color = "—", "var(--gray-2)"
        elif all(x.get("verdict") == "PASS" for x in forced):
            fm_verdict, fm_color = "PASS", "var(--olive)"
        elif all(x.get("verdict") == "SILENT_FAIL" for x in forced):
            fm_verdict, fm_color = "SILENT-FAIL", "var(--rust)"
        elif all(x.get("verdict") in ("UNSUPPORTED",) for x in forced):
            fm_verdict, fm_color = "UNSUPPORTED", "var(--clay)"
        else:
            fm_verdict, fm_color = "MIXED", "var(--clay)"
        perf = (run.get("perf", {}) or {}).get(tid, {}).get("summary")
        perf_html = "—"
        if perf:
            perf_html = "%.0f tok/s / %s" % (perf.get("tps_mean", 0), fmt_s(perf.get("ttfb_event_ms", {}).get("mean")))
        cards.append(f"""
<div class="verdict-card" style="border-left-color:{fm_color}">
  <div style="display:flex;justify-content:space-between;gap:10px;align-items:flex-start">
    <div><div class="vc-name">{esc(tr.get('label', tid))}</div>
    <div class="vc-sub mono">{esc(tr.get('model', ''))} · {esc(tr.get('style', ''))} · {esc(tr.get('key_masked', ''))}</div></div>
    {pill(fm_verdict)}
  </div>
  <div class="vc-metrics">
    <div><div class="vc-metric-label">{T('场景通过率', 'Scenario pass rate')}</div><div class="vc-metric-value">{rate} <span style="font-weight:400;font-size:11px;color:var(--gray-2)">({c['PASS']}/{n_scored})</span></div></div>
    <div><div class="vc-metric-label">{T('静默缺陷', 'Silent defects')}</div><div class="vc-metric-value">{'<span class=silent-flag>' + str(silent) + '</span>' if silent else '0'}</div></div>
    <div><div class="vc-metric-label">{T('强制 tool_choice', 'Forced tool_choice')}</div><div class="vc-metric-value">{esc(fm_verdict)}</div></div>
    <div><div class="vc-metric-label">{T('TPS / TTFT', 'TPS / TTFT')}</div><div class="vc-metric-value">{perf_html}</div></div>
  </div>
</div>""")

    # ---- functional matrix ----
    all_case_ids = []
    case_meta = {}
    for tid in tids:
        for group, cases in (("functional", targets[tid].get("functional", [])),
                             ("agentic", targets[tid].get("agentic", [])),
                             ("extra", targets[tid].get("extra", []))):
            for case in cases:
                cid = case["case"]
                if cid not in case_meta:
                    all_case_ids.append(cid)
                    case_meta[cid] = {"layer": case.get("layer", ""), "group": group,
                                      "desc": case.get("description", case.get("evidence", "")[:80])}
    rows = []
    cur_group = None
    # Neutral group labels (no benchmark branding in client-facing reports)
    group_names = {"functional": ("功能用例", "Functional cases"),
                   "agentic": ("工具调用专项", "Tool-call probes"),
                   "extra": ("扩展检测项", "Extended probes")}
    for cid in all_case_ids:
        meta = case_meta[cid]
        if meta["group"] != cur_group:
            cur_group = meta["group"]
            gn = group_names[cur_group]
            rows.append('<tr class="cat-divider"><td colspan="%d">%s</td></tr>'
                        % (len(tids) + 2, T(gn[0], gn[1])))
        cells = ""
        for tid in tids:
            st = None
            for group in ("functional", "agentic", "extra"):
                for case in targets[tid].get(group, []):
                    if case["case"] == cid:
                        st = case.get("status")
                        break
                if st:
                    break
            cells += "<td>%s</td>" % pill(st) if st else "<td>—</td>"
        rows.append("<tr><td class='mono'>%s</td><td>%s</td>%s</tr>"
                    % (esc(cid), T(meta["desc"][:60], meta["desc"][:60]), cells))
    func_matrix = ("<table class='data-table'><thead><tr><th>Case</th><th>%s</th>" % T("说明", "Description")
                   + "".join("<th>%s</th>" % esc(targets[t].get("label", t)) for t in tids)
                   + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>")

    # ---- forced matrix ----
    fm_html = ""
    if any(targets[tid].get("forced_matrix") for tid in tids):
        irows = []
        mrecs = []
        for tid in tids:
            for cell in targets[tid].get("forced_matrix", {}).get("cells", []):
                tus = [r.get("has_tool_use") for r in cell.get("repetitions", [])]
                irows.append("<tr><td>%s</td><td class='mono'>%s</td><td>%s</td><td>%s</td><td>%s</td><td class='num'>%s</td></tr>" % (
                    esc(targets[tid].get("label", tid)), esc(cell["tool_choice"]),
                    T("流式" if cell["stream"] else "非流式", "stream" if cell["stream"] else "non-stream"),
                    T("必须出现" if cell["expect_tool_use"] else "不应出现",
                      "required" if cell["expect_tool_use"] else "must not appear"),
                    pill(cell["verdict"]), esc(str(tus))))
                reps_rec = "".join(
                    "<details class='rep'><summary>%s %s</summary>%s</details>" % (
                        T("重复", "Rep"), esc(i + 1), _render_records(r.get("records") or []))
                    for i, r in enumerate(cell.get("repetitions", [])))
                mrecs.append(f"""
<details class="case-detail{' crit' if cell.get('verdict') not in ('PASS', 'UNSUPPORTED') else ''}">
<summary><span class="mono">tool_choice={esc(cell['tool_choice'])} · {esc(targets[tid].get('label', tid))} · {T('流式', 'stream') if cell['stream'] else T('非流式', 'non-stream')}</span> {pill(cell['verdict'])}</summary>
{reps_rec}
</details>""")
        fm_html = f"""
<section class="report-section"><div class="section-head"><h2>{T('强制 tool_choice 矩阵', 'Forced tool_choice matrix')}</h2></div>
<p class="section-desc">{T('提问 "Say hi." 与工具无关，只有强制真正生效才会出现 tool_use。SILENT-FAIL = 返回 200 但不生效（最高危：客户端无法感知）；UNSUPPORTED = 显式 400（可感知可降级）。每格可展开完整请求/响应。',
    'The question "Say hi." is unrelated to the tool; tool_use appears only if forcing actually works. SILENT-FAIL = HTTP 200 but not honored (highest risk: undetectable by clients); UNSUPPORTED = explicit 400 (detectable, degradable). Each cell expands to its full request/response.')}</p>
<div style="overflow-x:auto"><table class="data-table"><thead><tr><th>{T('目标', 'Target')}</th><th>tool_choice</th><th>{T('模式', 'Mode')}</th><th>{T('期望', 'Expected')}</th><th>{T('结果', 'Verdict')}</th><th>has_tool_use</th></tr></thead><tbody>{''.join(irows)}</tbody></table></div>
<div style="margin-top:10px">{''.join(mrecs)}</div></section>"""

    # ---- perf ----
    perf_html = ""
    perf = run.get("perf") or {}
    if perf:
        prows = ""
        for tid in tids:
            s = (perf.get(tid) or {}).get("summary")
            if not s:
                continue
            prows += ("<tr><td>%s</td><td class='num'>%s/%s</td><td class='num'>%.1f</td>"
                      "<td class='num'>%s</td><td class='num'>%s</td><td class='num'>%s</td><td class='num'>%.0f</td></tr>" % (
                          esc(targets[tid].get("label", tid)), s.get("n_ok", "?"), s.get("n_total", "?"),
                          s.get("tps_mean", 0), fmt_s(s.get("ttfb_event_ms", {}).get("mean")),
                          fmt_s(s.get("ttfb_content_ms", {}).get("mean")),
                          fmt_s(s.get("total_ms", {}).get("mean")), s.get("tokens_mean", 0)))
        perf_html = f"""
<section class="report-section"><div class="section-head"><h2>{T('性能：TTFT / TPS', 'Performance: TTFT / TPS')}</h2></div>
<p class="section-desc">{T('串行流式请求均值（非压测）。TTFT = 首个 SSE 事件；TPS = 输出 token / 解码窗口（含思考 token）。',
    'Mean over serial streaming runs (not a stress test). TTFT = first SSE event; TPS = output tokens / decode window (incl. thinking tokens).')}</p>
<div style="overflow-x:auto"><table class="data-table"><thead><tr><th>{T('目标', 'Target')}</th><th>OK/N</th><th>{T('TPS 均值', 'TPS mean (tok/s)')}</th><th>{T('TTFT 均值', 'TTFT mean')}</th><th>{T('首正文 token', 'First content token')}</th><th>{T('总时延', 'Total latency')}</th><th>{T('输出 token', 'Output tokens')}</th></tr></thead><tbody>{prows}</tbody></table></div></section>"""

    # ---- full case explorer: EVERY case with complete request/response ----
    details = []
    for tid in tids:
        for group in ("functional", "agentic", "extra"):
            for case in targets[tid].get(group, []):
                st = case.get("status")
                crit = st not in ("PASS", "N/A", None)
                execs = case.get("executions")
                if execs:
                    reps_html = "".join(
                        "<details class='rep'%s><summary>rep %s %s · %s</summary>%s</details>" % (
                            " open" if e.get("status") not in ("PASS", "N/A", None) else "",
                            esc(e.get("repetition", i + 1)), pill(e.get("status", "?")),
                            esc((e.get("evidence") or "")[:120]),
                            _render_records(e.get("records") or []))
                        for i, e in enumerate(execs))
                else:
                    reps_html = _render_records(case.get("records") or [])
                desc = case.get("description") or case.get("evidence") or ""
                details.append(f"""
<details class="case-detail{' crit' if crit else ''}"{' open' if crit else ''}>
<summary><span class="mono">{esc(case['case'])}</span> {pill(st)} <span class="fh-sub">{esc(str(desc)[:110])}</span></summary>
<div class="fh-sub">{esc(str(case.get('evidence', ''))[:400])}</div>
{reps_html}
</details>""")
    details_html = ("" if not details else
                    f"""<section class="report-section"><div class="section-head"><h2>{T('用例详情（完整请求/响应）', 'Case details (full request/response)')}</h2></div>
<p class="section-desc">{T('全部用例（含 PASS）的完整 HTTP 请求与响应。非 PASS 用例默认展开；流式用例记录 SSE 事件流。旧版数据中的工具调用/扩展用例可能只有 evidence 摘要。',
    'Complete HTTP request/response for every case, PASS included. Non-PASS cases are expanded by default; streamed cases record the SSE event stream. Tool-call/extended cases from legacy runs may only have an evidence summary.')}</p>{''.join(details)}</section>""")

    # ---- dataset / meta table ----
    ds_rows = ""
    for name, info in (run.get("meta", {}).get("datasets") or {}).items():
        ds_rows += "<tr><td>%s</td><td class='mono'>%s</td><td class='num'>%s</td></tr>" % (
            esc(name), esc(info.get("dataset", "")), esc(info.get("rows", "")))
    meta = run.get("meta", {})
    scenarios_txt = ", ".join(meta.get("scenarios", []))

    doc = f"""<!doctype html>
<html lang="zh-CN" data-lang="{esc(lang)}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MaaS API {T('对比测试报告', 'Comparison Report')}</title>
<style>{STYLE}</style></head><body>
<div class="wrap">
<button class="lang-toggle" onclick="var d=document.documentElement;
var nl=d.dataset.lang==='zh'?'en':'zh';d.dataset.lang=nl;this.textContent=nl==='zh'?'切换 EN':'Switch 中文'">
{('切换 EN' if lang == 'zh' else 'Switch 中文')}</button>
<div class="hero">
<p class="eyebrow">MaaS Tokens {T('测试工具', 'Testing Tool')} · {esc(meta.get('run_id', ''))}</p>
<h1>{T('API 兼容性与性能测试报告', 'API Compatibility & Performance Report')}</h1>
<div class="hero-meta">
<span class="badge">{T('场景', 'Scenarios')}: {esc(scenarios_txt)}</span>
<span class="badge">{T('目标数', 'Targets')}: {len(tids)}</span>
<span class="badge">{T('重复', 'Reps')}: {esc(meta.get('reps', ''))} · {T('性能', 'Perf')}: {esc(meta.get('perf_runs', ''))}</span>
<span class="badge">{esc(meta.get('date', ''))}</span>
</div>
</div>

<section class="report-section"><div class="section-head"><h2>{T('结论一览', 'Verdicts')}</h2></div>
<div class="verdict-cards">{''.join(cards)}</div></section>

<section class="report-section"><div class="section-head"><h2>{T('测试范围', 'Scope & method')}</h2></div>
<table class="data-table"><tbody>
<tr><td>{T('目标', 'Targets')}</td><td class="mono">{esc('; '.join('%s (%s, %s)' % (targets[t].get('label', t), targets[t].get('model', ''), targets[t].get('style', '')) for t in tids))}</td></tr>
<tr><td>{T('API Key', 'API Key')}</td><td class="mono">{T('不保存，报告脱敏。', 'Never stored; masked in reports.')}</td></tr>
<tr><td>{T('数据集', 'Datasets')}</td><td class="mono">{ds_rows or T('未使用（内置 prompt）', 'none (built-in prompts)')}</td></tr>
</tbody></table></section>

<section class="report-section"><div class="section-head"><h2>{T('功能用例矩阵', 'Functional matrix')}</h2></div>
<div style="overflow-x:auto">{func_matrix}</div></section>

{fm_html}
{perf_html}
{details_html}

<section class="report-section"><div class="section-head"><h2>{T('客户端建议', 'Client guidance')}</h2></div>
<div class="finding"><b>{T('预算预留', 'Budget headroom')}:</b> {T('思考 token 计入 max_tokens（三家实测一致），小预算会被思考耗尽（stop_reason=max_tokens、正文为空）。为思考型输出预留足够预算。',
    'Thinking tokens count against max_tokens (consistent across all three measured vendors); a small budget gets consumed by thinking (stop_reason=max_tokens, empty text). Reserve enough budget for thinking models.')}</div>
<div class="finding"><b>{T('静默缺陷自检', 'Silent-defect self-checks')}:</b> {T('强制 tool_choice 与 json_schema 可能被接入层静默丢弃（200 但不生效）。依赖这两项的客户端必须自行校验响应（tool_use 是否出现 / JSON 是否符合 schema），不能信任 HTTP 状态码。',
    'Forced tool_choice and json_schema may be silently dropped by gateways (200 but not honored). Clients relying on either must validate the response themselves (tool_use present / JSON matches schema) and never trust the HTTP status code alone.')}</div>
<div class="finding"><b>{T('限流与重试', 'Rate limits & retries')}:</b> {T('429 可能携带 Retry-After（华为 ModelArts.81101 实测 4 req/s）。客户端应实现指数退避并尊重 Retry-After。',
    '429 may carry Retry-After (Huawei ModelArts measured 4 req/s). Implement exponential backoff and honor Retry-After.')}</div>
</section>
</div></body></html>"""

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc)
    return out_path
