# -*- coding: utf-8 -*-
"""MaaS-test skill engine entry. Non-interactive: the agent gathers
requirements in conversation, writes a config JSON, and drives this script.

Commands:
  python run.py install                     install/refresh built-in datasets
  python run.py check                       dataset status (JSON)
  python run.py scenarios                   scenario -> case mapping (JSON)
  python run.py analyze <path>              custom-dataset structure analysis (JSON)
  python run.py convert <path> --name X     convert a copy of a custom dataset
  python run.py run --config <cfg.json>     execute a test run

Config JSON schema (see SKILL.md):
  targets: [{id, vendor?, style?, base, key|key_env, model, label}]
  scenarios: [chatbot|agent|rag|extraction|code|multimodal|selection]
  scenario_tiers: {<scenario>: {input: [short|medium|long|ultra|mixed],
                                output: [short|medium|long|mixed]}}   # optional, per-scenario
  reps, matrix_reps, include_matrix, perf_on, perf_runs,
  concurrency (null|{n,c}), language (zh|en), frugal, datasets
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agentic
import datasets as ds
import extra_cases
import report as rep
import scenarios as scen
import vendors
from suite_bridge import ts

RESULTS_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def _resolve_keys(cfg):
    """Support "key_env": targets may reference an environment variable
    instead of embedding the key in the config file."""
    for t in cfg.get("targets", []):
        env_name = t.pop("key_env", None)
        if env_name:
            t["key"] = os.environ.get(env_name, "")
            if not t["key"]:
                raise SystemExit("error: environment variable %s is empty (target %s)" % (env_name, t.get("id")))
        t.setdefault("style", vendors.guess_style(t.get("base", "")))
    return cfg


def _finalize_cfg(cfg):
    cfg = _resolve_keys(cfg)
    scen_ids = cfg.get("scenarios", ["selection"])
    cfg["case_ids"] = scen.resolve_cases(scen_ids)
    cfg.setdefault("include_matrix",
                    any(scen.SCENARIOS[s]["forced_matrix"] for s in scen_ids if s in scen.SCENARIOS))
    cfg.setdefault("reps", 2)
    cfg.setdefault("matrix_reps", 2)
    cfg.setdefault("perf_on", False)
    cfg.setdefault("perf_runs", 10)
    cfg.setdefault("concurrency", None)
    cfg.setdefault("language", "zh")
    cfg.setdefault("frugal", False)
    cfg.setdefault("datasets", {})
    # per-scenario input/output length tiers; fill defaults for unselected ones
    st = dict(cfg.get("scenario_tiers") or {})
    for sid in scen_ids:
        if sid not in st:
            din, dout = TIER_DEFAULTS.get(sid, (["mixed"], ["mixed"]))
            st[sid] = {"input": list(din), "output": list(dout)}
        else:
            st[sid]["input"] = st[sid].get("input") or list(TIER_DEFAULTS.get(sid, (["mixed"],))[0])
            st[sid]["output"] = st[sid].get("output") or list(TIER_DEFAULTS.get(sid, (None, ["medium"]))[1])
    cfg["scenario_tiers"] = st
    # effective perf tiers: union across scenarios (legacy flat "tiers_out" overrides)
    if cfg.get("tiers_out"):
        cfg["perf_input_tiers"] = cfg["tiers_out"]
        cfg["perf_output_tiers"] = ["medium"]
    else:
        ins, outs = [], []
        for sid in scen_ids:
            for x in (st.get(sid) or {}).get("input", []):
                if x not in ins:
                    ins.append(x)
            for x in (st.get(sid) or {}).get("output", []):
                if x not in outs:
                    outs.append(x)
        cfg["perf_input_tiers"] = ins or ["mixed"]
        cfg["perf_output_tiers"] = outs or ["medium"]
    return cfg


def _run_target(tid, target, case_ids, cfg, log):
    results = {"label": target["label"], "model": target["model"], "style": target["style"],
               "key_masked": vendors.mask_key(target["key"]), "endpoint": target["base"]}
    meli_ids = [c for c in case_ids if scen.which_registry(c) == "meli"]
    if meli_ids:
        ts.TARGETS[tid] = dict(target)
        ts.FRUGAL = bool(cfg.get("frugal"))
        fr = ts.run_functional(tid, reps=cfg.get("reps", 2), only=set(meli_ids))
        results["functional"] = fr["cases"]
        results["http_stats"] = fr.get("http_stats")
    ag_ids = [c for c in case_ids if scen.which_registry(c) == "agentic"]
    if ag_ids:
        results["agentic"] = agentic.run_agentic(target, only=set(ag_ids), log=log)
    ex_ids = [c for c in case_ids if scen.which_registry(c) == "extra"]
    if ex_ids:
        results["extra"] = extra_cases.run_extra(target, only=set(ex_ids), log=log)
    if cfg.get("include_matrix"):
        log("  forced tool_choice matrix (%s)..." % target["label"])
        results["forced_matrix"] = extra_cases.run_forced_matrix(
            target, reps=cfg.get("matrix_reps", 2), log=log)
    if cfg.get("perf_on"):
        results["perf"] = run_perf(target, cfg.get("perf_runs", 10),
                                   cfg.get("perf_input_tiers", ["mixed"]),
                                   cfg.get("perf_output_tiers", ["medium"]),
                                   cfg.get("perf_ds_items", []), log=log)
    if cfg.get("concurrency"):
        cc = cfg["concurrency"]
        results["concurrency_probe"] = run_concurrency_probe(
            target, n=cc.get("n", 10), concurrency=cc.get("c", 5), log=log)
    return results


# ---- perf + concurrency (same as validated in maas_tool) ----
BUILTIN_PERF_PROMPTS = {
    "short": "Explain in one short sentence why the sky is blue.",
    "medium": "Write a paragraph of about 200 words about the history of coffee.",
    "long": ("Here is a long document about logistics:\n" + agentic.LONG_SYSTEM +
             "\n\nNow write a 300-word summary of the document above."),
    "ultra": ("Document part 1:\n" + agentic.LONG_SYSTEM + "\nDocument part 2:\n" +
              agentic.LONG_SYSTEM + "\n\nWrite a 300-word analysis comparing the two documents above."),
}
OUT_MAX_TOKENS = {"short": 256, "medium": 512, "long": 1536, "ultra": 2048}
TIER_ORDER = ["short", "medium", "long", "ultra"]

# Per-scenario default (input_tiers, output_tiers), based on common usage:
# chatbot prompts are short-ish; agent tool calls are short; RAG docs are long;
# extraction feeds documents and expects compact JSON; code needs medium context.
TIER_DEFAULTS = {
    "chatbot": (["short", "medium"], ["short"]),
    "agent": (["short"], ["short"]),
    "rag": (["long", "ultra"], ["medium"]),
    "extraction": (["medium", "long"], ["short"]),
    "code": (["medium"], ["medium"]),
    "multimodal": (["short"], ["short"]),
    "selection": (["mixed"], ["mixed"]),
}


def _perf_one(target, prompt, max_tokens):
    if target["style"] == "anthropic":
        body = {"model": target["model"], "max_tokens": max_tokens, "stream": True,
                "messages": [{"role": "user", "content": prompt}]}
    else:
        body = {"model": target["model"], "max_tokens": max_tokens, "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": prompt}]}
    t0 = time.monotonic()
    r, err = agentic.post(target, body, stream=True)
    if err or r.status_code != 200:
        return {"ok": False, "error": "err=%s http=%s" % (err, getattr(r, "status_code", None))}
    ttfb_event = ttfb_content = None
    usage = {}
    for raw in r.iter_lines(decode_unicode=True):
        if not raw or not raw.startswith("data:"):
            continue
        now = (time.monotonic() - t0) * 1000
        payload = raw[5:].strip()
        if payload == "[DONE]":
            break
        try:
            ev = json.loads(payload)
        except ValueError:
            continue
        if ttfb_event is None:
            ttfb_event = now
        if target["style"] == "anthropic":
            if ev.get("type") == "content_block_delta" and \
                    (ev.get("delta") or {}).get("type") == "text_delta" and ttfb_content is None:
                ttfb_content = now
            if ev.get("type") == "message_delta":
                usage = (ev.get("usage") or {}) or usage
            if ev.get("type") == "error":
                return {"ok": False, "error": "stream error event: %s" % payload[:200]}
        else:
            for ch in ev.get("choices", []):
                d = ch.get("delta") or {}
                if d.get("content") and ttfb_content is None:
                    ttfb_content = now
            if ev.get("usage"):
                usage = ev["usage"]
    total = (time.monotonic() - t0) * 1000
    out_tok = usage.get("output_tokens") or usage.get("completion_tokens") or 0
    return {"ok": True, "ttfb_event_ms": ttfb_event, "ttfb_content_ms": ttfb_content,
            "total_ms": total, "output_tokens": out_tok,
            "tps": (out_tok / ((total - (ttfb_event or 0)) / 1000)) if out_tok and total > (ttfb_event or 0) else 0}


def _stats(values):
    import statistics
    vs = [v for v in values if v is not None]
    if not vs:
        return {"mean": None, "min": None, "max": None, "p50": None}
    return {"mean": statistics.fmean(vs), "min": min(vs), "max": max(vs),
            "p50": statistics.median(vs)}


def run_perf(target, runs, in_tiers, out_tiers, ds_items, log=print):
    in_tiers = TIER_ORDER if not in_tiers or "mixed" in in_tiers else \
        [t for t in in_tiers if t in TIER_ORDER] or TIER_ORDER
    out_tiers = [t for t in (out_tiers or ["medium"]) if t in OUT_MAX_TOKENS] or ["medium"]
    prompts = []
    for tier in in_tiers:
        got = [x for x in ds_items if x.get("tier") == tier and x.get("prompt")]
        prompts.append((tier, str(got[0]["prompt"])[:12000] if got else BUILTIN_PERF_PROMPTS[tier]))
    results = []
    for i in range(runs):
        tier, prompt = prompts[i % len(prompts)]
        out_tier = out_tiers[i % len(out_tiers)]
        res = _perf_one(target, prompt, OUT_MAX_TOKENS[out_tier])
        res.update({"run": i + 1, "tier": tier, "out_tier": out_tier})
        results.append(res)
        if res["ok"]:
            log("  perf run %d/%d [in:%s out:%s]: ttft=%.2fs total=%.2fs tps=%.0f" % (
                i + 1, runs, tier, out_tier,
                res["ttfb_event_ms"] / 1000, res["total_ms"] / 1000, res["tps"]))
        else:
            log("  perf run %d/%d [in:%s out:%s]: FAILED %s" % (
                i + 1, runs, tier, out_tier, res.get("error", "")[:120]))
    import statistics
    ok = [r for r in results if r["ok"]]
    return {"runs": results, "summary": {
        "n_ok": len(ok), "n_total": len(results),
        "tps_mean": statistics.fmean([r["tps"] for r in ok]) if ok else 0,
        "tps_min": min((r["tps"] for r in ok), default=0),
        "tps_max": max((r["tps"] for r in ok), default=0),
        "ttfb_event_ms": _stats([r["ttfb_event_ms"] for r in ok]),
        "ttfb_content_ms": _stats([r["ttfb_content_ms"] for r in ok]),
        "total_ms": _stats([r["total_ms"] for r in ok]),
        "tokens_mean": statistics.fmean([r["output_tokens"] for r in ok]) if ok else 0}}


def run_concurrency_probe(target, n=10, concurrency=5, log=print):
    from concurrent.futures import ThreadPoolExecutor

    def one(_):
        t0 = time.monotonic()
        try:
            body = {"model": target["model"], "max_tokens": 64,
                    "messages": [{"role": "user", "content": "Say hi."}]}
            r, err = agentic.post(target, body)
            lat = (time.monotonic() - t0) * 1000
            if err:
                return {"status": "error", "error": err, "latency_ms": lat}
            return {"status": r.status_code, "latency_ms": lat,
                    "retry_after": r.headers.get("Retry-After") if r.status_code == 429 else None}
        except Exception as e:
            return {"status": "exception", "error": repr(e), "latency_ms": (time.monotonic() - t0) * 1000}

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        results = list(ex.map(one, range(n)))
    codes = {}
    for r in results:
        codes[r["status"]] = codes.get(r["status"], 0) + 1
    rec = {"n": n, "concurrency": concurrency, "status_codes": codes,
           "n_429": codes.get(429, 0),
           "n_5xx": sum(v for k, v in codes.items() if isinstance(k, int) and k >= 500),
           "latency": _stats([r["latency_ms"] for r in results])}
    log("  concurrency probe %d@%d: codes=%s p50=%.2fs" % (
        n, concurrency, codes, (rec["latency"]["p50"] or 0) / 1000))
    return rec


def cmd_run(cfg_path, run_id=None):
    with open(cfg_path, encoding="utf-8-sig") as f:  # utf-8-sig: tolerate Windows BOM
        cfg = _finalize_cfg(json.load(f))
    run_id = run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    outdir = os.path.abspath(os.path.join(RESULTS_ROOT, run_id))
    os.makedirs(outdir, exist_ok=True)

    perf_ds_items = []
    in_tiers = set(cfg.get("perf_input_tiers") or ["mixed"])
    for key in (cfg.get("datasets") or {}):
        if key.startswith("custom:"):
            items = ds.load_custom(key.split(":", 1)[1])
        elif key in ds.MANIFEST:
            items = ds.load_dataset(key)
        else:
            continue
        if "mixed" not in in_tiers:  # filter dataset rows to selected input tiers
            items = [x for x in items if x.get("tier") in in_tiers]
        perf_ds_items.extend(items)
    cfg["perf_ds_items"] = perf_ds_items

    all_results = {}
    for target in cfg["targets"]:
        print("=" * 64)
        print("target:", target["label"])
        print("=" * 64)
        res = _run_target(target["id"], target, cfg["case_ids"], cfg, log=print)
        all_results[target["id"]] = res
        with open(os.path.join(outdir, target["id"] + ".json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)

    perf_summary = {tid: res.get("perf") for tid, res in all_results.items() if res.get("perf")}
    run = {"meta": {"run_id": run_id, "date": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
                    "scenarios": cfg.get("scenarios", []), "reps": cfg.get("reps"),
                    "scenario_tiers": cfg.get("scenario_tiers", {}),
                    "perf_runs": cfg.get("perf_runs", 0), "language": cfg.get("language", "zh"),
                    "datasets": cfg.get("datasets", {})},
           "targets": all_results, "perf": perf_summary}
    with open(os.path.join(outdir, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, ensure_ascii=False, indent=1, default=str)
    rep_path = os.path.join(outdir, "report.html")
    rep.generate_report(run, rep_path)

    # ---- machine-readable summary for the agent ----
    summary = {"run_id": run_id, "report": rep_path, "raw": outdir, "targets": {}}
    for tid, res in all_results.items():
        cases = res.get("functional", []) + res.get("agentic", []) + res.get("extra", [])
        counts = {}
        for c in cases:
            counts[c.get("status")] = counts.get(c.get("status"), 0) + 1
        silent = sum(1 for c in res.get("forced_matrix", {}).get("cells", [])
                     if c.get("verdict") == "SILENT_FAIL")
        silent += sum(1 for c in res.get("extra", [])
                      if c.get("case") == "schema_violation" and c.get("status") == "LENIENT")
        summary["targets"][tid] = {"label": res.get("label"), "counts": counts,
                                   "silent_defects": silent,
                                   "perf": (res.get("perf") or {}).get("summary")}
    print("\n===SUMMARY_JSON===")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser(description="MaaS-test skill engine")
    ap.add_argument("command", choices=["install", "check", "scenarios", "analyze", "convert", "run"])
    ap.add_argument("path", nargs="?", help="dataset path (analyze/convert)")
    ap.add_argument("--config", help="config JSON (run)")
    ap.add_argument("--name", default="mydata", help="custom dataset name (convert)")
    args = ap.parse_args()

    if args.command == "install":
        installed, failed = ds.install_all()
        print(json.dumps({"installed": {k: {"dataset": v["dataset"], "rows": v["rows"]}
                                       for k, v in installed.items()},
                          "failed": failed}, ensure_ascii=False, indent=1))
    elif args.command == "check":
        print(json.dumps(ds.check_installed(), ensure_ascii=False, indent=1))
    elif args.command == "scenarios":
        out = {sid: {"name_zh": scen.SCENARIOS[sid]["name_zh"],
                     "name_en": scen.SCENARIOS[sid]["name_en"],
                     "cases": scen.resolve_cases([sid]),
                     "forced_matrix": scen.SCENARIOS[sid]["forced_matrix"],
                     "perf_default": scen.SCENARIOS[sid]["perf"]}
               for sid in scen.SCENARIO_ORDER}
        print(json.dumps(out, ensure_ascii=False, indent=1))
    elif args.command == "analyze":
        if not args.path:
            raise SystemExit("analyze requires a dataset path")
        print(json.dumps(ds.analyze_custom(args.path), ensure_ascii=False, indent=1, default=str))
    elif args.command == "convert":
        if not args.path:
            raise SystemExit("convert requires a dataset path")
        analysis = ds.analyze_custom(args.path)
        path = ds.convert_custom(analysis, args.name, log=print)
        print(json.dumps({"converted": path, "rows": analysis["n_rows"],
                          "mapping": analysis["mapping"]}, ensure_ascii=False, indent=1))
    elif args.command == "run":
        if not args.config:
            raise SystemExit("run requires --config")
        cmd_run(args.config)


if __name__ == "__main__":
    main()
