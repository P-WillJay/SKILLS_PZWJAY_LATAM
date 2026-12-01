# -*- coding: utf-8 -*-
"""Dataset management: manifest, install-time download (multi-source with
auto-fallback), verification, and custom-dataset import with structure
analysis. Datasets are NOT bundled with the tool - they are downloaded at
install time into data/.

Source strategy (confirmed decision #8): try in order -
  1. HuggingFace datasets-server rows API (plain JSON, no extra deps)
  2. hf-mirror.com (parquet via pyarrow if installed, else skipped)
  3. offline package in data/offline/<name>.jsonl
If the primary source for a dataset is dead, fall through to the next
candidate dataset for the same scenario (confirmed decision: auto-replace
with a notice), then to the offline package.
"""
import csv
import io
import json
import os

import requests

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
OFFLINE_DIR = os.path.join(DATA_DIR, "offline")

# ---------------------------------------------------------------------------
# Manifest (M1 research, verified 2026-12-01)
# ---------------------------------------------------------------------------
# sources: list of (kind, spec) tried in order.
#   ("hf", dataset_id, config, split, max_rows)
#   ("mirror", dataset_id, parquet_glob_hint)   - needs pyarrow
#   ("offline", filename)
MANIFEST = {
    "chatbot": {
        "label_zh": "多轮对话（MT-Bench）", "label_en": "Multi-turn chat (MT-Bench)",
        "tiers": ["short", "medium"],
        "sources": [
            ("hf", "HuggingFaceH4/mt_bench_prompts", "default", "train", 80),
            ("mirror", "HuggingFaceH4/mt_bench_prompts"),
            ("offline", "chatbot.jsonl"),
        ],
        "field_map": {"messages": "prompt", "tags": "category", "expected": "reference"},
    },
    "short_math": {
        "label_zh": "短输入数学（GSM8K test）", "label_en": "Short math (GSM8K test)",
        "tiers": ["short"],
        "sources": [
            ("hf", "openai/gsm8k", "main", "test", 200),
            ("mirror", "openai/gsm8k"),
            ("offline", "short_math.jsonl"),
        ],
        "field_map": {"prompt": "question", "expected": "answer"},
    },
    "rag_long": {
        "label_zh": "长文问答（LongBench）", "label_en": "Long-doc QA (LongBench)",
        "tiers": ["long", "ultra"],
        "sources": [
            ("hf", "zai-org/LongBench", None, "test", 60),   # ID migrated from THUDM/LongBench
            ("zip", "zai-org/LongBench", "data.zip", 60),    # loader-script dataset: data in zip
            ("hf", "hotpotqa/hotpot_qa", "distractor", "validation", 60,
             {"prompt": "question", "context": "context", "expected": "answer", "tags": "type"}),
            ("offline", "rag_long.jsonl"),
        ],
        "field_map": {"prompt": "input", "context": "context", "expected": "answers",
                      "tags": "dataset", "length_chars": "length"},
    },
    "code": {
        "label_zh": "代码生成（HumanEval）", "label_en": "Code generation (HumanEval)",
        "tiers": ["medium"],
        "sources": [
            ("hf", "openai/openai_humaneval", None, "test", 20),
            ("mirror", "openai/openai_humaneval"),
            ("offline", "code.jsonl"),
        ],
        "field_map": {"prompt": "prompt", "expected": "canonical_solution"},
    },
}

TIER_TOKEN_BOUNDS = {"short": (0, 500), "medium": (500, 2000),
                     "long": (2000, 8000), "ultra": (8000, 10 ** 9)}


def tier_of_text(text):
    est_tokens = len(text) // 4
    for tier, (lo, hi) in TIER_TOKEN_BOUNDS.items():
        if lo <= est_tokens < hi:
            return tier
    return "ultra"


# ---------------------------------------------------------------------------
# Source accessors
# ---------------------------------------------------------------------------

def _hf_rows(dataset_id, config, split, max_rows, log=print):
    """Fetch rows via the datasets-server rows API. Returns (rows, meta) or raises."""
    base = "https://datasets-server.huggingface.co"
    if config is None or split is None:
        r = requests.get(base + "/splits", params={"dataset": dataset_id}, timeout=30)
        r.raise_for_status()
        splits = r.json().get("splits") or []
        if not splits:
            raise RuntimeError("no splits reported for " + dataset_id)
        config = config or splits[0]["config"]
        split = split or splits[0]["split"]
    rows, offset = [], 0
    total = None
    while len(rows) < max_rows:
        length = min(100, max_rows - len(rows))
        r = requests.get(base + "/rows", params={"dataset": dataset_id, "config": config,
                                                 "split": split, "offset": offset, "length": length},
                         timeout=60)
        r.raise_for_status()
        data = r.json()
        total = data.get("num_rows_total", total)
        batch = [item.get("row", {}) for item in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
    meta = {"source": "huggingface", "dataset": dataset_id, "config": config,
            "split": split, "num_rows_total": total}
    return rows, meta


def _mirror_parquet(dataset_id, max_rows, log=print):
    """Fetch via hf-mirror.com. Requires pyarrow; skipped if not installed."""
    try:
        import pyarrow.parquet as pq  # noqa: optional dependency
    except ImportError:
        raise RuntimeError("pyarrow not installed - mirror source unavailable")
    api = "https://hf-mirror.com/api/datasets/" + dataset_id
    r = requests.get(api, timeout=30)
    r.raise_for_status()
    files = [s.get("rfilename") for s in r.json().get("siblings", [])]
    pq_files = [f for f in files if f and f.endswith(".parquet")]
    if not pq_files:
        raise RuntimeError("no parquet files listed for " + dataset_id)
    rows = []
    for fname in pq_files:
        url = "https://hf-mirror.com/datasets/%s/resolve/main/%s" % (dataset_id, fname)
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        table = pq.read_table(io.BytesIO(r.content))
        rows.extend(table.to_pylist())
        if len(rows) >= max_rows:
            break
    meta = {"source": "hf-mirror", "dataset": dataset_id}
    return rows[:max_rows], meta


def _offline_package(filename, log=print):
    path = os.path.join(OFFLINE_DIR, filename)
    if not os.path.exists(path):
        raise RuntimeError("offline package missing: " + path)
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    meta = {"source": "offline", "dataset": filename}
    return rows, meta


def _zip_jsonl(dataset_id, zip_name, max_rows, log=print):
    """Loader-script datasets (e.g. LongBench) ship data in a zip of
    per-task .jsonl files. Download from HF or hf-mirror, parse in memory."""
    import zipfile
    last = None
    for host in ("https://huggingface.co", "https://hf-mirror.com"):
        url = "%s/datasets/%s/resolve/main/%s" % (host, dataset_id, zip_name)
        try:
            r = requests.get(url, timeout=600)
            r.raise_for_status()
            zf = zipfile.ZipFile(io.BytesIO(r.content))
            per_file = []
            for name in zf.namelist():
                if name.endswith(".jsonl"):
                    lines = []
                    for line in zf.read(name).decode("utf-8", "replace").splitlines():
                        if line.strip():
                            try:
                                lines.append(json.loads(line))
                            except ValueError:
                                pass
                    if lines:
                        per_file.append(lines)
            if not per_file:
                raise RuntimeError("no .jsonl files inside " + zip_name)
            # round-robin across task files for diversity
            rows, i = [], 0
            while len(rows) < max_rows:
                added = False
                for lines in per_file:
                    if i < len(lines) and len(rows) < max_rows:
                        rows.append(lines[i])
                        added = True
                if not added:
                    break
                i += 1
            meta = {"source": "zip", "dataset": "%s/%s @%s" % (dataset_id, zip_name, host)}
            log("  [zip] %s: %d jsonl files, took %d rows" % (zip_name, len(per_file), len(rows)))
            return rows, meta
        except Exception as e:
            last = str(e)[:200]
            log("  [zip] %s failed: %s" % (host, last))
    raise RuntimeError(last or "zip source failed")


def _apply_field_map(rows, field_map):
    """Normalize raw dataset rows into the internal schema:
    {prompt|messages, expected?, context?, tags?, tier}"""
    out = []
    for i, row in enumerate(rows):
        item = {"id": i}
        if "messages" in field_map and field_map["messages"] in row:
            item["messages"] = row[field_map["messages"]]
        if "prompt" in field_map and field_map["prompt"] in row:
            item["prompt"] = row[field_map["prompt"]]
        if "expected" in field_map and field_map["expected"] in row:
            item["expected"] = row[field_map["expected"]]
        if "context" in field_map and field_map["context"] in row:
            item["context"] = row[field_map["context"]]
        if "tags" in field_map and field_map["tags"] in row:
            item["tags"] = row[field_map["tags"]]
        if "length_chars" in field_map and field_map["length_chars"] in row:
            item["length_chars"] = row[field_map["length_chars"]]
        text = item.get("prompt") or (json.dumps(item.get("messages"), ensure_ascii=False)
                                     if item.get("messages") else "")
        if item.get("context"):
            text = str(item["context"]) + " " + str(text)
        item["tier"] = tier_of_text(str(text))
        out.append(item)
    return out


def install_dataset(key, log=print, max_rows_override=None):
    """Try all sources for a dataset key in order. Returns install record
    {key, source, dataset, rows, path} or raises RuntimeError."""
    spec = MANIFEST[key]
    errors = []
    for source in spec["sources"]:
        kind = source[0]
        field_map = spec["field_map"]
        try:
            if kind == "hf":
                if len(source) == 6:          # per-source field_map override
                    _, did, config, split, max_rows, field_map = source
                else:
                    _, did, config, split, max_rows = source
                if max_rows_override:
                    max_rows = max_rows_override
                rows, meta = _hf_rows(did, config, split, max_rows, log)
            elif kind == "zip":
                _, did, zip_name, max_rows = source
                if max_rows_override:
                    max_rows = max_rows_override
                rows, meta = _zip_jsonl(did, zip_name, max_rows, log)
            elif kind == "mirror":
                _, did = source
                rows, meta = _mirror_parquet(did, max_rows_override or 100, log)
            else:
                _, fname = source
                rows, meta = _offline_package(fname, log)
            if not rows:
                raise RuntimeError("source returned 0 rows")
            items = _apply_field_map(rows, field_map)
            os.makedirs(DATA_DIR, exist_ok=True)
            path = os.path.join(DATA_DIR, key + ".jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for item in items:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            rec = {"key": key, "source": meta["source"], "dataset": meta.get("dataset", ""),
                   "rows": len(items), "path": path,
                   "label_zh": spec["label_zh"], "label_en": spec["label_en"]}
            log("  [%s] installed from %s: %s (%d rows)" % (key, meta["source"], meta.get("dataset", ""), len(items)))
            return rec
        except Exception as e:
            errors.append("%s:%s" % (kind, source[1] if len(source) > 1 else "?") + " -> " + str(e)[:200])
            log("  [%s] source %s failed: %s" % (key, kind, str(e)[:200]))
    raise RuntimeError("all sources failed for '%s': %s" % (key, " | ".join(errors)))


def install_all(log=print):
    """Install every manifest dataset. Returns (installed, failed) dicts."""
    installed, failed = {}, {}
    for key in MANIFEST:
        try:
            installed[key] = install_dataset(key, log)
        except Exception as e:
            failed[key] = str(e)[:300]
    return installed, failed


def check_installed():
    """Report which datasets are present locally with row counts."""
    status = {}
    for key in MANIFEST:
        path = os.path.join(DATA_DIR, key + ".jsonl")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                n = sum(1 for line in f if line.strip())
            status[key] = {"installed": True, "rows": n}
        else:
            status[key] = {"installed": False, "rows": 0}
    return status


def load_dataset(key, tiers=None, limit=None):
    """Load installed dataset items, optionally filtered by length tier."""
    path = os.path.join(DATA_DIR, key + ".jsonl")
    if not os.path.exists(path):
        return []
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    if tiers:
        items = [x for x in items if x.get("tier") in tiers]
    if limit:
        items = items[:limit]
    return items


# ---------------------------------------------------------------------------
# Custom dataset import (confirmed decision #9)
# ---------------------------------------------------------------------------

PROMPT_FIELDS = ["prompt", "question", "input", "query", "instruction", "text"]
EXPECTED_FIELDS = ["expected", "answer", "reference", "expected_output", "output", "response", "gold"]
MESSAGES_FIELDS = ["messages", "turns", "conversation", "conversation_a", "history", "dialog"]
CONTEXT_FIELDS = ["context", "passage", "document", "background", "docs", "context_str"]
TOOLS_FIELDS = ["tools", "functions", "tool_definitions"]
IMAGE_FIELDS = ["image", "image_url", "image_path", "img"]
TAG_FIELDS = ["category", "scene", "scenario", "task", "dataset", "type", "label"]


def _read_any(path):
    """Read JSONL / JSON / CSV into a list of dicts."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".jsonl":
        rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    if ext == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for k in ("data", "rows", "items", "examples"):
                if isinstance(data.get(k), list):
                    return data[k]
            return [data]
        raise RuntimeError("unsupported JSON structure")
    if ext == ".csv":
        with open(path, encoding="utf-8-sig", newline="") as f:
            return [dict(r) for r in csv.DictReader(f)]
    raise RuntimeError("unsupported file type: %s (supported: .jsonl / .json / .csv)" % ext)


def _find_field(row, candidates):
    for c in candidates:
        if c in row and row[c] not in (None, ""):
            return c
    return None


def analyze_custom(path):
    """Structure analysis for a custom dataset. Returns an analysis dict for
    user confirmation - never modifies the original file."""
    rows = _read_any(path)
    if not rows:
        raise RuntimeError("file contains no rows")
    sample = rows[: min(5, len(rows))]
    keys = []
    for r in rows[:50]:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    first = rows[0] if isinstance(rows[0], dict) else {}
    mapping = {
        "messages": _find_field(first, MESSAGES_FIELDS),
        "prompt": _find_field(first, PROMPT_FIELDS),
        "expected": _find_field(first, EXPECTED_FIELDS),
        "context": _find_field(first, CONTEXT_FIELDS),
        "tools": _find_field(first, TOOLS_FIELDS),
        "image": _find_field(first, IMAGE_FIELDS),
        "tags": _find_field(first, TAG_FIELDS),
    }
    if not mapping["messages"] and not mapping["prompt"]:
        raise RuntimeError(
            "no conversation/prompt field recognized; expected one of: %s"
            % ", ".join(MESSAGES_FIELDS + PROMPT_FIELDS))
    # length distribution
    tiers = {"short": 0, "medium": 0, "long": 0, "ultra": 0}
    total_chars = 0
    for r in rows:
        text = ""
        if mapping["messages"] and isinstance(r.get(mapping["messages"]), list):
            text = json.dumps(r[mapping["messages"]], ensure_ascii=False)
        elif mapping["prompt"]:
            text = str(r.get(mapping["prompt"]) or "")
        if mapping["context"]:
            text = str(r.get(mapping["context"]) or "") + " " + text
        tiers[tier_of_text(text)] += 1
        total_chars += len(text)
    # scenario inference
    inferred = "chatbot"
    if mapping["tools"]:
        inferred = "agent"
    elif mapping["context"]:
        inferred = "rag"
    elif mapping["image"]:
        inferred = "multimodal"
    elif mapping["prompt"] and "code" in str(path).lower():
        inferred = "code"
    return {
        "path": path, "format": os.path.splitext(path)[1].lower(),
        "n_rows": len(rows), "fields": keys, "mapping": mapping,
        "tier_distribution": tiers, "avg_chars": total_chars // max(1, len(rows)),
        "inferred_scenario": inferred, "sample": sample,
    }


def convert_custom(analysis, name, log=print):
    """Convert the analyzed custom dataset into the internal schema. Writes a
    CONVERTED COPY next to the tool's data dir - the original file is never
    touched. Returns the output path."""
    rows = _read_any(analysis["path"])
    m = analysis["mapping"]
    items = []
    for i, r in enumerate(rows):
        item = {"id": i, "custom": True}
        if m["messages"] and isinstance(r.get(m["messages"]), list):
            item["messages"] = r[m["messages"]]
        if m["prompt"]:
            item["prompt"] = r.get(m["prompt"])
        if m["expected"]:
            item["expected"] = r.get(m["expected"])
        if m["context"]:
            item["context"] = r.get(m["context"])
        if m["tools"]:
            item["tools"] = r.get(m["tools"])
        if m["image"]:
            item["image_ref"] = r.get(m["image"])
        if m["tags"]:
            item["tags"] = r.get(m["tags"])
        text = item.get("prompt") or (json.dumps(item["messages"], ensure_ascii=False)
                                     if item.get("messages") else "")
        if item.get("context"):
            text = str(item["context"]) + " " + str(text)
        item["tier"] = tier_of_text(str(text))
        items.append(item)
    os.makedirs(DATA_DIR, exist_ok=True)
    safe = "".join(ch for ch in name if ch.isalnum() or ch in "-_") or "custom"
    path = os.path.join(DATA_DIR, "custom_" + safe + ".jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    log("  converted %d rows -> %s (original untouched)" % (len(items), path))
    return path


def list_custom():
    """List imported custom datasets."""
    out = []
    if os.path.isdir(DATA_DIR):
        for fname in sorted(os.listdir(DATA_DIR)):
            if fname.startswith("custom_") and fname.endswith(".jsonl"):
                path = os.path.join(DATA_DIR, fname)
                with open(path, encoding="utf-8") as f:
                    n = sum(1 for line in f if line.strip())
                out.append({"name": fname[len("custom_"):-len(".jsonl")], "path": path, "rows": n})
    return out


def load_custom(name, tiers=None, limit=None):
    path = os.path.join(DATA_DIR, "custom_" + name + ".jsonl")
    if not os.path.exists(path):
        return []
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    if tiers:
        items = [x for x in items if x.get("tier") in tiers]
    if limit:
        items = items[:limit]
    return items
