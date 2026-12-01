# -*- coding: utf-8 -*-
"""Scenario -> case mapping.

Case IDs come from three registries:
  - Meli suite (suite_bridge.ts.ANTHROPIC_CASES / OPENAI_CASES)
  - agentic.AGENTIC_CASES
  - extra_cases.EXTRA_CASES
plus the special forced-tool_choice matrix (ISSUE.md reproduction).

Each scenario lists the functional case IDs it needs, whether it includes
the forced matrix, and whether perf (L10) is recommended by default.
"""

SCENARIOS = {
    "chatbot": {
        "name_zh": "Chatbot / 客服", "name_en": "Chatbot / customer service",
        "cases": [
            # L1
            "basic_fact", "basic_math", "multi_turn", "messages_system_string",
            "messages_system_blocks", "instruction_following", "stop_sequence",
            "generation_parameters", "seed_consistency",
            # L2
            "stream_text", "stream_usage", "stream_thinking_delta",
            # L7
            "cache", "messages_block_level_cache_control", "cache_hit_verification",
            "token_count_sanity",
        ],
        "forced_matrix": False, "perf": True,
        "why_zh": "对话质量、流式体验、缓存省钱、响应速度",
        "why_en": "Conversation quality, streaming UX, cache savings, response speed",
    },
    "agent": {
        "name_zh": "Agent / 工作流", "name_en": "Agent / workflow",
        "cases": [
            # L4 (all)
            "tool_auto", "tool_forced", "messages_tool_choice_any", "tool_choice_none",
            "tool_roundtrip", "tool_stream", "tools_parallel", "parallel_roundtrip",
            "parallel_multiple", "tools_large_array", "tool_result_is_error",
            "tool_result_bad_id", "tool_irrelevance", "stream_tool_delta",
            # L9
            "tool_missing_param", "thinking_with_tools", "reasoning_tool_roundtrip",
            # L3
            "structured_output", "json_mode", "schema_violation",
            # L5
            "reasoning", "messages_thinking_disabled", "stream_thinking_delta",
            # L2
            "stream_text", "stream_usage",
        ],
        "forced_matrix": True, "perf": False,
        "why_zh": "工具调用可靠性是命脉；强制调用/结构化兜底；思考预算",
        "why_en": "Tool-call reliability is the lifeline; forced calls / structured fallback; thinking budget",
    },
    "rag": {
        "name_zh": "RAG / 知识库", "name_en": "RAG / knowledge base",
        "cases": [
            # L1
            "basic_fact", "multi_turn", "instruction_following", "long_context",
            "messages_system_string",
            # L7
            "cache", "cache_hit_verification", "messages_block_level_cache_control",
            "token_count_sanity",
            # L3
            "structured_output",
            # L2
            "stream_text",
        ],
        "forced_matrix": False, "perf": True,
        "why_zh": "上下文记忆、缓存命中、长文召回、引用格式",
        "why_en": "Context recall, cache hits, long-document recall, citation format",
    },
    "extraction": {
        "name_zh": "结构化抽取", "name_en": "Structured extraction",
        "cases": [
            # L3
            "structured_output", "json_mode", "schema_violation",
            # L4 forced
            "tool_forced", "messages_tool_choice_any",
            # L1
            "basic_fact", "instruction_following", "generation_parameters",
        ],
        "forced_matrix": True, "perf": False,
        "why_zh": "schema 严格性、强制调用兜底",
        "why_en": "Schema strictness, forced-call fallback",
    },
    "code": {
        "name_zh": "代码助手", "name_en": "Coding assistant",
        "cases": [
            # L1
            "basic_fact", "go_generation", "generation_parameters",
            "instruction_following", "stop_sequence", "seed_consistency",
            # L2
            "stream_text", "stream_usage",
        ],
        "forced_matrix": False, "perf": True,
        "why_zh": "流式体验、停止控制、速度",
        "why_en": "Streaming UX, stop control, speed",
    },
    "multimodal": {
        "name_zh": "多模态应用", "name_en": "Multimodal app",
        "cases": [
            # L6
            "multimodal_image",
            # L1
            "basic_fact", "multi_turn", "instruction_following",
        ],
        "forced_matrix": False, "perf": False,
        "why_zh": "图片理解（含静默丢弃检测）",
        "why_en": "Image understanding (incl. silent-drop detection)",
    },
    "selection": {
        "name_zh": "选型对比（全量体检）", "name_en": "Vendor selection (full checkup)",
        "cases": "__all__",
        "forced_matrix": True, "perf": True,
        "why_zh": "换厂商/换模型前的完整体检",
        "why_en": "Complete checkup before switching vendor/model",
    },
}

SCENARIO_ORDER = ["chatbot", "agent", "rag", "extraction", "code", "multimodal", "selection"]


def resolve_cases(scenario_ids):
    """Expand scenario IDs into an ordered, de-duplicated case-ID list."""
    import agentic
    import extra_cases
    from suite_bridge import ts
    meli = {c[0] for c in ts.ANTHROPIC_CASES} | {c[0] for c in ts.OPENAI_CASES}
    agentic_ids = [c[0] for c in agentic.AGENTIC_CASES]
    extra_ids = [c[0] for c in extra_cases.EXTRA_CASES]
    all_order = [c[0] for c in ts.ANTHROPIC_CASES] + agentic_ids + extra_ids

    picked = []
    for sid in scenario_ids:
        sc = SCENARIOS.get(sid)
        if not sc:
            continue
        if sc["cases"] == "__all__":
            return list(all_order)
        for cid in sc["cases"]:
            if cid not in picked and (cid in meli or cid in agentic_ids or cid in extra_ids):
                picked.append(cid)
    # keep registry order for stable output
    return [cid for cid in all_order if cid in picked]


def which_registry(cid):
    """Return which registry a case ID belongs to: 'meli' / 'agentic' / 'extra'."""
    from suite_bridge import ts
    import agentic
    import extra_cases
    if any(c[0] == cid for c in ts.ANTHROPIC_CASES) or any(c[0] == cid for c in ts.OPENAI_CASES):
        return "meli"
    if any(c[0] == cid for c in agentic.AGENTIC_CASES):
        return "agentic"
    if any(c[0] == cid for c in extra_cases.EXTRA_CASES):
        return "extra"
    return None
