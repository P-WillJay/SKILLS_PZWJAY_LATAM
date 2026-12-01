# -*- coding: utf-8 -*-
"""Vendor presets for the MaaS tokens testing tool.

Each preset carries:
  - default endpoint templates for both API styles (customer edits in wizard)
  - known limitations, surfaced in the wizard and used by the runner to
    classify explicit rejections as UNSUPPORTED instead of FAIL.
API keys are NEVER stored here; the wizard collects them into memory only.
"""
import re

VENDORS = {
    "huawei": {
        "name_zh": "华为云 ModelArts", "name_en": "Huawei Cloud ModelArts",
        "endpoints": {
            "anthropic": "https://api-ap-southeast-1.modelarts-maas.com/anthropic",
            "openai": "https://api-ap-southeast-1.modelarts-maas.com/v1",
        },
        "limits_zh": [
            "实测限流 4 req/s（错误码 ModelArts.81101），429 带 Retry-After",
            "已知静默缺陷（DeepSeek-v4.1 Flash 1017 实测）：强制 tool_choice(tool/any) 被接入层丢弃，200 但不生效",
            "已知静默缺陷：output_config json_schema 被丢弃",
        ],
        "limits_en": [
            "Measured rate limit 4 req/s (ModelArts.81101), 429 with Retry-After",
            "Known silent defect (measured on DeepSeek-v4.1 Flash 1017): forced tool_choice (tool/any) dropped by gateway - 200 but not honored",
            "Known silent defect: output_config json_schema silently dropped",
        ],
    },
    "alibaba": {
        "name_zh": "阿里云 MaaS / 百炼", "name_en": "Alibaba Cloud MaaS / Bailian",
        "endpoints": {
            "anthropic": "https://<your-app>.<region>.maas.aliyuncs.com/apps/anthropic",
            "openai": "https://<your-app>.<region>.maas.aliyuncs.com/compatible-mode/v1",
        },
        "limits_zh": [
            "端点含应用专属子域名（ws-xxx），需从控制台复制完整 base_url",
            "实测功能兼容性最完整：强制 tool_choice 与 output_config 均严格生效",
        ],
        "limits_en": [
            "Endpoints carry an app-specific subdomain (ws-xxx); copy the full base_url from the console",
            "Measured as the most complete: forced tool_choice and output_config both strictly honored",
        ],
    },
    "deepseek": {
        "name_zh": "DeepSeek 原厂", "name_en": "DeepSeek official API",
        "endpoints": {
            "anthropic": "https://api.deepseek.com/anthropic",
            "openai": "https://api.deepseek.com/v1",
        },
        "limits_zh": [
            "思考模式不支持强制 tool_choice：显式 400（可感知可降级），关闭思考后生效 → 工具按 UNSUPPORTED 处理",
            "模型名体系不同：deepseek-flash / deepseek-v4-pro（不接受带日期后缀的名称）",
            "output_config json_schema 同样被静默丢弃",
        ],
        "limits_en": [
            "Thinking mode rejects forced tool_choice with explicit 400 (detectable); works with thinking disabled -> classified UNSUPPORTED",
            "Different model naming: deepseek-flash / deepseek-v4-pro (dated suffixes rejected)",
            "output_config json_schema also silently dropped",
        ],
    },
    "zhipu": {
        "name_zh": "智谱 GLM 原厂", "name_en": "Zhipu GLM official API",
        "endpoints": {
            "anthropic": "https://open.bigmodel.cn/api/anthropic",
            "openai": "https://open.bigmodel.cn/api/paas/v4",
        },
        "limits_zh": [
            "GLM-5.3 曾出现分类器/模型临时不可用与 thinking 不可关闭的情况，测试时注意区分服务故障与协议行为",
        ],
        "limits_en": [
            "GLM-5.3 previously showed transient unavailability and thinking that could not be disabled; distinguish service outages from protocol behavior",
        ],
    },
    "openrouter": {
        "name_zh": "OpenRouter", "name_en": "OpenRouter",
        "endpoints": {
            "anthropic": "https://openrouter.ai/api/anthropic",
            "openai": "https://openrouter.ai/api/v1",
        },
        "limits_zh": [
            "模型名格式为 vendor/model（如 deepseek/deepseek-chat）",
            "作为对照基准：ISSUE.md 中 OpenRouter 强制 tool_choice 正常工作",
        ],
        "limits_en": [
            "Model names are vendor/model (e.g. deepseek/deepseek-chat)",
            "Useful baseline: OpenRouter honored forced tool_choice in ISSUE.md testing",
        ],
    },
    "custom": {
        "name_zh": "自定义（vLLM / Ollama / 其他）", "name_en": "Custom (vLLM / Ollama / other)",
        "endpoints": {
            "anthropic": "http://localhost:8000/anthropic",
            "openai": "http://localhost:8000/v1",
        },
        "limits_zh": ["自建服务请确认 API key 鉴权是否启用（vLLM --api-key / Ollama 默认无鉴权）"],
        "limits_en": ["For self-hosted, check whether API key auth is enabled (vLLM --api-key / Ollama default: none)"],
    },
}

VENDOR_ORDER = ["huawei", "alibaba", "deepseek", "zhipu", "openrouter", "custom"]


def mask_key(key):
    """Mask an API key for reports/logs: keep first 5 and last 4 chars."""
    if not key:
        return "(empty)"
    if len(key) <= 12:
        return key[:3] + "***"
    return key[:5] + "***" + key[-4:]


def guess_style(base_url, explicit=None):
    """Infer API style from the base_url if the user chose 'auto'."""
    if explicit in ("anthropic", "openai"):
        return explicit
    u = (base_url or "").lower()
    if "/anthropic" in u:
        return "anthropic"
    if "/compatible-mode" in u or "/v1" in u or "/api/paas" in u:
        return "openai"
    return "anthropic"  # default; wizard confirms


def probe_models(base_url, style, key):
    """Best-effort model discovery via /v1/models (OpenAI style) or
    /v1/models (Anthropic style). Returns (list, error)."""
    import requests
    base = (base_url or "").rstrip("/")
    urls = [base + "/models"]
    if style == "anthropic":
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    else:
        headers = {"Authorization": "Bearer " + (key or "")}
    for url in urls:
        try:
            r = requests.get(url, headers=headers, timeout=15)
            if r.status_code == 200:
                data = r.json()
                ids = []
                for item in data.get("data", []):
                    if isinstance(item, dict) and item.get("id"):
                        ids.append(item["id"])
                    elif isinstance(item, str):
                        ids.append(item)
                if ids:
                    return sorted(set(ids)), None
            else:
                last_err = "HTTP %d: %s" % (r.status_code, r.text[:200])
        except Exception as e:
            last_err = repr(e)
    return [], last_err or "no model list endpoint"
