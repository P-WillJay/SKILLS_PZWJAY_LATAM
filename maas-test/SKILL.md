---
name: maas-test
description: >-
  MaaS / LLM API 兼容性与性能测试。当用户要测试、对比或选型 LLM API 服务
  （MaaS 厂商、OpenAI 兼容端点、Anthropic 风格端点、vLLM/Ollama 自建服务），
  或提到 tool_choice 静默失效、流式协议、思考 token、限流、TTFT/TPS、
  换厂商前的兼容性验证时使用。通过对话收集需求，驱动 engine/run.py 执行，
  产出双语 HTML 报告。Test & compare LLM API endpoints (MaaS vendors,
  OpenAI-compatible or Anthropic-style) for compatibility, silent defects,
  and performance; produces a bilingual HTML report.
---

# MaaS API 测试（maas-test）

对 LLM API 端点做兼容性与性能体检，专抓**静默缺陷**（HTTP 200 但行为不符——
客户端无法感知的最危险缺陷类别）。你是交互层：**对话收集需求 → 写配置 JSON →
驱动引擎脚本 → 解读结果**。不要让用户直接跑 Python 向导；所有交互由你完成。

## 目录

```
engine/run.py      唯一入口（install/check/scenarios/analyze/convert/run）
engine/*.py        引擎模块（不要直接调用，一律经 run.py）
templates/         自定义数据集样例模板
data/              内置数据集（已随 skill 分发）
results/           运行输出（report.html + 原始 JSON）
REFERENCE.md       完整参考文档（判定状态、场景映射、数据集、配置格式）
```

所有命令在 skill 根目录下执行：`python engine/run.py <command>`。
依赖：Python 3.10+、`requests`（可选 `pyarrow`）。

## 工作流程

### 1. 对话收集需求

依次确认。**场景和长度档位必须列出选项让用户选（支持多选），不要替用户默认**；
只有 reps 等细节参数用户没提时才用默认值。

1. **目标**：哪些端点要测？每个需要：base URL、API Key、模型名、API 风格
   （anthropic / openai，可自动推断）。多目标 = 横向对比报告。
   已知厂商预设与已知限制见 REFERENCE.md §3。
2. **场景（多选）**：把 7 个场景作为**独立选项**逐个列出让用户勾选：
   chatbot / agent / rag / extraction / code / multimodal / selection
   （全量 48 项体检）。**绝不打包成组合选项**（如"Agent + Chatbot"这种
   捆绑套餐）；若提问工具单题选项数受限（如最多 4 个），就拆成两道
   多选题覆盖全部 7 个场景。可选一个、几个或全部；用户拿不准时按其
   业务形态推荐，但选择权在用户。
3. **长度档位（每场景；输入、输出各自可单选或多选）**：
   对用户选中的**每个场景**，分别列出输入、输出的全部档位选项
   **（带具体 token 数字）**让用户勾选：
   输入 short(<0.5k tok) / medium(0.5k–2k) / long(2k–8k) / ultra(8k+) / mixed；
   输出（max_tokens 预算）short(≤256) / medium(≤512) / long(≤1.5k) / ultra(≤2k) / mixed。
   默认值只是**预选建议**（标出来即可）——用户可以只选一项、任选几项或全选，
   **不是只能整组接受默认组合**；用户明确说"用默认"才直接落默认值。
   各场景的预选建议（常用形态）：

   | 场景 | 输入预选 | 输出预选 |
   |---|---|---|
   | chatbot | short+medium | short |
   | agent | short | short |
   | rag | long+ultra | medium |
   | extraction | medium+long | short |
   | code | medium | medium |
   | multimodal | short | short |
   | selection | mixed | mixed |

   配置写法 `"scenario_tiers": {"<场景>": {"input": [...], "output": [...]}}`，
   未写的场景自动落预选建议。档位决定性能测试的 prompt 选取、输出 token 预算
   和数据集条目过滤；功能用例不受影响（用内置短 prompt）。
4. **参数**（默认值）：reps=2、matrix_reps=2、perf_on=False（场景推荐开启时
   perf_runs=10）、concurrency=None、language=zh、frugal=False。
5. **数据集**：内置 4 个已分发（chatbot/short_math/rag_long/code）。
   用户要用自己的数据 → 走"自定义数据集"流程（下文）。

给出 token 消耗粗估后再执行（case 数 × reps × 目标数）。

### 2. API Key 处理（重要）

- **绝不**把完整 key 写进任何会保留的文件、报告或对话输出。
- 首选：让用户设环境变量，配置里写 `"key_env": "MY_KEY_VAR"`。
- 次选：配置里临时写 `"key"`，**运行结束后立即删除配置文件**。
- 报告与结果 JSON 中 key 自动脱敏（`sk-***abcd`），无需处理。

### 3. 执行

写配置到临时文件（如 `engine/tmp_cfg.json`），然后：

```
python engine/run.py run --config engine/tmp_cfg.json
```

输出末尾有 `===SUMMARY_JSON===` 块——解析它向用户汇报，不要贴整段日志。
运行完成后删除含 key 的临时配置。长任务放后台跑，完成后汇报。

配置格式：

```json
{
  "targets": [
    {"id": "t1", "style": "anthropic",
     "base": "https://api.example.com/anthropic",
     "key_env": "VENDOR_A_KEY", "model": "glm-5.3", "label": "厂商A"}
  ],
  "scenarios": ["agent"],
  "scenario_tiers": {"agent": {"input": ["short"], "output": ["short"]}},
  "reps": 2, "matrix_reps": 2,
  "perf_on": false, "perf_runs": 10,
  "concurrency": null,
  "language": "zh", "frugal": false,
  "datasets": {}
}
```

### 4. 汇报与解读

从 SUMMARY_JSON 拿到每目标的 counts / silent_defects / perf，向用户给出：

- **报告路径**：`results/<run_id>/report.html`（双语可切换）
- **报告内容**：结论卡、功能用例矩阵（中性分组命名，不出现基准品牌名）、
  强制 tool_choice 矩阵（每格可展开完整请求/响应）、性能表、
  **用例详情区（全部用例含 PASS 的完整 HTTP 请求/响应，流式用例记录
  SSE 事件流；非 PASS 默认展开）**
- **一句话结论**：如"该端点可用于 Agent 场景，但强制 tool_choice 静默失效，
  依赖它的客户端必须自检响应"
- **静默缺陷优先讲**：silent_defects > 0 时必须置顶强调

判定状态解读（详细见 REFERENCE.md §5）：

| 状态 | 含义 | 向用户解释 |
|---|---|---|
| PASS | 行为符合预期 | — |
| FAIL | 行为不符 | 看失败详情里的完整请求/响应证据 |
| UNSUPPORTED | 显式拒绝（400 等） | 可感知可降级，**不算缺陷** |
| SILENT-FAIL | 200 但强制语义未生效 | **最高危**：客户端无法感知，必须自检 |
| LENIENT | 应拒绝的请求被静默接受 | 客户端需自行校验（如 schema、tool id） |
| FLAKY | 多次结果不稳定 | 建议加大 reps 复测 |

已知陷阱（实测沉淀，汇报时主动提醒）：

- **思考预算**：多数厂商把 thinking token 计入 max_tokens，小预算会被思考耗尽
  （stop_reason=max_tokens、正文为空）——这不是 API 缺陷，是预算问题。
- **厂商严格性 ≠ 缺陷**：官方 API 会 400 拒绝伪造的 tool_use id，
  tool_result_bad_id / tool_missing_param 在其上 FAIL 属厂商校验严格，
  证据里有完整响应可判别。
- **限流**：429 带 Retry-After（华为实测 4 req/s），引擎已自动退避。

## 其他命令

```
python engine/run.py check                # 数据集状态
python engine/run.py install              # 重新下载/更新内置数据集
python engine/run.py scenarios             # 场景→用例映射（给用户讲场景时用）
python engine/_regen_report.py results/<run_id>   # 用旧 run.json 重新生成报告（渲染器升级后补升级旧报告）
```

### 自定义数据集流程

用户给出文件路径（JSONL/JSON/CSV）后：

1. `python engine/run.py analyze <path>` → 展示识别结果（字段映射、条数、
   长度分布、场景推断）给用户确认
2. 确认后 `python engine/run.py convert <path> --name <名字>`
   （生成转换副本，**不动原文件**）
3. 配置里 `"datasets": {"custom:<名字>": {}}` 引用

字段识别范围与样例见 `templates/README.md`。结构不符时按分析结果提示用户
需要哪些改造，参照 templates/ 里的模板。
