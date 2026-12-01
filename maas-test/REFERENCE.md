# MaaS Tokens 测试工具

交互式 LLM API 兼容性与性能测试工具：选厂商 → 填 endpoint + API Key → 选业务场景 → 自动执行该场景所需的功能项测试（+ 可选性能测试）→ 输出双语 HTML 报告与结论。

目标：让"换 MaaS 厂商 / 换模型"前的兼容性验证从手工脚本变成一键工具。特别针对**静默缺陷**（HTTP 200 但行为不符——客户端无法感知的最危险缺陷类别）设计了专项检测。

---

## 1. 环境要求与安装

- Python 3.10+（仅必需依赖：`requests`）
- 可选：`pyarrow`（启用 hf-mirror parquet 下载源时需要；没有会自动跳过该源）

```bash
pip install requests        # 必需
pip install pyarrow         # 可选
```

**数据集安装**（内置数据集不随工具分发，安装时从多源下载）：

```bash
python maas_test.py install
```

下载源按顺序自动尝试（全部失败会明确提示，可跳过或改用自定义数据集）：

1. HuggingFace datasets-server rows API（纯 JSON，无额外依赖）
2. 数据集仓库原始文件（如 LongBench 的 data.zip，直连 → hf-mirror）
3. hf-mirror parquet（需 pyarrow）
4. 离线数据包 `data/offline/*.jsonl`（本地已拷贝则直接安装）

某个源失效会自动降级到下一候选源并打印提示（如"原源已失效，已替换为 X"）。

## 2. 快速开始

```bash
# 交互式向导（9 步）
python maas_test.py

# 无头模式（CI / 脚本调用），配置格式见第 7 节
python maas_test.py --config my_config.json
```

向导流程：

```
1/9 选模式        单厂商测试 / 多厂商对比（可添加多个目标）
2/9 配置目标      选厂商（6 家预设）→ 确认 endpoint → 输 API Key（仅内存，不保存）
                  → 输模型名（支持 /v1/models 自动探测）
3/9 选场景        chatbot / agent / rag / 抽取 / 代码 / 多模态 / 选型对比（多选）
4/9 选数据集      内置包（缺失时提示安装/替换）或导入自定义数据集
5/9 长度档位      输入（短/中/长/超长/混合）× 输出（同左）
6/9 细节参数      重复次数(默认2) / 性能测试(默认10次串行) / 并发压测(默认关) / frugal(默认关)
                  —— 每项显示默认值，回车确认或修改
7/9 报告语言      中文 / English（报告页面内可随时切换）
8/9 预估确认      显示 token 消耗粗估 → 确认开始
9/9 执行进度      每用例一行实时结果
```

## 3. 厂商预设

| 厂商 | 预设 endpoint 模板 | 已知限制提示（向导中展示） |
|---|---|---|
| 华为云 ModelArts | `api-ap-southeast-1.modelarts-maas.com` | 限流 4 req/s（ModelArts.81101）；强制 tool_choice / output_config 曾静默丢弃 |
| 阿里云 MaaS / 百炼 | 应用专属子域名 `ws-xxx` | 需从控制台复制完整 base_url |
| DeepSeek 原厂 | `api.deepseek.com` | 模型名体系不同（deepseek-flash 等）；思考模式与强制 tool_choice 的交互 |
| 智谱 GLM 原厂 | `open.bigmodel.cn` | 注意区分服务故障与协议行为 |
| OpenRouter | `openrouter.ai` | 模型名 `vendor/model` 格式；可作对照基准 |
| 自定义（vLLM/Ollama 等） | `localhost:8000` | 自建服务注意鉴权是否启用 |

API 风格支持 **Anthropic Messages** 与 **OpenAI compatible** 两种，可自动推断或手选。

## 4. 场景与功能项（48 项，分层 L1–L10）

| 场景 | 覆盖 | 为什么 |
|---|---|---|
| **Chatbot / 客服** | L1 基础对话 + L2 流式 + L7 缓存用量 + L10 性能 | 对话质量、流式体验、缓存省钱、响应速度 |
| **Agent / 工作流** | L4 工具调用全部 + L9 Agent 专项 + L3 结构化 + L5 思考 + 强制矩阵 | 工具调用可靠性是命脉 |
| **RAG / 知识库** | L1 + L7 + L3 + 长上下文 | 上下文记忆、缓存命中、长文召回 |
| **结构化抽取** | L3 + L4（强制）+ L1 | schema 严格性、强制调用兜底 |
| **代码助手** | L1 + L2 + L10 + 停止控制 | 流式体验、停止控制、速度 |
| **多模态应用** | L6 + L1 | 图片理解（含静默丢弃检测） |
| **选型对比** | 全量 48 项 + 强制矩阵 + 性能 | 换厂商/换模型前的完整体检 |

功能项来源：Meli 基准 29 项（久经实战）+ agentic 专项 9 项 + 新增 10 项（参考 BFCL v1–v4 维度：工具无关性 irrelevance、并行+串行混合调用、缺参容错、json_mode、schema 校验、未知字段容忍、思考流式增量、长上下文召回、token 计数合理性、seed 一致性）。

## 5. 判定状态

| 状态 | 含义 |
|---|---|
| **PASS** | 行为符合预期 |
| **FAIL** | 行为不符 |
| **UNSUPPORTED** | 显式拒绝（如 400）——可感知、可降级，不算缺陷 |
| **FLAKY** | 多次重复结果不稳定 |
| **SILENT-FAIL** | **最高危**：HTTP 200 但强制语义未生效，客户端无法感知 |
| **LENIENT** | 应被拒绝的请求被静默接受（如非法 schema、错配 tool id）——客户端需自检 |
| **N/A** | 该 API 风格不适用 |

## 6. 数据集

### 内置数据集（安装时下载，报告记录实际版本）

| 场景 | 数据集 | 规模 | 长度档位 |
|---|---|---|---|
| chatbot | MT-Bench（`HuggingFaceH4/mt_bench_prompts`） | 80×2 轮 | 短 |
| 短输入 | GSM8K test（`openai/gsm8k`） | 200 | 短 |
| RAG/长文 | LongBench（`zai-org/LongBench`，经 data.zip） | 60（21 任务轮询） | 长/超长 |
| 代码 | HumanEval（`openai/openai_humaneval`） | 20 | 短 |

### 自定义数据集

支持 JSONL / JSON / CSV。导入流程（**不会修改你的原文件**）：

1. 向导第 4 步输入文件路径
2. 自动**结构分析**：识别字段映射（messages/prompt/expected/context/tools/image 等 7 类通用字段）、条目数、长度分布、场景推断
3. 展示分析结果 → **你确认映射**
4. 生成**转换副本**（自动标注长度档位），纳入可选数据集

字段识别范围与样例见 `templates/README.md`（附 JSONL/JSON/CSV 三种标准模板）。

## 7. 无头模式配置文件格式

```json
{
  "targets": [
    {"id": "t1", "vendor": "huawei", "style": "anthropic",
     "base": "https://api-ap-southeast-1.modelarts-maas.com/anthropic",
     "key": "YOUR_KEY", "model": "your-model", "label": "显示名"}
  ],
  "scenarios": ["agent"],
  "reps": 2, "matrix_reps": 2, "include_matrix": true,
  "perf_on": true, "perf_runs": 10,
  "tiers_out": ["mixed"],
  "concurrency": {"n": 10, "c": 5},
  "language": "zh", "frugal": false, "datasets": {}
}
```

- `scenarios` 决定用例集；`style` 可省略（自动推断）
- `scenario_tiers` 档位与具体数字：输入 short(<0.5k tok) / medium(0.5k–2k) /
  long(2k–8k) / ultra(8k+) / mixed；输出（max_tokens 预算，对应引擎
  OUT_MAX_TOKENS）short(≤256) / medium(≤512) / long(≤1.5k) / ultra(≤2k) / mixed
- `concurrency` 省略或 `null` = 不做并发探测（默认）
- `perf_on: false` = 跳过性能测试

## 8. 输出

每次运行生成 `results/<时间戳>/`：

- `report.html` —— 双语 HTML 报告（右上角按钮切换中/英）：
  - 结论卡：场景通过率、静默缺陷数、强制 tool_choice 判定、TPS/TTFT
  - 功能用例矩阵（四态着色；分组用中性名称：功能用例 / 工具调用专项 /
    扩展检测项——对外报告不出现基准品牌名）
  - 强制 tool_choice 矩阵（每格可展开完整请求/响应）、性能表
  - **用例详情区：全部用例（含 PASS）的完整 HTTP 请求/响应**；
    流式用例记录 SSE 事件流（截断至前 300 行）；非 PASS 默认展开。
    引擎侧由 agentic.py 的记录器（rec_start/rec_stop）在每用例内采集
    每次请求/响应；性能测试不记录
  - 客户端建议：预算预留（思考 token 计入 max_tokens）、静默缺陷自检、限流重试
- `<target>.json` —— 每目标原始数据（完整请求/响应，可复查取证）
- `run.json` —— 汇总（含实际使用的数据集与版本，保证可复现）

## 9. 隐私与安全

- **API Key 不落盘**：仅内存使用，报告中脱敏显示（`sk-***abcd`）
- 数据集下载只访问 HuggingFace / hf-mirror 公开端点
- 测试请求内容为内置 prompt 或你选择的数据集条目

## 10. 目录结构

```
maas_tool/
├── maas_test.py      # 入口（向导/无头/安装）
├── vendors.py        # 厂商预设
├── scenarios.py      # 场景→用例映射
├── agentic.py        # agentic 用例（9）
├── extra_cases.py    # 新增检测项（10）+ 强制矩阵
├── suite_bridge.py   # 复用核心套件（随包分发时把 test_suite.py 复制为 suite.py）
├── datasets.py       # 数据集管理
├── report.py         # 双语报告
├── templates/        # 自定义数据集样例模板
├── data/              # 数据集（安装时生成）
└── results/           # 测试结果（运行时生成）
```

## 11. 已知注意事项

- **思考预算陷阱**：三家厂商（实测）均把 thinking token 计入 max_tokens，小预算会被思考耗尽（`stop_reason=max_tokens`、正文为空）——依赖思考型输出时预留足够预算
- **静默缺陷自检**：强制 tool_choice 与 json_schema 可能被接入层静默丢弃（200 但不生效），依赖这两项的客户端必须校验响应内容，不能信任 HTTP 状态码
- **限流**：429 可能携带 Retry-After（华为实测 4 req/s），客户端应实现指数退避
- 官方 API 对伪造的 tool id 校验严格（400），个别用例在其上按 FAIL 报告属厂商严格性，证据中有完整响应可判别
