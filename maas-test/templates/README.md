# 自定义数据集样例模板 / Custom dataset sample templates

工具支持三种格式（导入时会先做结构分析，确认字段映射后再生成转换副本，**不会修改你的原文件**）：

| 文件 | 格式 | 适用场景 |
|---|---|---|
| `template_chatbot.jsonl` | JSONL（每行一个 JSON 对象） | 多轮对话 / chatbot |
| `template_rag.json` | JSON（`{"data": [...]}` 或顶层数组） | RAG / 长文问答 |
| `template_extraction.csv` | CSV（首行为表头） | 结构化抽取 |

## 可识别的通用字段 / Recognized generic fields

| 用途 | 可识别字段名（任一） |
|---|---|
| 多轮对话 | `messages` / `turns` / `conversation` / `history` / `dialog` |
| 单条提问 | `prompt` / `question` / `input` / `query` / `instruction` |
| 期望输出 | `expected` / `answer` / `reference` / `expected_output` / `output` |
| 上下文（RAG） | `context` / `passage` / `document` / `background` |
| 工具定义（agent） | `tools` / `functions` / `tool_definitions` |
| 图片引用 | `image` / `image_url` / `image_path` |
| 场景标签 | `category` / `scene` / `scenario` / `task` / `label` |

## 长度档位 / Length tiers

- `short`：< 500 token
- `medium`：500 – 2k
- `long`：2k – 8k
- `ultra`：8k+（RAG 场景）
- `mixed`：按比例混合采样

`tier` 字段可不填——导入时工具会自动按文本长度估算并标注。

## 导入流程 / Import flow

1. `python maas_test.py` → 向导第 4 步输入文件路径
2. 工具做**结构分析**：识别字段映射、统计条目数与长度分布、推断场景
3. 展示分析结果，**你确认映射**后生成转换副本（原文件不动）
4. 转换副本自动标注长度档位，纳入可选数据集
