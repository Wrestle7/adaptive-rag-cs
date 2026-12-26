# 20 · OpenAI 兼容模型（Qwen）全量实测与退货流程

本文记录使用 OpenAI 兼容接口接入自部署 `Qwen3.5-122B-A10B` 模型、结合本地 BGE 向量检索与 Cross-Encoder 重排序完成全量评测及五轮端到端退货流程的实测结果。

## 实测配置

| 部分 | 配置与实现 |
|---|---|
| 配置读取 | `Settings` 支持 `DEEPSEEK_*` 与通用别名 `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` |
| 生成与裁判 | `Qwen3.5-122B-A10B`（`LLM_ENABLE_THINKING=false`） |
| 向量检索 | `BAAI/bge-small-zh-v1.5`（512 维，本地加载） |
| 重排序 | `BAAI/bge-reranker-base`（本地加载） |
| 持久化 | SQLite + 内存向量索引，使用项目内置演示数据 `u_demo` / `ORD10002` |

示例环境变量：

```dotenv
LLM_API_KEY=your-api-key
LLM_BASE_URL=https://your-openai-compatible-endpoint/v1
LLM_MODEL=Qwen3.5-122B-A10B
LLM_ENABLE_THINKING=false
CROSS_ENCODER_MODEL=BAAI/bge-reranker-base
```

> 说明：关闭思考模式（`LLM_ENABLE_THINKING=false`）会在请求体中传入 `chat_template_kwargs.enable_thinking=false`，避免思考模型在结构化 JSON 节点消耗额外思考 Token 或输出空正文。

## 全量评测结果

本次运行覆盖仓库内置的 100 条意图数据、65 条检索与生成数据、16 条端到端数据（均调用 `eval/runner.py` 原始数据与评分函数）。原始 JSON 报告由 `eval/runner.py` 输出至被 `.gitignore` 忽略的 `eval/reports/` 目录，可通过文末命令复现。

### 1. 100 条意图分类

| 方法 | 正确条数 | 准确率 |
|---|---:|---:|
| 关键词规则 | 50/100 | 50% |
| 仅规则修正层 | 100/100 | 100% |
| 提示模板 v1 | 89/100 | 89% |
| 提示模板 v2 | 91/100 | 91% |
| 提示模板 v3 + 规则修正 | 100/100 | 100% |

### 2. 65 条知识检索（39 篇政策文档）

| 检索方法 | Precision@1 | Recall@3 | MRR |
|---|---:|---:|---:|
| BM25 | 80.00% | 90.00% | 0.8556 |
| BGE 向量检索 | 81.54% | 94.62% | 0.8821 |
| BM25 + BGE + RRF | 83.08% | 94.62% | 0.8923 |
| 混合检索 + Cross-Encoder | 89.23% | 96.15% | 0.9321 |

Precision@1 检查首条文档相关性，Recall@3 检查前三篇文档对相关文档的覆盖率，MRR 按首条相关文档排名计分。

### 3. 65 条生成忠实度与幻觉率

使用同一模型生成回答并执行忠实度检查（`supported=false` 计入幻觉率）：

| 方法 | Faithfulness | 幻觉率 | 答案关键词命中率 |
|---|---:|---:|---:|
| 无检索 | 23.08%（15/65） | 76.92%（50/65） | 40.00%（26/65） |
| RAG | 95.38%（62/65） | 4.62%（3/65） | 87.69%（57/65） |
| RAG + 自纠错 | 98.46%（64/65） | 1.54%（1/65） | 87.69%（57/65） |

无检索与 RAG + 自纠错对比，幻觉率相对下降 `(50 - 1) / 50 = 98%`。

### 4. 16 条端到端测试

| 指标 | 结果 |
|---|---|
| 应当拒答的问题 | 3/3 正确拒答 |
| 全部问题的拒答标记 | 15/16 符合预期 |
| 答案关键词命中 | 9/11（81.82%） |
| 工具路径指标 | 100% |
| P50 / P95 延迟 | 4.892 s / 7.291 s |
| 最慢请求 | `e02`（12.182 s） |

两处未命中分析：

- `e09`（“NEW10 和包邮券能一起用吗”）：回答为“可以一起使用”，测试断言关键词为“叠加”，属于表述同义差异。
- `e13`（“转人工”）：意图已识别为 `human_handoff`，但复杂度路由在 [adaptive.py](../app/retrieval/adaptive.py) 中落入 `refuse`，返回了超出客服范围答复，属于待修复的业务路由问题。

## 端到端完整案例：定制马克杯破损退货

使用内置演示用户 `u_demo` 与订单 `ORD10002`（定制马克杯，已签收 12 天），通过 FastAPI `/api/v1/chat/stream` 完成五轮对话：

1. **政策咨询**：提问“定制马克杯签收 12 天，现在发现杯子破损，可以退货吗？运费由谁承担？”
   - 路由至 `multi`，Self-RAG 融合检索命中 `return_policy`（质量问题、定制商品）与 `pickup_return`（费用），通过忠实度校验后答复：质量问题可在签收 15 日内凭凭证申请退货，审核通过后由平台承担运费（耗时 8.27 s）。
2. **订单核查**：提问“请查询订单 ORD10002 的商品是否定制，以及签收时间。”
   - 路由至 `agent`，调用订单查询工具核对归属权与数据库记录并返回商品属性及签收时间（耗时 6.02 s）。
3. **提交退货申请（触发 HITL 确认）**：提问“请为订单 ORD10002 提交退货申请，原因是杯子破损。”
   - 匹配退货 Skill，规划器选定 `create_return_request(order_id="ORD10002", reason="杯子破损")`；由于属于写操作，先生成 `pending_action` 并要求确认，此时数据库退货单数为 `0`（耗时 5.46 s）。
4. **确认提交**：携带 `confirm_action_id` 确认提交。
   - `ChatService` 校验操作标识归属与有效期，执行器通过权限检查后写入退货申请与审计日志，返回退货单号与 `requested` 状态（耗时 7.37 s）。
5. **重复确认幂等验证**：再次提交同一个 `confirm_action_id`。
   - 执行器命中幂等记录，直接返回同一退货单号，不重复写库（耗时 2.71 s）。

| 数据库核对项 | 实测结果 |
|---|---:|
| 确认前退货单数量 | 0 |
| 首次确认后退货单数量 | 1 |
| 重复确认后退货单数量 | 1 |
| `create_return` 审计记录 | 1 |
| 五轮会话持久化消息数 | 10 |

## 复现方式与关键代码

配置好 `.env`（设置 `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` 及按需设置 `LLM_ENABLE_THINKING=false`）后，在仓库根目录运行：

```bash
python -m eval.runner --task all --llm
```

结果 JSON 将写入 `eval/reports/` 目录。相关代码位置：

| 模块 | 文件 |
|---|---|
| 配置读取与别名 | [settings.py](../app/config/settings.py) |
| 模型请求参数（含 `enable_thinking`） | [deepseek.py](../app/providers/deepseek.py) |
| 流式接口与会话确认 | [chat.py](../app/api/routes/chat.py) · [chat_service.py](../app/services/chat_service.py) |
| 状态图与路由 | [graph.py](../app/agents/graph.py) · [adaptive.py](../app/retrieval/adaptive.py) |
| 多轮检索与工具执行 | [self_rag.py](../app/retrieval/self_rag.py) · [planner.py](../app/agents/nodes/planner.py) · [executor.py](../app/agents/nodes/executor.py) |
| 评测入口 | [runner.py](../eval/runner.py) |
