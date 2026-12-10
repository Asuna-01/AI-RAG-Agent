# 智扫通机器人智能客服（ReAct Agent + RAG）

扫地 / 扫拖一体机器人领域的智能客服 Demo：基于 LangChain 1.x `create_agent` 构建的 ReAct 智能体，结合 RAG 知识库与多工具调用，支持「专业知识问答」与「个性化使用报告」两类场景。

## 功能特性

- **知识问答（RAG）**：基于 1500+ 条业务文档（常见问答、故障排除、维护保养、选购指南）检索生成，回答有参考资料依据
- **多工具调用**：RAG 检索、天气查询、用户定位、用户 ID、当前月份、外部使用记录查询，共 7 个工具
- **个性化使用报告**：按「取用户 → 取月份 → 注入上下文 → 查外部数据」固定流程编排，动态切换提示词生成报告
- **多轮对话**：保留最近 6 轮对话上下文，支持追问
- **可观测**：中间件记录每次工具调用参数与模型调用日志（落盘 `logs/`）
- **知识库增量入库**：按文件 MD5 去重，重复文档不会二次写入向量库

## 技术栈

| 层 | 技术 |
|---|---|
| Agent 框架 | LangChain 1.x（`create_agent` + middleware） |
| 对话模型 | 通义千问 qwen4-max（OpenAI 兼容接口） |
| Embedding | 阿里云百炼 text-embedding-v4 |
| 向量库 | Chroma（本地持久化） |
| 前端 | Streamlit（流式输出） |

## 快速开始

1. **环境**：Python 3.11，安装依赖：

   ```bash
   pip install -r requirements.txt
   ```

2. **配置模型 API Key**（阿里云百炼控制台申请，存为环境变量 `DASHSCOPE_API_KEY`）：

   - PowerShell：`$env:DASHSCOPE_API_KEY="sk-xxxx"`
   - 或写入系统环境变量后重启终端

3. **知识库入库**（首次运行或 `data/` 新增文档后执行；按 MD5 增量入库，重复文件自动跳过）：

   ```bash
   python -m rag.vector_store
   ```

4. **启动**：

   ```bash
   streamlit run app.py
   ```

   浏览器打开后可直接提问，例如：

   - 「机器人找不到充电座怎么办？」（知识问答）
   - 「梅雨季空气湿度高，会影响拖地吗？」（知识 + 天气工具）
   - 「给我生成我的使用报告」（多步工具链报告）

## 目录结构

```
.
├── app.py                    # Streamlit 入口（流式聊天 UI）
├── agent/
│   ├── react_agent.py        # ReAct Agent：create_agent + 7 工具 + 3 中间件
│   └── tools/
│       ├── agent_tools.py    # 工具定义（RAG 检索 / 天气 / 用户 / 外部数据）
│       └── middleware.py     # 工具监控 / 模型日志 / 动态提示词切换
├── rag/
│   ├── rag_service.py        # 检索 → 模板组装 → 生成（LCEL 链）
│   └── vector_store.py       # 文档加载 / MD5 去重 / 切分 / 向量入库
├── model/
│   └── factory.py            # 模型与 embedding 工厂（通义千问）
├── config/                   # YAML 配置（模型 / 向量库 / 提示词路径 / Agent）
├── prompts/                  # 提示词模板（主流程 / RAG 总结 / 报告）
├── utils/                    # 配置加载 / 文件处理 / 日志 / 路径
├── eval/                     # 30 条评测集 + 评测脚本（run_eval.py）
├── data/                     # 知识库文档 + 模拟用户使用记录（external/records.csv）
└── chroma_db/                # Chroma 持久化数据（运行生成，已 gitignore）
```

## 核心设计

- **ReAct 循环**：系统提示词约束「思考→行动→观察→再思考」，超过 5 次工具调用仍未得到足够信息则回复"我不知道"
- **中间件**（`agent/tools/middleware.py`）：
  - `wrap_tool_call`：监控每次工具调用（工具名、参数、成败）
  - `before_model`：记录每次模型调用前的消息规模
  - `dynamic_prompt`：按 `runtime.context` 状态动态切换提示词（普通问答 / 报告生成）
- **报告场景编排**：`fill_context_for_report` 工具触发运行时状态注入，后续模型调用自动切换报告提示词，保证「取 ID → 取月份 → 查数据」链路可追溯
- **RAG 链路**：TXT/PDF 加载 → 中英文标点切分（chunk 200 / overlap 20）→ embedding → Chroma 持久化 → TopK=3 检索 → 模板组装 → 生成

## 评测

内置 30 条评测样本（`eval/dataset.jsonl`），覆盖 5 类场景：

| 类别 | 样本 | 校验点 |
|---|---|---|
| 故障排查 | 8 | 答案关键词命中 + 检索来源 |
| 维护保养 | 6 | 答案关键词命中 + 检索来源 |
| 选购与使用 | 6 | 答案关键词命中 + 检索来源 |
| 报告生成 | 5 | 工具链完整性（取用户 → 取月份 → 查数据） |
| 超范围拒答 | 5 | 是否拒答、不误触报告工具 |

```bash
python -m eval.run_eval --mode dry-run    # 只校验数据集，不调 API
python -m eval.run_eval --mode retrieval  # 检索命中率 hit@3（快）
python -m eval.run_eval --mode all        # 全量：检索 + 端到端
```

指标：检索命中率 hit@k、答案准确率（关键词覆盖 ≥60%）、工具调用成功率、拒答正确率。
结果写入 `eval/reports/`，生成的 `.md` 可直接贴到本节。

详见 [eval/README.md](eval/README.md)。

## 已知局限

- 天气、定位、用户 ID、月份等工具为 **mock 数据**，真实场景需替换为业务 API / 数据库
- 检索为纯向量 TopK，未做混合检索与重排（优化效果可用上方评测集量化对比）
- 外部使用记录以 CSV 模拟，未接关系型数据库
- 单机运行，未做容器化部署

## Roadmap

- [x] 30 条评测集与评测脚本（`eval/run_eval.py`）
- [ ] 扩充至 60 条并接入 CI（每次提交自动跑检索评测）
- [ ] Agent 封装为 FastAPI 接口（流式 `/chat`，依赖已安装）
- [ ] 前端回显引用来源（文件名级溯源）
- [ ] 工具调用失败兜底与重试
- [ ] Docker 部署
