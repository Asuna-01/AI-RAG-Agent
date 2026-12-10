# 评测集说明

30 条评测样本，覆盖 5 类场景，用于量化检索与 Agent 的表现。

## 目录

```
eval/
├── dataset.jsonl      # 评测数据（30 条，一行一个 JSON）
├── run_eval.py        # 评测脚本
└── reports/           # 运行结果（.md 可直接贴进 README，.json 为原始明细）
```

## 用法

在**项目根目录**执行（需已设置 `DASHSCOPE_API_KEY`）：

```bash
python -m eval.run_eval --mode dry-run      # 只校验数据集，不调 API
python -m eval.run_eval --mode retrieval    # 只测检索命中率（快）
python -m eval.run_eval --mode agent        # 端到端（慢，5–15 分钟）
python -m eval.run_eval --mode all          # 全量
```

调试用 `--limit 5` 只跑前 5 条；`--verbose` 可看到 Agent 的提示词与日志。

## 数据格式

```json
{
  "id": "A01",
  "category": "故障排查",
  "question": "机器人开机没有任何反应，指示灯也不亮，怎么办？",
  "check": "answer",
  "expected_source": "故障排除.txt",
  "expected_keywords": ["电源", "电池", "主板"],
  "expected_tools": ["rag_summarize"]
}
```

| 字段 | 含义 |
|---|---|
| `check` | `answer` 校验答案关键词；`tools` 只校验工具链（报告类）；`refusal` 校验是否拒答（超范围） |
| `expected_source` | 期望被检索到的来源文件（用于算 hit@k） |
| `expected_keywords` | 答案中应出现的词；覆盖率 ≥ 阈值（默认 0.6）算通过 |
| `expected_tools` | 期望被调用的工具；全部命中且无报错才算通过 |

## 指标

| 指标 | 定义 |
|---|---|
| 检索命中率 | 期望来源文件出现在 Top-K 检索结果中的比例 |
| 答案准确率 | 关键词覆盖率 ≥ 阈值 的比例 |
| 工具调用成功率 | 期望工具全部被调用且无工具报错 的比例 |
| 拒答正确率 | 超范围问题出现拒答措辞、且未误触报告类工具 |

## 局限性（写报告时要说明）

- 关键词匹配是**规则判定**，不等于语义正确；同义表达（如"密封胶圈" vs "密封圈"）可能误判。
- 报告类样本依赖随机 `user_id` / `month`，只校验工具链完整性，不校验报告内容。
- 拒答类用措辞匹配，无法覆盖"一本正经地胡说"的情况，失败用例需人工复核。
- 样本量 30 条，用于趋势判断和回归验证，不构成统计意义上的准确率。
