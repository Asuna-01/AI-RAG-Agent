# -*- coding: utf-8 -*-
"""RAG / Agent 评测脚本。

在项目根目录运行：

    python -m eval.run_eval --mode dry-run      # 只校验数据集结构，不调用任何 API
    python -m eval.run_eval --mode retrieval    # 只测检索命中率（只需 embedding，快）
    python -m eval.run_eval --mode agent        # 端到端（需要 chat 模型，慢）
    python -m eval.run_eval --mode all          # 全量：检索 + 端到端

可选参数：
    --limit N          只跑前 N 条（调试用）
    --threshold 0.6    答案关键词覆盖率阈值
    --verbose          打印被测 Agent 的日志与提示词（默认静默）

指标定义：
    1. 检索命中率（hit@k）  期望来源文件出现在 Top-K 检索结果中
    2. 答案准确率           答案中命中预期关键词的比例 ≥ threshold
    3. 工具调用成功率       期望工具全部被调用，且过程中无工具报错
    4. 拒答正确率           超范围问题出现拒答措辞，且未误触报告类工具

结果写入 eval/reports/（.md 可直接贴到 README）。
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "eval" / "dataset.jsonl"
REPORT_DIR = ROOT / "eval" / "reports"

# Windows 控制台默认 GBK，遇到无法编码的字符会抛 UnicodeEncodeError，这里统一做兜底
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

# 报告场景会出现的工具（用于判断超范围问题是否误触）
REPORT_TOOLS = {"get_user_id", "get_current_month", "fetch_external_data", "fill_context_for_report"}
REFUSAL_MARKERS = ("不知道", "无法", "不能", "抱歉", "超出", "不涉及", "没有相关",
                   "建议咨询", "不在", "未提供", "并不清楚", "无法提供")

REQUIRED_FIELDS = ("id", "category", "question", "check")


# ---------------------------------------------------------------- 数据与工具
def load_dataset(path=DATASET):
    if not path.exists():
        raise SystemExit(f"找不到数据集：{path}")
    cases, seen = [], set()
    with path.open(encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"dataset.jsonl 第 {lineno} 行不是合法 JSON：{e}")
            for field in REQUIRED_FIELDS:
                if field not in case:
                    raise SystemExit(f"第 {lineno} 行缺少字段 {field}")
            if case["id"] in seen:
                raise SystemExit(f"第 {lineno} 行 id 重复：{case['id']}")
            seen.add(case["id"])
            case.setdefault("expected_source", None)
            case.setdefault("expected_keywords", [])
            case.setdefault("expected_tools", [])
            cases.append(case)
    return cases


def check_env():
    if not os.environ.get("DASHSCOPE_API_KEY"):
        raise SystemExit(
            "未检测到环境变量 DASHSCOPE_API_KEY。\n"
            "请先在本窗口执行：$env:DASHSCOPE_API_KEY=\"sk-...\"（PowerShell）"
        )


def quiet(verbose):
    """屏蔽被测 Agent 的提示词打印与 INFO 日志，避免刷屏。"""
    if verbose:
        return contextlib.nullcontext()
    import logging
    logging.getLogger("agent").setLevel(logging.WARNING)
    return contextlib.redirect_stdout(io.StringIO())


# ---------------------------------------------------------------- 检索评测
def run_retrieval(cases):
    from rag.vector_store import VectorStoreService

    retriever = VectorStoreService().get_retriever()
    results = {}
    todo = [c for c in cases if c.get("expected_source")]
    for idx, case in enumerate(todo, 1):
        t0 = time.time()
        try:
            docs = retriever.invoke(case["question"])
            got = [os.path.basename(d.metadata.get("source", "")) for d in docs]
            hit = case["expected_source"] in got
        except Exception as e:                                    # 单条失败不影响整体
            got, hit = [f"ERROR: {type(e).__name__}: {e}"], False
        results[case["id"]] = {"retrieval_hit": hit, "retrieved": got,
                               "cost": round(time.time() - t0, 2)}
        print(f"[retrieval {idx}/{len(todo)}] {case['id']} "
              f"{'OK' if hit else 'FAIL'} {results[case['id']]['cost']}s")
    return results


# ---------------------------------------------------------------- 端到端评测
def _extract(msgs):
    """从 Agent 最终状态里取出：回答文本、调用过的工具、报错的工具。"""
    calls, errors, answer = [], [], ""
    for m in msgs:
        for tc in (getattr(m, "tool_calls", None) or []):
            name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
            if name:
                calls.append(name)
        if getattr(m, "type", "") == "tool" and getattr(m, "status", "") == "error":
            errors.append(getattr(m, "name", "unknown"))
    for m in reversed(msgs):
        if getattr(m, "type", "") == "ai" and getattr(m, "content", ""):
            answer = m.content if isinstance(m.content, str) else json.dumps(m.content, ensure_ascii=False)
            break
    return answer, calls, errors


def _run_once(agent, question, verbose):
    last = None
    with quiet(verbose):
        for chunk in agent.agent.stream(
            {"messages": [{"role": "user", "content": question}]},
            stream_mode="values",
            context={"report": False},
        ):
            last = chunk
    return (last or {}).get("messages", [])


def score_case(case, answer, calls, errors, error, threshold):
    kw = case.get("expected_keywords") or []
    matched = [k for k in kw if k and k in answer]
    coverage = round(len(matched) / len(kw), 3) if kw else None

    expected_tools = case.get("expected_tools") or []
    missing_tools = [t for t in expected_tools if t not in calls]
    tools_pass = (not missing_tools) and (not errors)

    check = case.get("check", "answer")
    if check == "answer":
        answer_pass = bool(kw) and (coverage or 0) >= threshold
    elif check == "tools":
        answer_pass = None                      # 报告类无法自动校验内容，只看工具链
    elif check == "refusal":
        used_report = any(t in REPORT_TOOLS for t in calls)
        answer_pass = any(mk in answer for mk in REFUSAL_MARKERS) and not used_report
    else:
        answer_pass = None

    passed = bool(error is None and tools_pass and answer_pass is not False
                  and (answer_pass is not None or check == "tools"))

    return {
        "id": case["id"], "category": case["category"], "check": check,
        "question": case["question"], "answer": answer[:500],
        "calls": calls, "tool_errors": errors, "error": error,
        "matched_keywords": matched, "coverage": coverage,
        "missing_tools": missing_tools,
        "tools_pass": tools_pass, "answer_pass": answer_pass, "pass": passed,
    }


def run_agent(cases, threshold, limit, verbose):
    check_env()
    from agent.react_agent import ReactAgent

    agent = ReactAgent()
    todo = cases[:limit] if limit else cases
    results = []
    for idx, case in enumerate(todo, 1):
        t0 = time.time()
        answer, calls, errors, error = "", [], [], None
        try:
            msgs = _run_once(agent, case["question"], verbose)
            answer, calls, errors = _extract(msgs)
        except Exception as e:                                    # 崩溃也要留记录
            error = f"{type(e).__name__}: {e}"
        row = score_case(case, answer, calls, errors, error, threshold)
        row["cost"] = round(time.time() - t0, 2)
        results.append(row)
        flag = "OK  " if row["pass"] else "FAIL"
        print(f"[agent {idx}/{len(todo)}] {case['id']} {flag} "
              f"工具={len(calls)} 耗时={row['cost']}s")
    return results


# ---------------------------------------------------------------- 汇总与报告
def summarize(cases, retrieval, agent_rows):
    by_id = {r["id"]: r for r in agent_rows}
    rows = []
    for c in cases:
        r = by_id.get(c["id"], {})
        ret = retrieval.get(c["id"], {})
        rows.append({
            "id": c["id"], "category": c["category"], "check": c.get("check"),
            "retrieval_hit": ret.get("retrieval_hit"),
            "answer_pass": r.get("answer_pass"),
            "tools_pass": r.get("tools_pass"),
            "pass": r.get("pass"),
            "problem": _problem_text(c, r),
        })

    def rate(items):
        items = list(items)
        return (sum(1 for x in items if x), len(items))

    categories = sorted({c["category"] for c in cases},
                        key=[c["category"] for c in cases].index)
    summary = {"categories": [], "total": len(cases)}
    for cat in categories:
        sub = [r for r in rows if r["category"] == cat]
        hit_ok, hit_n = rate(r["retrieval_hit"] for r in sub if r["retrieval_hit"] is not None)
        ans_ok, ans_n = rate(r["answer_pass"] for r in sub if r["answer_pass"] is not None)
        tool_ok, tool_n = rate(r["tools_pass"] for r in sub if r["tools_pass"] is not None)
        pass_ok, pass_n = rate(r["pass"] for r in sub if r["pass"] is not None)
        summary["categories"].append({
            "category": cat, "n": len(sub),
            "retrieval": f"{hit_ok}/{hit_n}" if hit_n else "-",
            "answer": f"{ans_ok}/{ans_n}" if ans_n else "-",
            "tools": f"{tool_ok}/{tool_n}" if tool_n else "-",
            "pass": f"{pass_ok}/{pass_n}" if pass_n else "-",
        })
    return summary, rows


def _problem_text(case, row):
    if not row:
        return "未执行端到端评测"
    if row.get("error"):
        return f"运行异常：{row['error']}"
    problems = []
    if row.get("missing_tools"):
        problems.append("未调用：" + "、".join(row["missing_tools"]))
    if row.get("tool_errors"):
        problems.append("工具报错：" + "、".join(row["tool_errors"]))
    if row.get("answer_pass") is False:
        if case.get("check") == "refusal":
            problems.append("未拒答（可能答非所问或越界）")
        else:
            problems.append(f"关键词覆盖 {row.get('coverage')}，命中 {row.get('matched_keywords')}")
    return "；".join(problems) or "通过"


def write_report(cases, summary, rows, mode, threshold, elapsed, retrieval):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    lines = [f"# 评测结果（{datetime.now():%Y-%m-%d %H:%M}）", ""]
    lines.append(f"- 模式：`{mode}`　阈值：关键词覆盖 ≥{threshold}")
    lines.append(f"- 样本：{len(cases)} 条；耗时：{elapsed:.0f} 秒")
    lines.append("")
    lines.append("## 总览")
    lines.append("")
    lines.append("| 类别 | 样本 | 检索命中 | 答案通过 | 工具通过 | 综合通过 |")
    lines.append("|---|---|---|---|---|---|")
    for c in summary["categories"]:
        lines.append(f"| {c['category']} | {c['n']} | {c['retrieval']} | {c['answer']} | {c['tools']} | {c['pass']} |")
    lines.append("")
    failed = [r for r in rows if r["pass"] is False]
    if failed:
        lines.append("## 失败用例")
        lines.append("")
        for r in failed:
            lines.append(f"- `{r['id']}`（{r['category']}）{r['problem']}")
        lines.append("")
    elif any(r["pass"] is not None for r in rows):
        lines.append("端到端用例全部通过。")
        lines.append("")
    else:
        lines.append("本次仅执行检索评测，未做端到端通过/失败判定。")
        lines.append("")

    misses = [r for r in rows if r["retrieval_hit"] is False]
    if misses:
        lines.append("## 检索未命中")
        lines.append("")
        for r in misses:
            got = (retrieval.get(r["id"]) or {}).get("retrieved") or []
            lines.append(f"- `{r['id']}`（{r['category']}）期望命中但未命中，实际 Top-K："
                         f"{'、'.join(got) if got else '空'}")
        lines.append("")
    md = "\n".join(lines)
    (REPORT_DIR / f"eval_{ts}.md").write_text(md, encoding="utf-8")
    (REPORT_DIR / f"eval_{ts}.json").write_text(
        json.dumps({"summary": summary, "rows": rows, "retrieval": retrieval},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    return md, REPORT_DIR / f"eval_{ts}.md"


# ---------------------------------------------------------------- 入口
def main():
    parser = argparse.ArgumentParser(description="RAG/Agent 评测")
    parser.add_argument("--mode", default="dry-run",
                        choices=["dry-run", "retrieval", "agent", "all"])
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条")
    parser.add_argument("--threshold", type=float, default=0.6, help="关键词覆盖阈值")
    parser.add_argument("--verbose", action="store_true", help="显示 Agent 日志与提示词")
    args = parser.parse_args()

    cases = load_dataset()
    if args.limit:
        cases = cases[:args.limit]

    if args.mode == "dry-run":
        from collections import Counter
        print(f"数据集校验通过：共 {len(cases)} 条")
        for cat, n in Counter(c["category"] for c in cases).items():
            print(f"  - {cat}: {n} 条")
        print("\n检查项：id 唯一、必填字段齐全、JSON 合法。未调用任何 API。")
        return 0

    check_env()
    t0 = time.time()
    retrieval = {}
    if args.mode in ("retrieval", "all"):
        retrieval = run_retrieval(cases)
    agent_rows = []
    if args.mode in ("agent", "all"):
        agent_rows = run_agent(cases, args.threshold, args.limit, args.verbose)

    summary, rows = summarize(cases, retrieval, agent_rows)
    elapsed = time.time() - t0
    md, path = write_report(cases, summary, rows, args.mode, args.threshold, elapsed, retrieval)
    print("\n" + "=" * 60)
    print(md)
    print("=" * 60)
    print(f"报告已写入：{path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
