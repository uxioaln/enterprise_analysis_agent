# -*- coding: utf-8 -*-
"""
工具路由评测脚本：测量 select_tool 意图识别的工具选择准确率（渐进式披露的配套指标）。

用途：补齐"渐进式披露"设计点的评测证据——select_tool 仅凭工具菜单（名称+简要描述）
选择工具，本脚本对评测集逐题复刻该调用并比对人工标注的 expected_tool：

  1. 调用路径与 /chat 服务链路完全同源：复用 app.agent 的 TOOL_REGISTRY /
     ToolCatalog / get_tool_index_prompt_section（与 select_tool 节点同一份菜单提示），
     经 APIProcessor(dashscope) 的 send_message(model="qwen-plus") 发出，
     JSON 解析同样走 prompt 约束 + json_repair（与 _chat_json 一致）；
  2. 评测集每题带 expected_tool 字段（data/eval/eval_dataset.json，人工标注）：
       get_financial_data        精确财务指标/数值定位题
       search_knowledge_base     开放式文档检索题（风险/原因/人名等非财务指标事实）
       compare_companies         跨公司同指标对比题（id 31-36 为本轮新增题型）
       calculator                操作数已在问题文本中的确定性计算题（id 37-41）
       table_query               表格分项/明细题（id 42-44）
  3. 每题重复 rounds 轮（路由模型 temperature=0.1 存在抖动，与 RAGAS 判官同口径
     取多轮），按题取多数票后统计准确率，输出分工具召回与混淆对，供逐题 bad case 分析。

流程：
    python scripts/eval/eval_tool_routing.py                # 全量 44 题 x 3 轮
    python scripts/eval/eval_tool_routing.py --limit 5     # 冒烟
    python scripts/eval/eval_tool_routing.py --rounds 1    # 单轮快速验证
    python scripts/eval/eval_tool_routing.py --ids 31,32    # 只跑指定题目

输出：data/eval/tool_routing_report.json 与控制台汇总表。

依赖：项目运行环境（需 .env 配置 AGICTO_API_KEY；无需拉起 API 服务与索引）。
"""

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from json_repair import repair_json

# 定位项目根目录并加入 sys.path，保证 import app.* / src.* 生效
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.agent import TOOL_REGISTRY, ToolCatalog, get_tool_index_prompt_section  # noqa: E402
from src.api_requests import APIProcessor  # noqa: E402

# 数据与输出路径（与 eval_recall.py 保持一致）
EVAL_DIR = PROJECT_ROOT / "data" / "eval"
DATASET_PATH = EVAL_DIR / "eval_dataset.json"
REPORT_PATH = EVAL_DIR / "tool_routing_report.json"

# 路由模型与 provider：与 app/agent.py 的 ToolAgent(processor, model="qwen-plus")
# 及 RunConfig.api_provider 默认值保持一致（select_tool 不显式传 temperature，
# BaseDashscopeProcessor 默认 0.1，此处同样不传）
DEFAULT_MODEL = "qwen-plus"
DEFAULT_PROVIDER = "dashscope"

VALID_TOOLS = ("search_knowledge_base", "get_financial_data", "compare_companies",
               "calculator", "table_query")


# --------------------------------------------------------------------------- #
# 数据加载
# --------------------------------------------------------------------------- #

def _load_dataset(limit: int, ids: list[int] | None) -> list[dict]:
    """读取评测集并过滤，要求每题带 expected_tool 标注。"""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"评测集不存在: {DATASET_PATH}")
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)
    if ids:
        records = [r for r in records if r.get("id") in ids]
    if limit and len(records) > limit:
        records = records[:limit]
    missing = [r["id"] for r in records if "expected_tool" not in r]
    if missing:
        raise ValueError(
            f"以下题目缺少 expected_tool 标注: {missing}\n"
            f"路由评测依赖该字段，请先补齐 eval_dataset.json。"
        )
    print(f"[routing] 评测集共 {len(records)} 题（来源: {DATASET_PATH}）")
    return records


# --------------------------------------------------------------------------- #
# select_tool 复刻：与 app/agent.py 的 _chat_json + select_tool 同一调用形态
# --------------------------------------------------------------------------- #

def _chat_json(llm, model: str, system_content: str, human_content: str) -> dict:
    """prompt 约束 + json_repair 解析，与 agent 内部 _chat_json 逻辑一致。"""
    text = llm.send_message(
        model=model, system_content=system_content, human_content=human_content)
    if isinstance(text, dict):
        return text
    return json.loads(repair_json(text, return_objects=True))


def route_question(llm, model: str, system: str, question: str) -> str | None:
    """对单题执行一次工具路由，返回模型选择的工具名（解析失败返回 None）。"""
    data = _chat_json(llm, model, system, f'用户问题："{question}"')
    tool = data.get("tool") if isinstance(data, dict) else None
    return tool


# --------------------------------------------------------------------------- #
# 评测主流程
# --------------------------------------------------------------------------- #

def run_eval(records: list[dict], model: str, provider: str, rounds: int) -> dict:
    """逐题多轮路由，多数票判定，返回可落盘的报告结构。"""
    llm = APIProcessor(provider=provider)
    catalog = ToolCatalog(TOOL_REGISTRY)
    # 与 select_tool 节点完全相同的菜单系统提示（仅名称+简要描述，不含Schema）
    system = get_tool_index_prompt_section(catalog)

    details = []
    n_calls = 0
    t0 = time.time()
    for idx, rec in enumerate(records, 1):
        question = rec["question"]
        expected = rec["expected_tool"]
        picks: list[str | None] = []
        for _ in range(rounds):
            try:
                picks.append(route_question(llm, model, system, question))
            except Exception as exc:  # 网络/解析异常记为无效轮，不中断评测
                print(f"[routing] 题 {rec['id']} 单轮异常: {exc}")
                picks.append(None)
            n_calls += 1
        # 多数票：None 不参与投票；全 None 则判定为解析失败
        valid = [p for p in picks if p is not None]
        majority = Counter(valid).most_common(1)[0][0] if valid else None
        ok = majority == expected
        details.append({
            "id": rec["id"],
            "question": question,
            "expected_tool": expected,
            "picked_tools": picks,
            "majority_tool": majority,
            "correct": ok,
        })
        flag = "OK " if ok else "MISS"
        print(f"[routing] ({idx}/{len(records)}) id={rec['id']} {flag} "
              f"expected={expected} majority={majority} picks={picks}")

    # ---- 汇总统计 ----
    n = len(details)
    n_correct = sum(1 for d in details if d["correct"])
    accuracy = n_correct / n if n else 0.0

    # 分工具统计：该 expected_tool 题目的正确数 / 题数
    per_tool = {}
    for tool in VALID_TOOLS:
        tool_details = [d for d in details if d["expected_tool"] == tool]
        if not tool_details:
            continue
        hit = sum(1 for d in tool_details if d["correct"])
        per_tool[tool] = {
            "n_questions": len(tool_details),
            "n_correct": hit,
            "accuracy": hit / len(tool_details),
        }

    # 混淆对：expected -> actual(majority) 的错误分布，供 bad case 分析
    confusion = Counter(
        (d["expected_tool"], str(d["majority_tool"]))
        for d in details if not d["correct"]
    )

    report = {
        "generated_at": datetime.now().isoformat(),
        "model": model,
        "rounds_per_question": rounds,
        "n_questions": n,
        "n_llm_calls": n_calls,
        "accuracy": round(accuracy, 4),
        "per_tool": per_tool,
        "confusion_pairs": [
            {"expected": e, "actual": a, "count": c} for (e, a), c in confusion.items()
        ],
        "elapsed_seconds": round(time.time() - t0, 1),
        "details": details,
    }
    return report


def _print_summary(report: dict) -> None:
    """控制台汇总表。"""
    print("\n===== 工具路由评测汇总 =====")
    print(f"模型: {report['model']}  每题轮数: {report['rounds_per_question']}  "
          f"题目数: {report['n_questions']}  LLM调用: {report['n_llm_calls']}")
    print(f"总体准确率: {report['accuracy']:.2%}")
    print("\n分工具准确率:")
    for tool, stats in report["per_tool"].items():
        print(f"  {tool:<24} {stats['n_correct']}/{stats['n_questions']}"
              f"  ({stats['accuracy']:.2%})")
    if report["confusion_pairs"]:
        print("\n混淆对（expected -> actual，票数）:")
        for pair in report["confusion_pairs"]:
            print(f"  {pair['expected']} -> {pair['actual']}  x{pair['count']}")
    print(f"\n耗时: {report['elapsed_seconds']}s  报告: {REPORT_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="select_tool 工具路由准确率评测")
    parser.add_argument("--limit", type=int, default=0, help="只评测前 N 题（0 为全量）")
    parser.add_argument("--ids", type=str, default="", help="只评测指定 id（逗号分隔，如 31,32）")
    parser.add_argument("--rounds", type=int, default=3, help="每题重复轮数，多数票判定（默认 3）")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="路由模型（默认 qwen-plus）")
    parser.add_argument("--provider", type=str, default=DEFAULT_PROVIDER, help="API provider（默认 dashscope）")
    parser.add_argument("--output", type=str, default="", help="报告输出路径（默认 data/eval/tool_routing_report.json）")
    args = parser.parse_args()

    ids = [int(x) for x in args.ids.split(",") if x.strip()] if args.ids else None
    records = _load_dataset(args.limit, ids)
    report = run_eval(records, args.model, args.provider, max(1, args.rounds))

    output = Path(args.output) if args.output else REPORT_PATH
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    _print_summary(report)


if __name__ == "__main__":
    main()
