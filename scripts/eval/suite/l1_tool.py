# -*- coding: utf-8 -*-
"""L1 工具层 suite：select_tool 意图识别的工具选择准确率（迁移自 eval_tool_routing.py）。

调用路径与 /chat 服务链路完全同源：复用 app.agent 的 TOOL_REGISTRY / ToolCatalog /
get_tool_index_prompt_section（与 select_tool 节点同一份菜单提示），经 APIProcessor
(dashscope) 的 send_message(model="qwen-plus") 发出，JSON 解析同样走 prompt 约束 +
json_repair。每题重复 rounds 轮（路由模型 temperature=0.1 存在抖动），按题取多数票
后统计准确率，输出分工具召回与混淆对（迁移自旧脚本，行为不变）。

新增：统一 envelope v2.0（分工具统计进 slices.tool、混淆对进 metrics）+ 硬门禁
（工具选择准确率 >= 0.9，历史实测 100%）。

用法（项目根目录执行，需 .env，无需拉起 API 服务与索引）：
    python scripts/eval/suite/l1_tool.py                # 全量 44 题 x 3 轮
    python scripts/eval/suite/l1_tool.py --limit 2      # 冒烟
    python scripts/eval/suite/l1_tool.py --rounds 1     # 单轮快速验证
    python scripts/eval/suite/l1_tool.py --run-dir <dir>
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

# 定位项目根目录 / scripts/eval 并加入 sys.path
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
EVAL_SCRIPTS_DIR: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EVAL_SCRIPTS_DIR))

from json_repair import repair_json  # noqa: E402

from common.dataset import load_dataset  # noqa: E402
from common.env_meta import collect_meta  # noqa: E402
from common.report import new_run_dir, write_envelope  # noqa: E402

# 路由模型与 provider：与 app/agent.py 的 ToolAgent(processor, model="qwen-plus") 一致
DEFAULT_MODEL = "qwen-plus"
DEFAULT_PROVIDER = "dashscope"
VALID_TOOLS = ("search_knowledge_base", "get_financial_data", "compare_companies",
               "calculator", "table_query")
# 硬门禁阈值：工具选择准确率下限（历史实测 44 题 x 3 轮为 100%）
ACCURACY_GATE = 0.9


def _chat_json(llm, model: str, system_content: str, human_content: str) -> dict:
    """prompt 约束 + json_repair 解析（与 agent 内部 _chat_json 逻辑一致）。"""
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


def run(limit: int = 0, ids: list[int] | None = None, rounds: int = 3,
        model: str = DEFAULT_MODEL, provider: str = DEFAULT_PROVIDER,
        run_dir: Path | None = None) -> dict:
    """执行 L1 工具路由评测，产出 envelope 并落盘。"""
    from app.agent import TOOL_REGISTRY, ToolCatalog, get_tool_index_prompt_section
    from src.api_requests import APIProcessor

    items = load_dataset(limit=limit, ids=ids, with_gold=False)
    records = [r for r in items if "expected_tool" in r]
    print(f"[l1_tool] 评测集: {len(records)} 题（每题 {rounds} 轮多数票）")

    llm = APIProcessor(provider=provider)
    catalog = ToolCatalog(TOOL_REGISTRY)
    # 与 select_tool 节点完全相同的菜单系统提示（仅名称+简要描述，不含 Schema）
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
                print(f"[l1_tool] 题 {rec['id']} 单轮异常: {exc}")
                picks.append(None)
            n_calls += 1
        valid = [p for p in picks if p is not None]
        majority = Counter(valid).most_common(1)[0][0] if valid else None
        ok = majority == expected
        details.append({
            "id": rec["id"], "arm": "routing", "repeat_i": 0,
            "question": question,
            "judges": [{"name": "tool_choice", "passed": ok,
                        "reasons": [f"expected={expected}, majority={majority}"]}],
            "expected_tool": expected,
            "picked_tools": picks,
            "majority_tool": majority,
            "correct": ok,
        })
        print(f"[l1_tool] ({idx}/{len(records)}) id={rec['id']} "
              f"{'OK ' if ok else 'MISS'} expected={expected} majority={majority}")

    n = len(details)
    n_correct = sum(1 for d in details if d["correct"])
    accuracy = n_correct / n if n else 0.0

    # 分工具统计（进 slices.tool，定位哪类工具路由退化）
    per_tool: dict[str, dict] = {}
    for tool in VALID_TOOLS:
        tool_details = [d for d in details if d["expected_tool"] == tool]
        if not tool_details:
            continue
        hit = sum(1 for d in tool_details if d["correct"])
        per_tool[tool] = {"n": len(tool_details), "correct": hit,
                          "rate": round(hit / len(tool_details), 4)}
    # 混淆对：expected -> actual(majority) 的错误分布
    confusion = Counter((d["expected_tool"], str(d["majority_tool"]))
                        for d in details if not d["correct"])

    gates = [{
        "name": "工具选择准确率>=0.9", "metric": "tool_choice_accuracy", "op": ">=",
        "threshold": ACCURACY_GATE, "value": round(accuracy, 4),
        "passed": accuracy >= ACCURACY_GATE, "hard": True,
        "detail": f"{n_correct}/{n}",
    }]

    env = {
        "schema_version": "2.0",
        "meta": collect_meta(
            arms={"routing": f"select_tool 菜单路由（{model} x {rounds} 轮多数票）"},
            denominator=f"分母 = 全部 {n} 题（多数票解析失败也算错）",
            models={"routing_model": model},
        ),
        "layer": "L1",
        "suite": "l1_tool",
        "metrics": {
            "L1": {
                "n_questions": n,
                "n_llm_calls": n_calls,
                "tool_choice_accuracy": round(accuracy, 4),
                "confusion_pairs": [{"expected": e, "actual": a, "count": c}
                                    for (e, a), c in confusion.items()],
                "elapsed_seconds": round(time.time() - t0, 1),
            }
        },
        "records": details,
        "gates": gates,
        "slices": {"tool": per_tool},
    }
    if run_dir is None:
        run_dir = new_run_dir("l1_tool")
    path = write_envelope(run_dir, env)
    print(f"\n[l1_tool] 准确率: {accuracy:.2%}（{n_correct}/{n}），报告 -> {path}")
    env["_all_gates_passed"] = accuracy >= ACCURACY_GATE
    return env


def main() -> int:
    parser = argparse.ArgumentParser(description="L1 工具层 suite（select_tool 路由准确率）")
    parser.add_argument("--limit", type=int, default=0, help="只评测前 N 题（0 为全量）")
    parser.add_argument("--ids", type=str, default="", help="只评测指定 id（逗号分隔）")
    parser.add_argument("--rounds", type=int, default=3,
                        help="每题重复轮数，多数票判定（默认 3）")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="路由模型")
    parser.add_argument("--provider", type=str, default=DEFAULT_PROVIDER, help="API provider")
    parser.add_argument("--run-dir", type=str, default="", help="写入指定 run 目录")
    args = parser.parse_args()
    ids = [int(x) for x in args.ids.split(",") if x.strip()] if args.ids else None
    run_dir = Path(args.run_dir) if args.run_dir else None
    env = run(limit=args.limit, ids=ids, rounds=max(1, args.rounds),
              model=args.model, provider=args.provider, run_dir=run_dir)
    return 0 if env.get("_all_gates_passed") else 1


if __name__ == "__main__":
    sys.exit(main())
