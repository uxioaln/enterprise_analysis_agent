# -*- coding: utf-8 -*-
"""组件等价断言（D1 门禁）：图内评估通道与库级评估通道行为等价性验证。

两链路（app/agent.py 的 StateGraph 条件边编排 vs src/pipeline.py 的
_answer_with_retry_loop 同步循环）共享同一份策略代码（src/retry_policy.py）、
同一个评估器（src/retrieval_evaluator.evaluate）与同一个改写器
（src/query_rewriter.rewrite_query），本脚本验证"编排骨架不同但行为等价"：

  - 用确定性桩替换评估器与改写器（直接 patch 模块属性，与既有单元测试同约定），
    固定 (question, contexts, answer) 输入，断言两通道对评估/改写的调用入参序列
    完全一致（确定性比对，无判官）；
  - 断言两通道逐轮元数据（confidence 三维分/critique/strategy/rationale/
    answer_digest）与输出信封（forced_exit/total_attempts/final_confidence）一致；
  - 断言 best-answer fidelity：最终答案的关键数字集合 == 最优轮 answer_digest。

门禁标准：全部断言通过（100%）。不等价即真实 bug（R-1），须先修复再继续。

用法（项目根目录、no1 环境）：
    python scripts/eval/component_parity.py
"""

import os
import sys
from pathlib import Path

# 定位项目根目录并加入 sys.path，保证 src/app 包可导入
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 使用进程内 checkpointer：本脚本不涉及断点续跑，避免落盘 sqlite 残留状态
os.environ.setdefault("CHECKPOINTER_BACKEND", "memory")

import src.retrieval_evaluator as retrieval_evaluator
import src.query_rewriter as query_rewriter

# ── 确定性桩：替换评估器与改写器（记录调用入参，供跨通道比对）──
# 固定评分低于阈值 0.8，强制两通道都走完"评估 -> 改写 -> 再评估 -> 轮数用尽"
# 完整路径，暴露 wiring 差异的最大面
_eval_calls: list = []
_rewrite_calls: list = []

CANNED_CRITIQUE = "桩：检索证据不足，建议补充口径限定"
CANNED_STRATEGY = "refine"
CANNED_RATIONALE = "桩：限定指标统计口径"
CANNED_REWRITTEN = "615.22亿 与 580.10亿 的同比增长率（补充口径限定）"


def _fake_evaluate(query, docs, answer, model="qwen-plus"):
    """确定性评估桩：固定返回低分（0.4），记录入参供等价比对。"""
    _eval_calls.append({
        "query": query,
        "docs": list(docs or []),
        "final_answer": (answer or {}).get("final_answer", ""),
    })
    return retrieval_evaluator.ConfidenceScore(
        overall=0.4,
        retrieval_confidence=0.4,
        faithfulness=0.5,
        completeness=0.3,
        critique=CANNED_CRITIQUE,
        should_retry=True,
    )


def _fake_rewrite(original_query, current_query, critique,
                  prev_docs_summary="", model="qwen-plus"):
    """确定性改写桩：固定返回罐头改写结果，记录入参供等价比对。"""
    _rewrite_calls.append({
        "original_query": original_query,
        "current_query": current_query,
        "critique": critique,
        "prev_docs_summary": prev_docs_summary,
    })
    return query_rewriter.RewrittenQuery(
        rewritten_query=CANNED_REWRITTEN,
        rewrite_strategy=CANNED_STRATEGY,
        rationale=CANNED_RATIONALE,
    )


def _install_stubs():
    """打桩：patch 两个模块内的 evaluate / rewrite_query 引用（模块全局，两通道共用）。"""
    retrieval_evaluator.evaluate = _fake_evaluate
    query_rewriter.rewrite_query = _fake_rewrite


# ── 固定输入 ──
FIXED_QUESTION = "615.22亿 与 580.10亿 的同比增长率是多少？"
FIXED_OPERANDS = ["615.22亿", "580.10亿"]
FIXED_ANSWER = {
    "final_answer": "同比增长率为6.07%",
    "reasoning_summary": "基于 calculator 的计算结果得出",
}


def _canned_calculator_results() -> list:
    """与 app/agent.py 的 calculator handler 输出逐字节一致的结果（确定性计算）。"""
    from src.calculator import calculate
    result = calculate("yoy", FIXED_OPERANDS, None)
    text = (f"计算类型：yoy\n"
            f"计算过程：{result['formula']}\n"
            f"计算结果：{result['value']} {result['unit']}")
    return [{"page": None, "text": text, "source": "calculator"}]


# ── 图内评估通道：真实编译的 StateGraph + 桩 processor ──

class _FakeLLM:
    """图内 select_tool/load_schema 的 LLM 桩：返回 dict（对齐生产 send_message
    行为，使 _chat_json 走 isinstance(dict) 分支），确定性选 calculator 并抽参。"""

    def send_message(self, model, system_content, human_content):
        if "参数抽取器" in system_content:
            return {"op": "yoy", "operands": FIXED_OPERANDS}
        return {"tool": "calculator"}


class _FakeProcessor:
    """processor 桩：仅提供图节点用到的两个接口，并记录生成调用次数。"""

    def __init__(self):
        self.openai_processor = _FakeLLM()
        self.gen_calls = 0

    def generate_answer_from_contexts(self, question, contexts, kind,
                                      company_name=None, retrieval_results=None,
                                      history=None, **kw):
        self.gen_calls += 1
        return dict(FIXED_ANSWER)


def run_graph_channel() -> dict:
    """驱动图内评估通道（真实 StateGraph，ToolAgent 入口与生产一致）。"""
    from app.agent import ToolAgent
    agent = ToolAgent(processor=_FakeProcessor())
    answer_dict, _ctx = agent.answer(
        FIXED_QUESTION,
        session_id="parity-d1-graph",
        retry_config={
            "enable": True,
            "max_retries": 1,
            "threshold": 0.8,
            "eval_model": "qwen-plus",
            "rewrite_model": "qwen-plus",
            "human_review": False,
        },
    )
    return {"answer_dict": answer_dict, "gen_calls": agent.processor.gen_calls}


# ── 库级评估通道：Pipeline._answer_with_retry_loop + 桩检索/生成 ──

def run_library_channel() -> dict:
    """驱动库级评估通道：桩住检索与生成，输入与图通道逐字节一致。

    绕过 Pipeline.__init__（仅注入重试循环依赖的属性），与既有单元测试同约定。
    """
    from src.pipeline import Pipeline, RunConfig
    pipe = Pipeline.__new__(Pipeline)
    pipe.run_config = RunConfig(
        enable_retry_loop=True,
        max_retries=1,
        confidence_threshold=0.8,
        retry_eval_model="qwen-plus",
        retry_rewrite_model="qwen-plus",
    )
    canned = _canned_calculator_results()
    # 桩检索：返回与图通道 calculator handler 相同的段落文本
    pipe._retrieve_contexts = lambda q: ([r["text"] for r in canned], [None])
    gen_calls = {"n": 0}

    def _fake_generate(q, contexts, kind, history=None):
        gen_calls["n"] += 1
        return dict(FIXED_ANSWER)

    pipe._generate_answer = _fake_generate
    answer_dict, _contexts = pipe._answer_with_retry_loop(FIXED_QUESTION, "string")
    return {"answer_dict": answer_dict, "gen_calls": gen_calls["n"]}


# ── 断言收集 ──
_checks: list = []


def _check(name: str, ok: bool, detail: str = ""):
    _checks.append((name, ok, detail))
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {name}" + (f" | {detail}" if detail else ""))


def main() -> int:
    _install_stubs()

    # 图内评估通道
    _eval_calls.clear()
    _rewrite_calls.clear()
    graph_result = run_graph_channel()
    graph_eval_calls = list(_eval_calls)
    graph_rewrite_calls = list(_rewrite_calls)
    graph_answer = graph_result["answer_dict"]
    graph_rounds = graph_answer["retry_metadata"]["rounds"]

    # 库级评估通道
    _eval_calls.clear()
    _rewrite_calls.clear()
    lib_result = run_library_channel()
    lib_eval_calls = list(_eval_calls)
    lib_rewrite_calls = list(_rewrite_calls)
    lib_answer = lib_result["answer_dict"]
    lib_rounds = lib_answer["retry_metadata"]["rounds"]

    # 1) 评估/改写调用入参序列一致（wiring 等价的核心证据，无判官确定性比对）
    _check("评估调用序列一致", graph_eval_calls == lib_eval_calls,
           f"graph={len(graph_eval_calls)}, lib={len(lib_eval_calls)}")
    _check("改写调用序列一致", graph_rewrite_calls == lib_rewrite_calls,
           f"graph={len(graph_rewrite_calls)}, lib={len(lib_rewrite_calls)}")

    # 2) 生成/评估/改写次数一致（两轮：首轮未达标改写、次轮轮数用尽）
    _check("生成次数一致", graph_result["gen_calls"] == lib_result["gen_calls"] == 2)

    # 3) 轮数一致
    _check("轮数一致", len(graph_rounds) == len(lib_rounds),
           f"graph={len(graph_rounds)}, lib={len(lib_rounds)}")

    # 4) 逐轮元数据一致：confidence 三维分 + critique + strategy/rationale + digest
    for i, (gr, lr) in enumerate(zip(graph_rounds, lib_rounds), 1):
        _check(f"第{i}轮 confidence 一致", gr["confidence"] == lr["confidence"])
        _check(f"第{i}轮 critique 一致", gr["critique"] == lr["critique"])
        _check(f"第{i}轮 query 一致", gr["query"] == lr["query"])
        _check(f"第{i}轮 strategy/rationale 一致",
               gr["strategy"] == lr["strategy"] and gr["rationale"] == lr["rationale"])
        _check(f"第{i}轮 answer_digest 一致",
               gr.get("answer_digest") == lr.get("answer_digest"))

    # 5) 改写策略回填正确（两通道回填语义一致）
    _check("图通道改写策略回填正确", graph_rounds[0]["strategy"] == CANNED_STRATEGY)
    _check("库通道改写策略回填正确", lib_rounds[0]["strategy"] == CANNED_STRATEGY)

    # 6) 输出信封一致：forced_exit / total_attempts / final_confidence
    g_env = graph_answer["retry_metadata"]
    l_env = lib_answer["retry_metadata"]
    _check("forced_exit 一致", g_env["forced_exit"] == l_env["forced_exit"] is True)
    _check("total_attempts 一致",
           g_env["total_attempts"] == l_env["total_attempts"])
    _check("final_confidence 一致",
           g_env["final_confidence"] == l_env["final_confidence"])
    _check("最终 confidence 字段一致",
           graph_answer["confidence"] == lib_answer["confidence"])
    _check("最终答案一致",
           graph_answer["final_answer"] == lib_answer["final_answer"])

    # 7) best-answer fidelity：最终答案关键数字集合 == 最优轮 answer_digest
    from src.retry_policy import extract_key_numbers
    for tag, answer, rounds in (("图通道", graph_answer, graph_rounds),
                                ("库通道", lib_answer, lib_rounds)):
        final_digest = extract_key_numbers(answer.get("final_answer", ""))
        best_digest = max(rounds, key=lambda r: r["confidence"].get("overall", 0.0))[
            "answer_digest"]
        _check(f"{tag} best-answer fidelity",
               final_digest == best_digest,
               f"final={final_digest}, best={best_digest}")

    passed = sum(1 for _, ok, _ in _checks if ok)
    total = len(_checks)
    print(f"\n等价断言通过率: {passed}/{total} = {passed / total * 100:.0f}%")
    if passed != total:
        print("存在不等价项，按 R-1 视为真实 bug，须先修复再继续。")
        return 1
    print("D1 门禁通过：两链路组件行为等价。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
