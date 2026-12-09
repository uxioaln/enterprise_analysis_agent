# -*- coding: utf-8 -*-
"""人机闸门评测（D4 门禁）：human_gate interrupt 挂起与 resume 断点续跑的确定性场景。

用确定性桩（FakeProcessor + 队列式评估器/改写器）驱动真实 StateGraph 与共享
checkpointer，全程零 LLM 调用，P1/P2 两个场景全绿即门禁通过：

  P1 确定性挂起 -> resume accept：threshold=1.0 时首轮评估 0.5 必挂起
     （is_confidence_passed(0.5, 1.0)=False）。挂起断言：interrupted=true、
     payload 含 query/confidence/attempt/critique/options、无半截脏答案
     （final_answer==""、contexts==[]）。accept 断言：forced_exit=false、
     total_attempts 保持挂起前轮数、答案==payload.best_answer（正口径：
     裁决信息透明化后，人工在挂起时即可看到 accept 将采纳的答案文本）。
  P2 挂起 -> resume retry：断言改写追加轮元数据（rounds 增至 2 轮、第一轮
     strategy/rationale 已回填）、链路不中断（最终产出完整答案与信封）、
     forced_exit=false。

payload 字段核实结论（反盲采纳修复后）：{type, attempt, query, confidence,
critique, best_answer, best_confidence, original_question, options}，
type=low_confidence，含 accept 采纳对象答案文本（截断 500 字）。

用法（项目根目录、no1 环境）：
    python scripts/eval/human_gate_eval.py

产物：
    data/eval/human_gate_report.json  P1/P2 断言明细与全绿结论
"""

import json
import os
import sys
from pathlib import Path

# 定位项目根目录并加入 sys.path，保证 src/app 包可导入
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 进程内 checkpointer：P1/P2 各自独立 session，模块级共享 MemorySaver
# 支撑同进程 resume 断点恢复，不落盘 sqlite
os.environ.setdefault("CHECKPOINTER_BACKEND", "memory")

import src.retrieval_evaluator as retrieval_evaluator  # noqa: E402
import src.query_rewriter as query_rewriter  # noqa: E402
import src.company_matcher as company_matcher  # noqa: E402

REPORT_PATH = PROJECT_ROOT / "data" / "eval" / "human_gate_report.json"

QUESTION = '"兴业银行" 2024 年不良贷款率是多少？'


# ── 确定性桩（与 tests/unit/test_agent_retry_graph.py 同范式）──

class _FakeLLM:
    """假 LLM：返回 dict（对齐生产 send_message 行为，_chat_json 走 dict 分支）。"""

    def send_message(self, model, system_content, human_content):
        if "参数抽取器" in system_content:
            return {"company_name": "兴业银行", "query": "不良贷款率"}
        return {"tool": "search_knowledge_base"}


class _FakeProcessor:
    """假 processor：固定检索片段与固定答案，记录生成调用次数。"""

    def __init__(self):
        self.openai_processor = _FakeLLM()
        self.gen_calls = 0
        # load_schema 归一化会读取 processor.documents_dir（传给 match_company 桩，不实际使用）
        self.documents_dir = None

    def _retrieve_for_company(self, company_name, query):
        return [{"text": f"兴业银行2024年不良贷款率为1.07%（查询：{query}）", "page": 57}]

    def generate_answer_from_contexts(self, question, contexts, kind,
                                      company_name=None, retrieval_results=None,
                                      history=None, **kw):
        self.gen_calls += 1
        return {
            "final_answer": "1.07%",
            "step_by_step_analysis": "s",
            "reasoning_summary": "r",
            "relevant_pages": [57],
            "references": ["ref"],
        }


# 队列式评估/改写桩：scores 依次出队，保证 P1/P2 场景确定性
_eval_scores: list = []
_eval_calls: list = []
_rewrite_calls: list = []


def _fake_evaluate(query, docs, answer, model="qwen-plus"):
    overall = _eval_scores.pop(0)
    _eval_calls.append({"query": query, "overall": overall})
    return retrieval_evaluator.ConfidenceScore(
        overall=overall,
        retrieval_confidence=overall,
        faithfulness=overall,
        completeness=overall,
        critique="桩：证据不足",
        should_retry=True,
    )


def _fake_rewrite(original_query, current_query, critique,
                  prev_docs_summary="", model="qwen-plus"):
    _rewrite_calls.append({"original": original_query, "current": current_query})
    return query_rewriter.RewrittenQuery(
        rewritten_query=current_query + "（改写）",
        rewrite_strategy="expand",
        rationale="桩：扩展限定词",
    )


def _fake_match_company(documents_dir, company_name: str):
    """桩：公司名固定 L0 精确匹配回传，不依赖分块库目录（_FakeProcessor 无 documents_dir）。"""
    return company_matcher.CompanyMatch(
        name=company_name, method="L0-exact", score=1.0)


def _install_stubs():
    """打桩：patch 模块属性（图节点延迟导入，patch 即生效）。"""
    retrieval_evaluator.evaluate = _fake_evaluate
    query_rewriter.rewrite_query = _fake_rewrite
    company_matcher.match_company = _fake_match_company


# ── 断言收集 ──
_checks: list = []


def _check(scene: str, name: str, ok: bool, detail: str = ""):
    _checks.append({"scene": scene, "name": name, "pass": bool(ok), "detail": detail})
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] [{scene}] {name}" + (f" | {detail}" if detail else ""))


def run_p1() -> None:
    """P1：threshold=1.0 确定性挂起 -> resume accept。"""
    from app.agent import ToolAgent
    config = {"enable": True, "max_retries": 2, "threshold": 1.0,
              "eval_model": "m", "rewrite_model": "m", "human_review": True}
    _eval_scores[:] = [0.5]
    agent = ToolAgent(processor=_FakeProcessor())
    ans, ctx = agent.answer(QUESTION, session_id="d4-p1", retry_config=config)

    # 挂起断言：interrupted + payload 字段完整 + 无半截脏答案
    _check("P1", "挂起 interrupted=true", ans.get("interrupted") is True)
    payload = ans.get("interrupt") or {}
    _check("P1", "payload 含 query/confidence/attempt/critique/options",
           all(k in payload for k in ("query", "confidence", "attempt", "critique", "options")),
           f"keys={sorted(payload.keys())}")
    # 反盲采纳断言：采纳对象三字段齐全且取值正确
    _check("P1", "payload 含 best_answer/best_confidence/original_question",
           all(k in payload for k in ("best_answer", "best_confidence", "original_question")),
           f"keys={sorted(payload.keys())}")
    _check("P1", "payload type=low_confidence", payload.get("type") == "low_confidence")
    _check("P1", "payload attempt=1", payload.get("attempt") == 1)
    _check("P1", "payload confidence.overall=0.5",
           (payload.get("confidence") or {}).get("overall") == 0.5)
    _check("P1", "payload best_answer=采纳对象答案文本",
           payload.get("best_answer") == "1.07%")
    _check("P1", "payload best_confidence.overall=0.5",
           (payload.get("best_confidence") or {}).get("overall") == 0.5)
    _check("P1", "payload original_question=原始问题",
           payload.get("original_question") == QUESTION)
    _check("P1", "无半截脏答案（final_answer 为空）", ans.get("final_answer") == "")
    _check("P1", "无半截脏答案（contexts 为空）", ctx == [])

    # resume accept：采纳当前最优答案结束
    resumed = ToolAgent(processor=_FakeProcessor())
    ans2, _ = resumed.answer(QUESTION, session_id="d4-p1",
                             resume="accept", retry_config=config)
    rm = ans2.get("retry_metadata") or {}
    _check("P1", "accept 后产出答案", ans2.get("final_answer") == "1.07%")
    _check("P1", "forced_exit=false（人工采纳结束）", rm.get("forced_exit") is False)
    _check("P1", "total_attempts 保持挂起前 1 轮", rm.get("total_attempts") == 1)
    # 正口径断言：accept 输出答案 == 挂起时 payload 预告的采纳对象答案文本
    _check("P1", "答案==payload.best_answer（正口径）",
           ans2.get("final_answer") == payload.get("best_answer"))
    _check("P1", "accept 后未再评估/改写", len(_eval_calls) == 1 and len(_rewrite_calls) == 0)


def run_p2() -> None:
    """P2：挂起 -> resume retry，改写追加轮元数据，链路不中断。"""
    from app.agent import ToolAgent
    config = {"enable": True, "max_retries": 2, "threshold": 0.8,
              "eval_model": "m", "rewrite_model": "m", "human_review": True}
    _eval_scores[:] = [0.5]
    agent = ToolAgent(processor=_FakeProcessor())
    ans, _ctx = agent.answer(QUESTION, session_id="d4-p2", retry_config=config)
    _check("P2", "挂起 interrupted=true", ans.get("interrupted") is True)

    # resume retry：改写后第二轮评估 0.9 达标
    _eval_scores[:] = [0.9]
    resumed = ToolAgent(processor=_FakeProcessor())
    ans2, _ = resumed.answer(QUESTION, session_id="d4-p2",
                             resume="retry", retry_config=config)
    rm = ans2.get("retry_metadata") or {}
    rounds = rm.get("rounds") or []
    _check("P2", "改写追加轮元数据（total_attempts=2）", rm.get("total_attempts") == 2)
    _check("P2", "轮数增至 2 轮", len(rounds) == 2)
    _check("P2", "第一轮 strategy/rationale 已回填",
           rounds and rounds[0].get("strategy") == "expand"
           and rounds[0].get("rationale") == "桩：扩展限定词")
    _check("P2", "改写基于原始问题（original 不漂移）",
           _rewrite_calls and _rewrite_calls[-1]["original"] == QUESTION)
    _check("P2", "链路不中断（产出完整答案）", ans2.get("final_answer") == "1.07%")
    _check("P2", "链路不中断（信封完整）",
           {"rounds", "forced_exit", "total_attempts", "final_confidence"} <= set(rm.keys()))
    _check("P2", "forced_exit=false（第二轮达标）", rm.get("forced_exit") is False)
    _check("P2", "达标轮置信度写回", (ans2.get("confidence") or {}).get("overall") == 0.9)


def run_p3() -> None:
    """P3：挂起孤儿超时兜底——timeout 极小时挂起立即视为放弃。

    覆盖两条路径：普通请求放行整图重跑自愈（再次低置信挂起）、超时后
    resume 被拒；另对超时判定纯函数做边界断言（旧/新时间戳/缺失/非法）。
    """
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace

    from app.agent import ToolAgent, InterruptStateError, _is_interrupt_stale

    config = {"enable": True, "max_retries": 2, "threshold": 1.0,
              "eval_model": "m", "rewrite_model": "m", "human_review": True,
              "human_review_timeout_seconds": 0.001}
    _eval_scores[:] = [0.5]
    agent = ToolAgent(processor=_FakeProcessor())
    ans, _ = agent.answer(QUESTION, session_id="d4-p3", retry_config=config)
    _check("P3", "挂起 interrupted=true", ans.get("interrupted") is True)

    # 挂起已超时（0.001s 早过）：普通请求应放行整图重跑自愈，不再被 409 拦截
    agent2 = ToolAgent(processor=_FakeProcessor())
    _eval_scores[:] = [0.5]
    ans2, _ = agent2.answer(QUESTION, session_id="d4-p3", retry_config=config)
    _check("P3", "超时后普通请求放行自愈（重跑再次挂起）",
           ans2.get("interrupted") is True)

    # 超时后 resume：拒绝并提示重新提问
    try:
        ToolAgent(processor=_FakeProcessor()).answer(
            QUESTION, session_id="d4-p3", resume="accept", retry_config=config)
        _check("P3", "超时后 resume 被拒", False, "未抛 InterruptStateError")
    except InterruptStateError as e:
        _check("P3", "超时后 resume 被拒", "已超时自动放弃" in str(e), str(e))

    # 纯函数边界断言：旧时间戳/新时间戳/缺失/非法字符串
    now = datetime.now(timezone.utc)
    old = (now - timedelta(seconds=3600)).isoformat()
    fresh = (now - timedelta(seconds=1)).isoformat()
    _check("P3", "纯函数：1 小时前挂起判超时", _is_interrupt_stale(SimpleNamespace(created_at=old), 1800))
    _check("P3", "纯函数：1 秒前挂起未超时", not _is_interrupt_stale(SimpleNamespace(created_at=fresh), 1800))
    _check("P3", "纯函数：created_at 缺失不判超时", not _is_interrupt_stale(SimpleNamespace(created_at=None), 1800))
    _check("P3", "纯函数：非法时间串不判超时", not _is_interrupt_stale(SimpleNamespace(created_at="not-a-date"), 1800))


def run_p4() -> None:
    """P4：一次性裁决 token（归属校验防护）——生成/消费/一次性/错误不误删。

    eval 直连 agent.answer（agent 层不做 token 校验，token 是 web 边界防护），
    故本场景验证：挂起时 token 随 payload 下发并记录、resume 正常完成后清除、
    consume_resume_token 的消费语义（一次性、错误尝试不误删真 token）。
    """
    from app.agent import ToolAgent, consume_resume_token, _clear_resume_token, \
        _RESUME_TOKENS

    config = {"enable": True, "max_retries": 2, "threshold": 1.0,
              "eval_model": "m", "rewrite_model": "m", "human_review": True}
    _eval_scores[:] = [0.5]
    agent = ToolAgent(processor=_FakeProcessor())
    ans, _ = agent.answer(QUESTION, session_id="d4-p4", retry_config=config)
    payload = ans.get("interrupt") or {}

    # 挂起即生成 token：payload 下发 + 模块级记录
    token = payload.get("resume_token")
    _check("P4", "payload 含 resume_token", bool(token))
    _check("P4", "token 已记录（session 索引）", _RESUME_TOKENS.get("d4-p4") == token)

    # consume 语义：正确 token 一次成功、二次失败（一次性）
    _check("P4", "正确 token 首次消费成功", consume_resume_token("d4-p4", token))
    _check("P4", "token 二次消费失败（一次性）", not consume_resume_token("d4-p4", token))

    # 错误尝试不误删：重新挂起换新 token，错误尝试后真 token 仍可用
    _eval_scores[:] = [0.5]
    ans2, _ = agent.answer(QUESTION, session_id="d4-p4-b", retry_config=config)
    token2 = (ans2.get("interrupt") or {}).get("resume_token")
    _check("P4", "再次挂起换新 token", bool(token2) and token2 != token)
    _check("P4", "错误 token 校验失败", not consume_resume_token("d4-p4-b", "wrong-token"))
    _check("P4", "错误尝试不误删真 token", consume_resume_token("d4-p4-b", token2))

    # resume 正常完成后清除：accept 完成（直连 agent 层，无 token 校验）
    _eval_scores[:] = [0.5]
    ans3, _ = agent.answer(QUESTION, session_id="d4-p4-c", retry_config=config)
    _RESUME_TOKENS["d4-p4-c"] = "stub-token"
    _eval_scores[:] = [0.9]
    ToolAgent(processor=_FakeProcessor()).answer(QUESTION, session_id="d4-p4-c",
                                                 resume="accept", retry_config=config)
    _check("P4", "resume 正常完成后 token 清除", "d4-p4-c" not in _RESUME_TOKENS)


def main() -> int:
    _install_stubs()

    _eval_calls.clear()
    _rewrite_calls.clear()
    run_p1()

    _eval_calls.clear()
    _rewrite_calls.clear()
    run_p2()

    _eval_calls.clear()
    _rewrite_calls.clear()
    run_p3()

    _eval_calls.clear()
    _rewrite_calls.clear()
    run_p4()

    passed = sum(1 for c in _checks if c["pass"])
    total = len(_checks)
    report = {
        "payload_field_verification": {
            "source": "app/agent.py human_gate 节点 interrupt 负载 + "
                      "app/services.py SSE interrupt 事件",
            "fields": ["type", "attempt", "query", "confidence", "critique",
                       "best_answer", "best_confidence", "original_question", "options"],
            "contains_candidate_answer": True,
            "conclusion": "payload 含 accept 采纳对象答案文本与被采纳轮置信度"
                          "（反盲采纳），P1 断言采用答案文本一致性正口径",
        },
        "scenes": {"P1": "确定性挂起(threshold=1.0) -> resume accept",
                   "P2": "挂起 -> resume retry",
                   "P3": "挂起孤儿超时兜底(timeout=0.001s) -> 普通请求放行自愈 / resume 拒绝",
                   "P4": "一次性裁决 token（生成/消费/一次性/错误不误删/完成清除）"},
        "checks": _checks,
        "passed": passed,
        "total": total,
        "all_green": passed == total,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\nD4 断言通过率: {passed}/{total}")
    print(f"报告 -> {REPORT_PATH}")
    if passed != total:
        print("存在未过断言项。")
        return 1
    print("D4 门禁通过：P1/P2/P3/P4 全绿。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
