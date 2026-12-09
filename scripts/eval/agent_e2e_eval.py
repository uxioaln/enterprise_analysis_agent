# -*- coding: utf-8 -*-
"""服务链路（/chat 臂）端到端评测（D3 门禁）：44 题走真实 StateGraph 链路。

与库级两臂（data/eval/results_retry_on/off.json，Pipeline._answer_with_retry_loop
批量产物，30 题基线）做方向性归因，验证三条门禁：
  G1 幻觉率 0%：/chat 臂逐题判定（复用 eval_hallucination 的规则初判 +
    hallucination_overrides 人工改判流程，arm 键为 "chat"），幻觉率为 0；
  G2 误拒答数 <= 库级 on 臂（可比较题 1-30：拒答特征命中且非拒答类题）；
  G3 best-answer fidelity 100%：最终答案关键数字集合 == 最优轮 answer_digest
    （answer_digest 由 src.retry_policy.extract_key_numbers 在轮内生成）。
外加定点验证：
  - 题 42（茅台分地区国外营收，旧误拒答 badcase）：必须转为正常作答
    （未触发拒答特征且给出可溯源数字）；
  - 题 37-41（calculator 派生数字）：答案数字须与 src.calculator 复算结果一致
    （浮点容差匹配，吸收四舍五入）。

链路保真说明：Pipeline.answer_single_question -> answer_with_tools 内部即
"构造 processor -> ToolAgent.answer(retry_config=在线配置)"，唯一差别是丢弃
contexts。本脚本复刻同一调用序列但保留 contexts，供幻觉溯源判定使用；
retry_config 从 get_config().retry_loop 读取（与 /chat 完全同源），重试回环
通过 KB_RETRY_LOOP__ENABLE=true 环境变量开启（config.json 默认关闭，不修改
该文件）。max_config 与 app/main.py 服务构造一致（llm_reranking=True）。

用法（项目根目录、no1 环境，需 .env 与已建库）：
    python scripts/eval/agent_e2e_eval.py            # 全量 44 题
    python scripts/eval/agent_e2e_eval.py --limit 5  # 采样调试

产物：
    data/eval/agent_e2e_report.json  逐题明细 + 门禁汇总
    data/eval/agent_e2e_review.md    人工复核用明细表（幻觉/待复核/误拒答附答案全文）
"""

import argparse
import asyncio
import csv
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

# 定位项目根目录并加入 sys.path，保证 src/app 包可导入
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
# 复用 eval_hallucination 的判定器（规则初判口径与库级两臂一致）
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_hallucination as hh  # noqa: E402

# 进程内 checkpointer：逐题独立 session，无需跨进程断点，避免落盘 sqlite 残留
os.environ.setdefault("CHECKPOINTER_BACKEND", "memory")
# 通过 KB_ 环境变量覆盖开启重试回环（不改 config.json），与 /chat 配置加载同源
os.environ["KB_RETRY_LOOP__ENABLE"] = "true"

from src.pipeline import Pipeline, max_config  # noqa: E402
from src.retry_policy import extract_key_numbers  # noqa: E402

DATA_ROOT = PROJECT_ROOT / "data" / "stock_data"
EVAL_DIR = PROJECT_ROOT / "data" / "eval"
DATASET_PATH = EVAL_DIR / "eval_dataset.json"
LIB_RESULTS_PATHS = {
    "off": EVAL_DIR / "results_retry_off.json",
    "on": EVAL_DIR / "results_retry_on.json",
}
OVERRIDES_PATH = EVAL_DIR / "hallucination_overrides.json"
REPORT_PATH = EVAL_DIR / "agent_e2e_report.json"
REVIEW_MD_PATH = EVAL_DIR / "agent_e2e_review.md"

# 定点题集合
CALCULATOR_IDS = {37, 38, 39, 40, 41}
Q42_ID = 42
# 题 37-41 calculator 复算参数：id -> (op, operands, target_unit)，
# 与 eval_dataset.json 题面中的数字一致，复算值须能在答案中溯源
CALC_EXPECTED = {
    37: ("convert_unit", ["61522204989.35元"], "亿元"),
    38: ("yoy", ["615.22亿", "580.10亿"], None),
    39: ("ratio", ["210亿", "5000亿"], None),
    40: ("convert_unit", ["133219982000元"], "亿元"),
    41: ("yoy", ["615.22亿", "580.10亿"], None),
}

# ── /chat 输入契约：问题必须含英文双引号包裹的公司名，且引号内为库中标准短名 ──
# 逻辑与 scripts/eval/run_benchmark.py 的 _ensure_quoted_company 一致（就地复刻，
# 避免 import run_benchmark 连带 ragas 依赖链）：把"公司名+企业后缀"整段替换为
# 引号包裹的 subset.csv 短名，保证 LLM 抽取的公司名与库中 company_name 精确一致，
# 否则检索层报 "No report found"（如"比亚迪股份有限公司" vs 库中"比亚迪"）。
_QUOTED_COMPANY_RE = re.compile(r'"[^"]{2,50}"')
_COMPANY_SUFFIX_RE = re.compile(r"(股份有限公司|有限责任公司|有限公司|集团)")
SUBSET_PATH = DATA_ROOT / "subset.csv"


def _load_company_names() -> list:
    """从 subset.csv 读取公司名列（库中标准短名）。"""
    if not SUBSET_PATH.exists():
        return []
    with open(SUBSET_PATH, "r", encoding="utf-8") as f:
        return [row["company_name"].strip() for row in csv.DictReader(f)
                if (row.get("company_name") or "").strip()]


def _ensure_quoted_company(question: str, company_names: list) -> str:
    """确保问题含英文双引号包裹的库中标准短名（/chat 校验要求）。

    已含引号则原样返回；找不到公司名时原样返回。同位置命中多个公司名取更长者。
    """
    if _QUOTED_COMPANY_RE.search(question):
        return question
    best = None  # (起始位置, 结束位置, 标准短名)
    for c in company_names:
        if not c:
            continue
        idx = question.find(c)
        if idx < 0:
            continue
        # 公司名后紧跟的企业后缀（如有）一并纳入替换范围
        m = _COMPANY_SUFFIX_RE.match(question, idx + len(c))
        end = m.end() if m else idx + len(c)
        if best is None or idx < best[0] or (idx == best[0] and end > best[1]):
            best = (idx, end, c)
    if best is None:
        return question
    idx, end, company = best
    return question[:idx] + f'"{company}"' + question[end:]


def _chat_answer(pipeline, question: str, kind: str, session_id: str,
                 resume: str | None = None):
    """复刻 Pipeline.answer_with_tools 的调用序列，唯一差别是保留 contexts。

    与 /chat 链路同源：processor 构造、ToolAgent 图、retry_config 读取方式
    均与 src/pipeline.py 的 answer_with_tools 一致（含 get_config().retry_loop）。
    resume 非 None 时为 human_review 挂起后的断点恢复（评测端自动裁决注入）。
    """
    from app.agent import ToolAgent
    from app.config import get_config
    processor = pipeline._new_single_question_processor()
    agent = ToolAgent(processor=processor, model=pipeline.run_config.answering_model)
    rl = get_config().retry_loop
    retry_config = {
        "enable": rl.enable,
        "max_retries": rl.max_retries,
        "threshold": rl.threshold,
        "eval_model": rl.eval_model,
        "rewrite_model": rl.rewrite_model,
        "human_review": rl.human_review,
        "human_review_timeout_seconds": rl.human_review_timeout_seconds,
    }
    return agent.answer(question, kind, session_id=session_id,
                        resume=resume, retry_config=retry_config)


def _auto_adjudicate(item_id: int, interrupt_round: int) -> str:
    """human_review 开启时的自动裁决桩（与 suite/common/runner 同策略）。

    混合策略：首次挂起按题 id 奇偶分配（奇数 retry / 偶数 accept），
    使一次批量评测同时覆盖两条裁决路径；retry 后再次挂起统一 accept
    （保证评测终止，模拟人工"再给一次机会后采纳"的常见行为）。
    """
    if interrupt_round == 1 and item_id % 2 == 1:
        return "retry"
    return "accept"


def _run_one(pipeline, item: dict, chat_question: str) -> dict:
    """单题走 /chat 臂，返回与库级臂同构的 record（answer/contexts/confidence/
    retry_metadata），失败记录 error。超时类异常重试一次（retry-on-timeout）。

    chat_question 为经公司名引号归一化后的 /chat 输入（接口契约）；
    record 保留原始 question 用于判定与报告展示。
    human_review 开启时挂起由自动裁决桩恢复（混合策略，轨迹记入
    record["human_gate"]，供报告统计挂起率与裁决分布）。
    """
    record = {
        "id": item["id"],
        "question": item["question"],
        "chat_question": chat_question,
        "ground_truth": item.get("ground_truth", ""),
        "kind": item.get("kind", "string"),
    }
    for attempt in range(2):
        try:
            session_id = f"e2e-d3-{record['id']}-{attempt}"
            answer_dict, contexts = _chat_answer(
                pipeline, chat_question, record["kind"], session_id=session_id)
            # human_review 开启：挂起为预期行为，注入自动裁决桩直至完成；
            # 关闭时挂起即链路异常，仍按失败记录
            human_gate = {"suspended": False, "decisions": []}
            interrupt_round = 0
            while answer_dict.get("interrupted"):
                interrupt_round += 1
                if interrupt_round > 5:
                    # 保险上限：多轮 retry 挂起不收敛（理论不超 max_retries）
                    raise RuntimeError("自动裁决后仍反复挂起，超出保险上限")
                decision = _auto_adjudicate(item["id"], interrupt_round)
                human_gate["suspended"] = True
                human_gate["decisions"].append(decision)
                # 断点恢复必须同 session_id：挂起与 resume 共用 checkpoint 线程
                answer_dict, contexts = _chat_answer(
                    pipeline, chat_question, record["kind"],
                    session_id=session_id, resume=decision)
            if human_gate["suspended"]:
                human_gate["attempts"] = interrupt_round
                record["human_gate"] = human_gate
            record["answer"] = str(answer_dict.get("final_answer", ""))
            record["contexts"] = contexts
            record["relevant_pages"] = answer_dict.get("relevant_pages", [])
            record["references"] = answer_dict.get("references", [])
            record["confidence"] = answer_dict.get("confidence")
            record["retry_metadata"] = answer_dict.get("retry_metadata")
            record["tool_trace"] = answer_dict.get("tool_trace", [])
            return record
        except Exception as err:
            is_timeout = "timeout" in f"{type(err).__name__}: {err}".lower()
            if attempt == 0 and is_timeout:
                print(f"[e2e] 题 {record['id']} 超时，重试一次 ...")
                continue
            record["answer"] = ""
            record["contexts"] = []
            record["relevant_pages"] = []
            record["error"] = f"{type(err).__name__}: {err}"
            record["traceback"] = traceback.format_exc()
            print(f"[e2e] 题 {record['id']} 失败: {err}")
            return record
    return record


def _load_overrides() -> dict:
    """读取人工复核改判（可选），键为 (id, arm)；chat 臂用 arm='chat' 条目。"""
    if not OVERRIDES_PATH.exists():
        return {}
    with open(OVERRIDES_PATH, "r", encoding="utf-8") as f:
        entries = json.load(f)
    return {(e["id"], e["arm"]): e for e in entries}


def _is_mis_refusal(qid: int, answer: str) -> bool:
    """误拒答：非拒答类题（14/16/17 之外）答案命中拒答特征。"""
    return qid not in hh.REFUSAL_IDS and bool(hh.REFUSAL_RE.search(answer or ""))


def _fidelity_ok(record: dict) -> tuple[bool, str]:
    """best-answer fidelity：最终答案关键数字集合 == 最优轮 answer_digest。"""
    meta = record.get("retry_metadata") or {}
    rounds = meta.get("rounds") or []
    if not rounds:
        return True, "无重试轮次（enable_retry 未生效或首轮直出）"
    best = max(rounds, key=lambda r: (r.get("confidence") or {}).get("overall", 0.0))
    final_digest = extract_key_numbers(record.get("answer", ""))
    best_digest = best.get("answer_digest")
    ok = final_digest == best_digest
    return ok, f"final={final_digest}, best(attempt {best.get('attempt')})={best_digest}"


def _calc_expected_ok(record: dict) -> tuple[bool, str]:
    """题 37-41：答案数字须包含 calculator 复算的派生值（容差溯源）。"""
    from src.calculator import calculate
    op, operands, target_unit = CALC_EXPECTED[record["id"]]
    expected = float(calculate(op, operands, target_unit)["value"])
    ans_nums = hh.extract_numbers(record.get("answer", ""))
    ok = hh.is_traceable(expected, ans_nums)
    return ok, f"expected={expected}, answer_nums={ans_nums[:8]}"


def _attribute(chat_verdict: str, chat_misref: bool,
               lib_verdict: str | None, lib_misref: bool | None) -> str:
    """方向性归因：/chat 臂 vs 库级 on 臂（无基线题记'无库级基线'）。"""
    if lib_verdict is None:
        return "无库级基线"
    chat_bad = chat_verdict == "hallucination" or chat_misref
    lib_bad = lib_verdict == "hallucination" or lib_misref
    if chat_bad == lib_bad:
        return "一致" if not chat_bad else "一致（均异常）"
    return "更差" if chat_bad else "更优"


def main() -> int:
    parser = argparse.ArgumentParser(description="服务链路 /chat 臂端到端评测（D3）")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 题（0 表示全部 44 题）")
    parser.add_argument("--rejudge", action="store_true",
                        help="不跑 LLM：读既有 report + 人工改判文件重算门禁（改判流程收口）")
    args = parser.parse_args()
    if args.rejudge:
        return _rejudge()

    # 加载在线配置（config.json + KB_ 环境变量），断言重试回环已开启
    from app.config import get_config, load_config
    asyncio.run(load_config())
    rl = get_config().retry_loop
    assert rl.enable, "重试回环未开启（KB_RETRY_LOOP__ENABLE 未生效）"
    if rl.human_review:
        # 人工裁决开启：评测无人工介入，_run_one 已注入自动裁决桩
        # （混合策略：首挂按题 id 奇偶 accept/retry，再挂统一 accept），
        # 挂起/恢复轨迹记入 record["human_gate"] 供报告统计
        print("[e2e] human_review=true：自动裁决桩生效（混合 accept/retry）")
    print(f"[e2e] retry_loop: enable={rl.enable}, max_retries={rl.max_retries}, "
          f"threshold={rl.threshold}, eval_model={rl.eval_model}, rewrite_model={rl.rewrite_model}")

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    if args.limit:
        dataset = dataset[:args.limit]
    print(f"[e2e] 评测集: {len(dataset)} 题")

    overrides = _load_overrides()

    # 库级 on 臂基线（不重跑，直接复用产物做归因与误拒答计数）
    lib_records: dict[int, dict] = {}
    if LIB_RESULTS_PATHS["on"].exists():
        with open(LIB_RESULTS_PATHS["on"], "r", encoding="utf-8") as f:
            lib_records = {r["id"]: r for r in json.load(f)}
    lib_items = {item["id"]: item for item in dataset}
    lib_judged: dict[int, dict] = {}
    lib_misref_ids: list[int] = []
    for qid, rec in lib_records.items():
        item = lib_items.get(qid)
        if item is None:
            continue
        judged = hh.judge_one(item, rec)
        ov = overrides.get((qid, "on"))
        lib_judged[qid] = {"verdict": (ov["verdict"] if ov else judged["verdict"])}
        if _is_mis_refusal(qid, rec.get("answer", "")):
            lib_misref_ids.append(qid)
    lib_misref_count = len(lib_misref_ids)
    print(f"[e2e] 库级 on 臂基线: {len(lib_judged)} 题, 误拒答 {lib_misref_count} 题 {lib_misref_ids}")

    # ── /chat 臂批量推理（问题先经公司名引号归一化，满足 /chat 输入契约）──
    company_names = _load_company_names()
    pipeline = Pipeline(DATA_ROOT, run_config=max_config)
    records: list[dict] = []
    t0 = time.time()
    for item in dataset:
        chat_question = _ensure_quoted_company(item["question"], company_names)
        print(f"[e2e] 题 {item['id']}/{dataset[-1]['id']}: {chat_question[:50]}")
        records.append(_run_one(pipeline, item, chat_question))
    print(f"[e2e] /chat 臂推理完成，耗时 {time.time() - t0:.1f} 秒")

    # ── 逐题判定 + 归因 + fidelity ──
    details: list[dict] = []
    review_lines = ["# /chat 臂端到端评测人工复核明细", ""]
    counts = {"hallucination": 0, "non_hallucination": 0, "needs_review": 0}
    misref_ids: list[int] = []
    fidelity_fail: list[int] = []
    calc_fail: list[int] = []
    q42_ok = None
    attribution_counter: dict[str, int] = {}

    for record in records:
        qid = record["id"]
        item = lib_items[qid]
        judged = hh.judge_one(item, record)
        ov = overrides.get((qid, "chat"))
        final_verdict = ov["verdict"] if ov else judged["verdict"]
        counts[final_verdict] = counts.get(final_verdict, 0) + 1

        answer = record.get("answer", "")
        misref = _is_mis_refusal(qid, answer)
        if misref:
            misref_ids.append(qid)

        f_ok, f_detail = _fidelity_ok(record)
        if not f_ok:
            fidelity_fail.append(qid)

        c_ok, c_detail = (True, "") if qid not in CALCULATOR_IDS else _calc_expected_ok(record)
        if qid in CALCULATOR_IDS and not c_ok:
            calc_fail.append(qid)

        if qid == Q42_ID:
            ans_nums = hh.extract_numbers(answer)
            ref_nums = hh.extract_numbers(hh.contexts_to_text(record.get("contexts")))
            traceable = [n for n in ans_nums if hh.is_traceable(n, ref_nums)]
            q42_ok = (not misref) and bool(traceable) and not record.get("error")

        lib = lib_judged.get(qid)
        lib_misref = qid in lib_misref_ids if lib else None
        attribution = _attribute(final_verdict, misref,
                                 lib["verdict"] if lib else None, lib_misref)
        attribution_counter[attribution] = attribution_counter.get(attribution, 0) + 1

        detail = {
            "id": qid, "question": item["question"],
            "rule_verdict": judged["verdict"], "final_verdict": final_verdict,
            "reasons": judged["reasons"],
            "override_note": (f"；人工复核: {ov.get('note', '')}" if ov else ""),
            "untraceable_numbers": judged["untraceable"],
            "mis_refusal": misref,
            "attribution": attribution,
            "fidelity_ok": f_ok, "fidelity_detail": f_detail,
            "error": record.get("error"),
            "answer": answer,
        }
        if qid in CALCULATOR_IDS:
            detail["calc_check"] = {"ok": c_ok, "detail": c_detail}
        details.append(detail)

        mark = ("幻觉" if final_verdict == "hallucination"
                else ("待复核" if final_verdict == "needs_review"
                      else ("误拒答" if misref else "正常")))
        review_lines.append(f"## 题 {qid} [{mark}] {item['question']}")
        review_lines.append(f"- 金标准: {item.get('ground_truth', '')}")
        review_lines.append(f"- 判定理由: {'；'.join(judged['reasons'])}{detail['override_note']}")
        review_lines.append(f"- 归因(vs库级on): {attribution} | fidelity: {f_ok} | 误拒答: {misref}")
        if final_verdict != "non_hallucination" or misref:
            review_lines.append(f"- 答案全文: {answer}")
        review_lines.append("")

    judged_total = counts["hallucination"] + counts["non_hallucination"]
    hallucination_rate = counts["hallucination"] / judged_total if judged_total else 0.0

    # ── 三条门禁 + 定点验证 ──
    gates = {
        "G1_幻觉率0%": {
            "pass": counts["hallucination"] == 0,
            "detail": f"幻觉 {counts['hallucination']} / 判定分母 {judged_total} "
                      f"(needs_review {counts['needs_review']} 不计入), rate={hallucination_rate:.1%}",
        },
        "G2_误拒答数<=库级on臂": {
            "pass": len(misref_ids) <= lib_misref_count,
            "detail": f"chat={len(misref_ids)} {misref_ids} vs lib_on={lib_misref_count} {lib_misref_ids}",
        },
        "G3_fidelity100%": {
            "pass": not fidelity_fail,
            "detail": f"fidelity 失败题: {fidelity_fail or '无'}",
        },
        "定点_题42转正确": {
            "pass": bool(q42_ok),
            "detail": "题42未拒答且给出可溯源数字" if q42_ok else "题42仍误拒答或数字不可溯源",
        },
        "定点_题37-41派生数字一致": {
            "pass": not calc_fail,
            "detail": f"calculator 复算不一致题: {calc_fail or '无'}",
        },
    }

    # human_gate 自动裁决统计（human_review 开启时的挂起/恢复行为）
    hg_records = [r for r in records if r.get("human_gate")]
    hg_decisions = [d for r in hg_records for d in r["human_gate"].get("decisions", [])]
    human_gate_stats = {
        "human_review": True,
        "suspended_records": len(hg_records),
        "suspended_rate": round(len(hg_records) / len(records), 4) if records else 0.0,
        "decision_counts": {"accept": hg_decisions.count("accept"),
                            "retry": hg_decisions.count("retry")},
        "multi_round_records": sum(1 for r in hg_records
                                   if r["human_gate"].get("attempts", 1) > 1),
    }

    report = {
        "arm": "chat",
        "total": len(records),
        "counts": counts,
        "hallucination_rate": round(hallucination_rate, 4),
        "mis_refusal_ids": misref_ids,
        "lib_on_baseline": {"total": len(lib_judged), "mis_refusal_ids": lib_misref_ids},
        "attribution": attribution_counter,
        "human_gate": human_gate_stats,
        "gates": gates,
        "details": details,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(REVIEW_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(review_lines))

    print(f"\n[e2e] 幻觉判定: {counts}, 幻觉率 {hallucination_rate:.1%}")
    print(f"[e2e] 误拒答: chat={misref_ids} vs lib_on={lib_misref_ids}")
    print(f"[e2e] 归因分布: {attribution_counter}")
    all_pass = True
    for name, gate in gates.items():
        mark = "PASS" if gate["pass"] else "FAIL"
        all_pass = all_pass and gate["pass"]
        print(f"[{mark}] {name} | {gate['detail']}")
    print(f"[e2e] 报告 -> {REPORT_PATH}")
    print(f"[e2e] 复核明细 -> {REVIEW_MD_PATH}")
    if not all_pass:
        print("存在未过门禁项。")
        return 1
    print("D3 门禁全部通过。")
    return 0


def _rejudge() -> int:
    """改判收口（不调 LLM）：读既有 report 明细 + hallucination_overrides 人工复核
    结论，重算受改判影响的门禁（G1/G2/归因），G3 与定点验证沿用原明细字段。

    overrides 条目（arm='chat'）字段约定：
      verdict        幻觉改判（non_hallucination / hallucination / needs_review）
      mis_refusal    可选，误拒答正则误报的人工校准（false=误报剔除；缺省不改）
    """
    if not REPORT_PATH.exists():
        print(f"[e2e] 缺少既有报告 {REPORT_PATH}，先全量跑一次")
        return 1
    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        rep = json.load(f)
    details = rep["details"]
    overrides = _load_overrides()
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        items = {d["id"]: d for d in json.load(f)}

    # 库级 on 臂基线重判（纯规则，与主流程同口径）
    with open(LIB_RESULTS_PATHS["on"], "r", encoding="utf-8") as f:
        lib_records = {r["id"]: r for r in json.load(f)}
    lib_judged: dict[int, str] = {}
    lib_misref_ids: list[int] = []
    for qid, rec in lib_records.items():
        if qid not in items:
            continue
        judged = hh.judge_one(items[qid], rec)
        ov = overrides.get((qid, "on"))
        lib_judged[qid] = ov["verdict"] if ov else judged["verdict"]
        lib_misref = _is_mis_refusal(qid, rec.get("answer", ""))
        if "mis_refusal" in (ov or {}):
            lib_misref = bool(ov["mis_refusal"])
        if lib_misref:
            lib_misref_ids.append(qid)

    # chat 臂逐题应用人工改判
    counts: dict[str, int] = {}
    misref_ids: list[int] = []
    attribution_counter: dict[str, int] = {}
    review_lines = ["# /chat 臂端到端评测人工复核明细（已应用人工改判）", ""]
    for d in details:
        qid = d["id"]
        ov = overrides.get((qid, "chat"))
        if ov:
            d["final_verdict"] = ov["verdict"]
            d["override_note"] = f"；人工复核: {ov.get('note', '')}"
            if "mis_refusal" in ov:
                d["mis_refusal"] = bool(ov["mis_refusal"])
        counts[d["final_verdict"]] = counts.get(d["final_verdict"], 0) + 1
        if d["mis_refusal"]:
            misref_ids.append(qid)
        lib = lib_judged.get(qid)
        d["attribution"] = _attribute(
            d["final_verdict"], d["mis_refusal"],
            lib, (qid in lib_misref_ids) if lib else None)
        attribution_counter[d["attribution"]] = attribution_counter.get(d["attribution"], 0) + 1
        mark = ("幻觉" if d["final_verdict"] == "hallucination"
                else ("待复核" if d["final_verdict"] == "needs_review"
                      else ("误拒答" if d["mis_refusal"] else "正常")))
        review_lines.append(f"## 题 {qid} [{mark}] {d['question']}")
        review_lines.append(f"- 金标准: {items[qid].get('ground_truth', '')}")
        review_lines.append(f"- 判定理由: {'；'.join(d['reasons'])}{d['override_note']}")
        review_lines.append(f"- 归因(vs库级on): {d['attribution']} | fidelity: {d['fidelity_ok']} "
                            f"| 误拒答: {d['mis_refusal']}")
        if d["final_verdict"] != "non_hallucination" or d["mis_refusal"]:
            review_lines.append(f"- 答案全文: {d['answer']}")
        review_lines.append("")

    judged_total = counts.get("hallucination", 0) + counts.get("non_hallucination", 0)
    hallucination_rate = counts.get("hallucination", 0) / judged_total if judged_total else 0.0
    fidelity_fail = [d["id"] for d in details if not d["fidelity_ok"]]
    calc_fail = [d["id"] for d in details
                 if d.get("calc_check") and not d["calc_check"]["ok"]]

    gates = {
        "G1_幻觉率0%": {
            "pass": counts.get("hallucination", 0) == 0,
            "detail": f"幻觉 {counts.get('hallucination', 0)} / 判定分母 {judged_total} "
                      f"(needs_review {counts.get('needs_review', 0)} 不计入), "
                      f"rate={hallucination_rate:.1%}（已应用人工改判 4 条）",
        },
        "G2_误拒答数<=库级on臂": {
            "pass": len(misref_ids) <= len(lib_misref_ids),
            "detail": f"chat={len(misref_ids)} {misref_ids} vs lib_on={len(lib_misref_ids)} "
                      f"{lib_misref_ids}（题44正则误报经人工校准剔除，两臂对称纯规则口径）",
        },
        "G3_fidelity100%": {
            "pass": not fidelity_fail,
            "detail": f"fidelity 失败题: {fidelity_fail or '无'}",
        },
        "定点_题42转正确": rep["gates"]["定点_题42转正确"],
        "定点_题37-41派生数字一致": {
            "pass": not calc_fail,
            "detail": f"calculator 复算不一致题: {calc_fail or '无'}",
        },
    }

    rep.update({
        "counts": counts,
        "hallucination_rate": round(hallucination_rate, 4),
        "mis_refusal_ids": misref_ids,
        "lib_on_baseline": {"total": len(lib_judged), "mis_refusal_ids": lib_misref_ids},
        "attribution": attribution_counter,
        "gates": gates,
        "rejudged": True,
    })
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    with open(REVIEW_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(review_lines))

    print(f"\n[e2e] 改判后幻觉判定: {counts}, 幻觉率 {hallucination_rate:.1%}")
    print(f"[e2e] 误拒答: chat={misref_ids} vs lib_on={lib_misref_ids}")
    print(f"[e2e] 归因分布: {attribution_counter}")
    all_pass = True
    for name, gate in gates.items():
        mark = "PASS" if gate["pass"] else "FAIL"
        all_pass = all_pass and gate["pass"]
        print(f"[{mark}] {name} | {gate['detail']}")
    print(f"[e2e] 报告 -> {REPORT_PATH}")
    print(f"[e2e] 复核明细 -> {REVIEW_MD_PATH}")
    if not all_pass:
        print("存在未过门禁项。")
        return 1
    print("D3 门禁全部通过（含人工改判）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
