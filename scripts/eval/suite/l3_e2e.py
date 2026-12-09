# -*- coding: utf-8 -*-
"""L3 端到端 suite：/chat 臂 44 题真实链路评测（合并 agent_e2e_eval + eval_hallucination）。

链路保真：复刻 Pipeline.answer_with_tools 调用序列（保留 contexts 供溯源判定），
retry_config 从 get_config().retry_loop 读取（与 /chat 完全同源），重试回环经
KB_RETRY_LOOP__ENABLE=true 环境变量开启（不修改 config.json）。

与旧脚本（agent_e2e_eval.py）的行为对拍口径：
    - traceability / mis_refusal / fidelity / recalc 判分器逐字迁移自旧脚本，
      判分器对拍已确认（60/60 verdict 一致，题44 mis_refusal 经 override 校准一致）；
    - G1-G5 门禁语义与旧 gates 一一对应；overrides 复用 hallucination_overrides.json
      的 arm='chat' 条目（与旧 rejudge 流程兼容）。
新增能力（相对旧脚本）：
    - must_mention 必需要点判定收窄 needs_review 桶；
    - repeat_k>0 的题同题重跑 k 次出 pass^k（区分稳定退化 / 随机波动）；
    - 统一 envelope v2.0 + scenario / risk_level 切片（定位"哪类任务退化"）；
    - 记录 trace.rounds（供 L2 轨迹层消费：query/confidence/strategy 序列）。

用法（项目根目录执行，需 .env 与已建库）：
    python scripts/eval/suite/l3_e2e.py                    # 全量 44 题（含 pass^k 重跑）
    python scripts/eval/suite/l3_e2e.py --limit 5          # 采样调试
    python scripts/eval/suite/l3_e2e.py --force-repeat 2   # 全部题强制重跑 2 次（冒烟）
    python scripts/eval/suite/l3_e2e.py --run-dir <dir>    # 写入指定 run 目录（run_suite 编排用）
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

# 定位项目根目录 / scripts/eval 并加入 sys.path（保证 src/app 与 common 可导入）
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
EVAL_SCRIPTS_DIR: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EVAL_SCRIPTS_DIR))

# 环境必须在导入 src/app 之前设置（与 agent_e2e_eval 一致）：
# 进程内 checkpointer（逐题独立 session，无需跨进程断点）；KB_ 环境变量开启重试回环
os.environ.setdefault("CHECKPOINTER_BACKEND", "memory")
os.environ["KB_RETRY_LOOP__ENABLE"] = "true"

from common import judges as J  # noqa: E402
from common.dataset import (DATA_ROOT, EVAL_DIR, check_annotations,  # noqa: E402
                            load_company_names, load_dataset)
from common.env_meta import collect_meta  # noqa: E402
from common.report import new_run_dir, write_envelope  # noqa: E402
from common.runner import run_items  # noqa: E402

# 库级 on 臂基线（不重跑，复用产物做归因与 G2 门禁的分母）
LIB_RESULTS_PATH = EVAL_DIR / "results_retry_on.json"
# 题 42 定点验证（旧误拒答 badcase：茅台分地区国外营收）
Q42_ID = 42
CALCULATOR_IDS = {37, 38, 39, 40, 41}


def _trace_of(record: dict) -> dict:
    """从 retry_metadata 提取轨迹摘要（供 envelope records.trace 与 L2 层消费）。"""
    meta = record.get("retry_metadata") or {}
    rounds = meta.get("rounds") or []
    return {
        "attempts": len(rounds),
        "forced_exit": bool(meta.get("forced_exit")),
        "rounds": [
            {
                "attempt": r.get("attempt"),
                "query": r.get("query"),
                "confidence_overall": (r.get("confidence") or {}).get("overall"),
                "strategy": r.get("strategy"),
            }
            for r in rounds
        ],
    }


def _judge_record(item: dict, record: dict, overrides: dict) -> dict:
    """对单条 run record 执行判分器全家（确定性优先，人工改判收口）。"""
    qid = item["id"]
    ov = overrides.get((qid, "chat"))
    judged = J.judge_traceability(item, record)
    judged, note = J.apply_override(judged, ov)

    misref = J.judge_mis_refusal(item, record, ov)
    fidelity = J.judge_fidelity(record)
    must = J.judge_must_mention(item, record)
    recalc = J.judge_recalc(item, record) if item.get("validator") == "recalc" else None

    # must_mention 升级规则：规则初判 needs_review 且必需要点全命中 -> 非幻觉
    # （收窄 needs_review 桶；旧脚本的 needs_review 行为保留为不升级路径）
    if judged["verdict"] == "needs_review" and must["passed"] is True:
        judged["verdict"] = "non_hallucination"
        judged["passed"] = True
        judged["reasons"] = judged["reasons"] + ["必需要点全部命中，改判非幻觉"]

    return {
        "id": qid,
        "repeat_i": record.get("repeat_i", 0),
        "arm": "chat",
        "question": item["question"],
        "judges": [judged, misref, fidelity, must] + ([recalc] if recalc else []),
        "verdict": judged["verdict"],
        "override_note": note,
        "mis_refusal": misref["mis_refusal"],
        "fidelity_ok": fidelity["passed"] is not False,
        "error": record.get("error"),
        "answer": record.get("answer", ""),
        "trace": _trace_of(record),
        "duration_s": record.get("duration_s"),
        # 透传自动裁决轨迹（human_review 开启时 run_one 记录），供统计与落盘
        **({"human_gate": record["human_gate"]} if record.get("human_gate") else {}),
    }


def _load_lib_baseline(items_by_id: dict, overrides: dict) -> tuple[dict, list[int]]:
    """库级 on 臂基线重判（纯规则，与旧脚本同口径），返回 ({id: verdict}, 误拒答 ids)。"""
    lib_judged: dict[int, str] = {}
    lib_misref_ids: list[int] = []
    if not LIB_RESULTS_PATH.exists():
        return lib_judged, lib_misref_ids
    with open(LIB_RESULTS_PATH, "r", encoding="utf-8") as f:
        lib_records = {r["id"]: r for r in json.load(f)}
    for qid, rec in lib_records.items():
        item = items_by_id.get(qid)
        if item is None:
            continue
        ov = overrides.get((qid, "on"))
        judged = J.judge_traceability(item, rec)
        lib_judged[qid] = (ov["verdict"] if ov else judged["verdict"])
        ov_mis = overrides.get((qid, "on"))
        j = J.judge_mis_refusal(item, rec, ov_mis)
        if j["mis_refusal"]:
            lib_misref_ids.append(qid)
    return lib_judged, lib_misref_ids


def _task_success(row: dict) -> bool:
    """任务成功口径：无 error、verdict=非幻觉、无误拒答（needs_review 不计入分母）。"""
    return (not row["error"]) and row["verdict"] == "non_hallucination" \
        and not row["mis_refusal"]


def run(limit: int = 0, ids: list[int] | None = None, force_repeat: int = 0,
        run_dir: Path | None = None) -> dict:
    """执行 L3 端到端评测，产出 envelope（含门禁、切片、pass^k）并落盘。"""
    from app.config import get_config, load_config
    from src.pipeline import Pipeline, max_config

    asyncio.run(load_config())
    rl = get_config().retry_loop
    assert rl.enable, "重试回环未开启（KB_RETRY_LOOP__ENABLE 未生效）"
    if rl.human_review:
        # 人工裁决开启：评测无人工介入，common/runner 已注入自动裁决桩
        # （混合策略：首挂按题 id 奇偶 accept/retry，再挂统一 accept），
        # 挂起/恢复轨迹记入 record["human_gate"] 供报告统计
        print("[l3_e2e] human_review=true：自动裁决桩生效（混合 accept/retry）")
    print(f"[l3_e2e] retry_loop: enable={rl.enable}, max_retries={rl.max_retries}, "
          f"threshold={rl.threshold}, human_review={rl.human_review}")

    items = load_dataset(limit=limit, ids=ids)
    for w in check_annotations(items):
        print(f"[l3_e2e] 标注提示: {w}")
    items_by_id = {i["id"]: i for i in items}
    print(f"[l3_e2e] 评测集: {len(items)} 题")

    overrides = J.load_overrides()
    lib_judged, lib_misref_ids = _load_lib_baseline(items_by_id, overrides)
    print(f"[l3_e2e] 库级 on 臂基线: {len(lib_judged)} 题, 误拒答 {lib_misref_ids}")

    company_names = load_company_names()
    pipeline = Pipeline(DATA_ROOT, run_config=max_config)
    records = run_items(pipeline, items, company_names, force_repeat=force_repeat)

    # ── 逐条判分 ──
    rows = [_judge_record(items_by_id[r["id"]], r, overrides) for r in records]

    # ── 聚合指标（分母口径：判定题 = 非幻觉+幻觉；needs_review 不计）──
    primary = [r for r in rows if r["repeat_i"] == 0]   # 主跑记录（切片与主指标用）
    counts = {"hallucination": 0, "non_hallucination": 0, "needs_review": 0}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    judged_total = counts["hallucination"] + counts["non_hallucination"]
    hallucination_rate = counts["hallucination"] / judged_total if judged_total else 0.0

    misref_ids = sorted({r["id"] for r in rows if r["mis_refusal"]})
    fidelity_fail = sorted({r["id"] for r in rows if not r["fidelity_ok"]})
    calc_fail = sorted({r["id"] for r in rows
                        if r["id"] in CALCULATOR_IDS
                        and any(j.get("name") == "recalc" and j["passed"] is False
                                for j in r["judges"])})
    task_success = [r for r in rows if _task_success(r)]

    # ── human_gate 自动裁决统计（human_review 开启时的挂起/恢复行为）──
    # 挂起率、裁决分布（accept/retry）、多轮挂起（retry 后再挂起）计数
    hg_primary = [r for r in primary if r.get("human_gate")]
    hg_decisions = [d for r in hg_primary for d in r["human_gate"].get("decisions", [])]
    human_gate_stats = {
        "human_review": rl.human_review,
        "suspended_records": len(hg_primary),
        "suspended_rate": round(len(hg_primary) / len(primary), 4) if primary else 0.0,
        "decision_counts": {"accept": hg_decisions.count("accept"),
                            "retry": hg_decisions.count("retry")},
        "multi_round_records": sum(1 for r in hg_primary
                                   if r["human_gate"].get("attempts", 1) > 1),
    }

    # pass^k：repeat_k>0 的题按全部次跑的成功率
    passk: dict[int, dict] = {}
    for qid in sorted({r["id"] for r in rows
                       if r["repeat_i"] > 0 or (items_by_id[r["id"]].get("repeat_k", 0) > 0
                                                or force_repeat)}):
        runs = [r for r in rows if r["id"] == qid]
        if len(runs) <= 1:
            continue  # 重跑被 --limit 截断只剩单次时不出 pass^k
        ok = sum(1 for r in runs if _task_success(r))
        passk[qid] = {"runs": len(runs), "passed": ok,
                      "pass_rate": round(ok / len(runs), 4),
                      "stable": ok == len(runs) or ok == 0}

    # ── 题 42 定点验证（旧误拒答 badcase：未拒答且给出可溯源数字）──
    q42_ok = None
    q42_rows = [r for r in rows if r["id"] == Q42_ID]
    if q42_rows:
        r = q42_rows[0]
        ans_nums = J.extract_numbers(r["answer"])
        # 可溯源数字取自该题任一 run 的 contexts（primary 对应原始 record）
        q42_ctx_nums: list[float] = []
        for rec in records:
            if rec["id"] == Q42_ID:
                q42_ctx_nums = J.extract_numbers(J.contexts_to_text(rec.get("contexts")))
                break
        traceable = [n for n in ans_nums if J.is_traceable(n, q42_ctx_nums)]
        q42_ok = (not r["mis_refusal"]) and bool(traceable) and not r["error"]

    # ── 门禁（硬门禁：任一 false 即 suite 失败，不做加权平均）──
    gates = [
        {"name": "G1_幻觉率0%", "metric": "hallucination_count", "op": "==", "threshold": 0,
         "value": counts["hallucination"], "passed": counts["hallucination"] == 0, "hard": True,
         "detail": f"幻觉 {counts['hallucination']} / 判定分母 {judged_total} "
                   f"(needs_review {counts['needs_review']} 不计入), rate={hallucination_rate:.1%}"},
        {"name": "G2_误拒答数<=库级on臂", "metric": "mis_refusal_count", "op": "<=",
         "threshold": len(lib_misref_ids), "value": len(misref_ids),
         "passed": len(misref_ids) <= len(lib_misref_ids), "hard": True,
         "detail": f"chat={misref_ids} vs lib_on={lib_misref_ids}"},
        {"name": "G3_fidelity100%", "metric": "fidelity_fail_count", "op": "==", "threshold": 0,
         "value": len(fidelity_fail), "passed": not fidelity_fail, "hard": True,
         "detail": f"fidelity 失败题: {fidelity_fail or '无'}"},
        {"name": "定点_题42转正确", "metric": "q42_ok", "op": "==", "threshold": True,
         "value": q42_ok, "passed": bool(q42_ok) if q42_rows else None, "hard": True,
         "detail": ("本次运行未包含题 42，门禁挂起" if not q42_rows else
                    "题42未拒答且给出可溯源数字" if q42_ok else "题42仍误拒答或数字不可溯源")},
        {"name": "定点_题37-41派生数字一致", "metric": "recalc_fail_count", "op": "==",
         "threshold": 0, "value": len(calc_fail), "passed": not calc_fail, "hard": True,
         "detail": f"calculator 复算不一致题: {calc_fail or '无'}"},
        {"name": "关键题pass^k稳定", "metric": "min_pass_rate", "op": ">=", "threshold": 0.8,
         "value": min((p["pass_rate"] for p in passk.values()), default=None),
         "passed": all(p["pass_rate"] >= 0.8 for p in passk.values()) if passk else None,
         "hard": False,  # pass^k 是稳定性观测指标，先软门禁报告
         "detail": "; ".join(f"题{q}: {p['passed']}/{p['runs']}" for q, p in passk.items())
                   or "本次运行无 pass^k 题"},
    ]

    # ── 切片聚合（scenario / risk_level，定位"哪类任务退化"；只统计主跑记录）──
    def _slice(key: str) -> dict:
        out: dict[str, dict] = {}
        for r in primary:
            val = items_by_id[r["id"]].get(key, "uncategorized")
            s = out.setdefault(val, {"n": 0, "success": 0})
            s["n"] += 1
            if _task_success(r):
                s["success"] += 1
        for val, s in out.items():
            s["rate"] = round(s["success"] / s["n"], 4) if s["n"] else None
        return out

    slices = {"scenario": _slice("scenario"), "risk_level": _slice("risk_level")}

    # ── envelope 组装与落盘 ──
    # records 精简：contexts 等大字段不落盘（答案/判定/轨迹全保留）
    env = {
        "schema_version": "2.0",
        "meta": collect_meta(
            arms={"chat": "真实 StateGraph /chat 链路（KB_RETRY_LOOP__ENABLE=true）"},
            denominator="幻觉率分母 = 判定题（non_hallucination + hallucination），needs_review 不计",
            models={
                "answering_model": getattr(pipeline.run_config, "answering_model", None),
                "retry_eval_model": rl.eval_model,
                "retry_rewrite_model": rl.rewrite_model,
            },
            extra={"lib_on_baseline": {"total": len(lib_judged),
                                       "mis_refusal_ids": lib_misref_ids}},
        ),
        "layer": "L3",
        "suite": "l3_e2e",
        "metrics": {
            "L3": {
                "total": len(rows),
                "task_success_rate": round(len(task_success) / len(rows), 4)
                if rows else None,
                "hallucination_rate": round(hallucination_rate, 4),
                "mis_refusal_count": len(misref_ids),
                "mis_refusal_ids": misref_ids,
                "needs_review_count": counts.get("needs_review", 0),
                "fidelity_fail_count": len(fidelity_fail),
                "passk": passk,
                "human_gate": human_gate_stats,
            }
        },
        "records": [
            {
                **{k: r[k] for k in ("id", "repeat_i", "arm", "question", "judges",
                                     "verdict", "override_note", "mis_refusal",
                                     "fidelity_ok", "error", "answer", "trace",
                                     "duration_s")},
                # human_review 开启时保留自动裁决轨迹（挂起/逐次裁决）
                **({"human_gate": r["human_gate"]} if r.get("human_gate") else {}),
            }
            for r in rows
        ],
        "gates": gates,
        "slices": slices,
    }
    if run_dir is None:
        run_dir = new_run_dir("l3_e2e")
    path = write_envelope(run_dir, env)

    # 人工复核明细（沿用旧 agent_e2e_review.md 的用途：非正常项附答案全文）
    review_lines = ["# L3 端到端评测人工复核明细（/chat 臂）", ""]
    for r in rows:
        mark = ("幻觉" if r["verdict"] == "hallucination"
                else ("待复核" if r["verdict"] == "needs_review"
                      else ("误拒答" if r["mis_refusal"] else "正常")))
        review_lines.append(f"## 题 {r['id']}（第 {r['repeat_i'] + 1} 次）[{mark}] {r['question']}")
        review_lines.append(f"- 金标准: {items_by_id[r['id']].get('ground_truth', '')}")
        reasons = next((j.get("reasons") for j in r["judges"]
                        if j.get("name") == "traceability"), [])
        review_lines.append(f"- 判定理由: {'；'.join(reasons)}{r['override_note']}")
        review_lines.append(f"- fidelity: {r['fidelity_ok']} | 误拒答: {r['mis_refusal']}"
                            f" | 轨迹: {r['trace']['attempts']} 轮"
                            f"（forced_exit={r['trace']['forced_exit']}）")
        if r["verdict"] != "non_hallucination" or r["mis_refusal"]:
            review_lines.append(f"- 答案全文: {r['answer']}")
        review_lines.append("")
    with open(run_dir / "l3_e2e_review.md", "w", encoding="utf-8") as f:
        f.write("\n".join(review_lines))

    print(f"\n[l3_e2e] 幻觉判定: {counts}, 幻觉率 {hallucination_rate:.1%}")
    print(f"[l3_e2e] 误拒答: chat={misref_ids} vs lib_on={lib_misref_ids}")
    if passk:
        print(f"[l3_e2e] pass^k: "
              + ", ".join(f"题{q}: {p['passed']}/{p['runs']}" for q, p in passk.items()))
    all_pass = all(g["passed"] is not False for g in gates if g.get("hard", True))
    for g in gates:
        mark = ("PASS" if g["passed"] is True else
                "FAIL" if g["passed"] is False else "N/A")
        print(f"[{mark}] {g['name']} | {g['detail']}")
    print(f"[l3_e2e] 报告 -> {path}")
    env["_all_gates_passed"] = all_pass
    return env


def main() -> int:
    parser = argparse.ArgumentParser(description="L3 端到端 suite（/chat 臂，envelope v2.0）")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 题（0 表示全部）")
    parser.add_argument("--ids", type=str, default="", help="只跑指定 id（逗号分隔）")
    parser.add_argument("--force-repeat", type=int, default=0,
                        help="无视 repeat_k 标注，全部题强制重跑 N 次（冒烟 pass^k 路径用）")
    parser.add_argument("--run-dir", type=str, default="",
                        help="写入指定 run 目录（缺省自建 reports_v2/runs/<时间戳_l3_e2e>/）")
    args = parser.parse_args()
    ids = [int(x) for x in args.ids.split(",") if x.strip()] if args.ids else None
    run_dir = Path(args.run_dir) if args.run_dir else None
    env = run(limit=args.limit, ids=ids, force_repeat=args.force_repeat, run_dir=run_dir)
    return 0 if env.get("_all_gates_passed") else 1


if __name__ == "__main__":
    sys.exit(main())
