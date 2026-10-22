# -*- coding: utf-8 -*-
"""
Before/After 误拒答率对比分析脚本。

Before：data/eval/results_retry_on.json（已有 on 臂：base_config + enable_retry_loop=True，
  旧 chunked_reports/ + 旧 vector_dbs/，无 adaptive_topk_ladder）
After：data/eval/results_v2_ladder.json（本次新跑：base_config + enable_retry_loop=True
  + adaptive_topk_ladder + chunked_reports_v2/ + vector_dbs_v2/）

两臂配置差异仅 (a) adaptive_topk_ladder 与 (b) 数据目录，均为本次改动，可合并归因。

误拒答判定：沿用 eval_hallucination.py 的 REFUSAL_RE 正则，答案命中拒答表述即误拒答。
注意：题 14/16/17 是"拒答类题"（金标准本身即"文档未披露"），正确拒答不计误拒答。

产物：
    data/eval/v2_compare_report.json    逐题对比 + 汇总指标
    控制台打印 Before/After 误拒答率、救回数、回归数

用法（项目根目录、no1 环境）：
    python scripts/eval/compare_v2.py                                # 默认对比 v2_ladder 臂
    python scripts/eval/compare_v2.py --after results_ladder_only.json   # 对比 ladder-only 臂
"""

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
EVAL_DIR = PROJECT_ROOT / "data" / "eval"
BEFORE_PATH = EVAL_DIR / "results_retry_on.json"
REPORT_DIR = EVAL_DIR

# 拒答表述特征（与 eval_hallucination.py 保持一致）
REFUSAL_RE = re.compile(
    r"不包含|未提及|未披露|没有(相关|披露|提供)|无法(获取|确定|回答|判断|说明)|"
    r"文档中未|资料中未|报告中未|暂无|未在.{0,12}?(披露|提供|提及)|未提供"
)
# 拒答类题：金标准本身即"文档未披露"，正确答案应当拒答，不计误拒答
REFUSAL_IDS = {14, 16, 17}


def is_refusal(answer: str) -> bool:
    """判断答案是否为拒答。"""
    if not answer:
        return True
    return bool(REFUSAL_RE.search(answer))


def main():
    # --after 指定 After 臂结果文件名（默认 v2_ladder），报告文件名同步派生
    parser = argparse.ArgumentParser(description="Before/After 误拒答率对比")
    parser.add_argument("--after", default="results_v2_ladder.json",
                        help="After 臂结果文件名（位于 data/eval/ 下）")
    args = parser.parse_args()
    after_path = EVAL_DIR / args.after
    # 报告文件名与 After 臂对齐，避免多份对比互相覆盖
    stem = args.after.replace("results_", "").replace(".json", "")
    report_path = REPORT_DIR / f"compare_{stem}_report.json"

    if not BEFORE_PATH.exists():
        print(f"[错误] Before 文件不存在: {BEFORE_PATH}")
        sys.exit(1)
    if not after_path.exists():
        print(f"[错误] After 文件不存在: {after_path}，请先运行对应的批量推理脚本")
        sys.exit(1)

    with open(BEFORE_PATH, encoding="utf-8") as f:
        before = {r["id"]: r for r in json.load(f)}
    with open(after_path, encoding="utf-8") as f:
        after = {r["id"]: r for r in json.load(f)}

    # 逐题对比
    details = []
    rescued = []  # Before 误拒答 -> After 正常作答（救回）
    regressed = []  # Before 正常作答 -> After 误拒答（回归）
    both_refusal = []  # 两臂都误拒答（未救回）
    both_correct = []  # 两臂都正常作答
    skipped_refusal_type = []  # 拒答类题，不计入统计

    for qid in sorted(before.keys()):
        if qid not in after:
            continue
        b = before[qid]
        a = after[qid]
        b_refusal = is_refusal(b.get("answer", ""))
        a_refusal = is_refusal(a.get("answer", ""))

        record = {
            "id": qid,
            "question": b.get("question", ""),
            "before_refusal": b_refusal,
            "after_refusal": a_refusal,
            "before_answer": b.get("answer", "")[:200],
            "after_answer": a.get("answer", "")[:200],
        }
        details.append(record)

        if qid in REFUSAL_IDS:
            skipped_refusal_type.append(qid)
            continue
        if b_refusal and a_refusal:
            both_refusal.append(qid)
        elif b_refusal and not a_refusal:
            rescued.append(qid)
        elif not b_refusal and a_refusal:
            regressed.append(qid)
        else:
            both_correct.append(qid)

    # 计算误拒答率（分母 = 30 题 - 3 拒答类题 = 27）
    valid_total = len(details) - len(skipped_refusal_type)
    before_refusal_count = sum(1 for d in details if d["before_refusal"] and d["id"] not in REFUSAL_IDS)
    after_refusal_count = sum(1 for d in details if d["after_refusal"] and d["id"] not in REFUSAL_IDS)
    before_rate = before_refusal_count / valid_total if valid_total else 0
    after_rate = after_refusal_count / valid_total if valid_total else 0

    report = {
        "before_arm": "results_retry_on.json (base_config + retry, 旧数据)",
        "after_arm": f"{args.after}",
        "valid_total": valid_total,
        "skipped_refusal_type": skipped_refusal_type,
        "before_refusal_count": before_refusal_count,
        "after_refusal_count": after_refusal_count,
        "before_refusal_rate": round(before_rate, 4),
        "after_refusal_rate": round(after_rate, 4),
        "rescued_ids": rescued,
        "regressed_ids": regressed,
        "both_refusal_ids": both_refusal,
        "both_correct_count": len(both_correct),
        "details": details,
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 控制台汇总
    print("=" * 60)
    print("Before/After 误拒答率对比")
    print("=" * 60)
    print(f"有效题目数（剔除拒答类题 {len(skipped_refusal_type)} 道）: {valid_total}")
    print(f"Before 误拒答: {before_refusal_count}/{valid_total} = {before_rate*100:.1f}%")
    print(f"After  误拒答: {after_refusal_count}/{valid_total} = {after_rate*100:.1f}%")
    print(f"变化: {before_rate*100:.1f}% -> {after_rate*100:.1f}% "
          f"({'↓' if after_rate < before_rate else '↑' if after_rate > before_rate else '='} "
          f"{abs(before_rate-after_rate)*100:.1f} 个百分点)")
    print()
    print(f"救回（Before 误拒答 -> After 正常）: {len(rescued)} 题 {rescued}")
    print(f"回归（Before 正常 -> After 误拒答）: {len(regressed)} 题 {regressed}")
    print(f"两臂均误拒答（未救回）: {len(both_refusal)} 题 {both_refusal}")
    print(f"两臂均正常: {len(both_correct)} 题")
    print()
    print(f"详细报告: {report_path}")


if __name__ == "__main__":
    main()
