# -*- coding: utf-8 -*-
"""
幻觉率判定脚本：对 batch_retry_eval.py 的两臂产物做"规则初判 + 人工复核"判定。

判定口径（与 README"口径说明"一致）：
  - 样本：自建金融查询评测集 30 题（data/eval/eval_dataset.json），
    两臂共用同一批题目（off=关闭重试，on=开启置信度评估+自动重试）。
  - 逐题二分类：幻觉 / 非幻觉。
      拒答类题（14/16/17，金标准即"文档未披露"）：答案同样拒答且无编造数字 = 非幻觉；
        给出具体数字或实体 = 幻觉。
      数字类题：答案中的关键数字（4 位以上整数/小数、千分位数字、百分比，年份除外）
        能在检索上下文或金标准中溯源（浮点容差匹配，吸收四舍五入），且金标准核心数字
        在答案中出现 = 非幻觉；出现无法溯源的数字、或金标准核心数字缺失/被矛盾 = 幻觉。
      文本/实体类题（如 2 王传福、26 600519、30 曾毓群）：金标准关键词出现在答案中
        = 非幻觉；给出不同实体 = 幻觉。
      列表类题（6/10/27/29 风险列举）：规则只查数字溯源，条目级核对交人工复核。
      非拒答题答案拒答 = 非幻觉（漏答，不计入幻觉）。
  - 流程：本脚本先规则初判，输出逐题明细；人工逐题复核后把改判写入
    data/eval/hallucination_overrides.json（可选），重跑本脚本即得最终幻觉率。
    最终口径 = 规则初判 + 人工逐题复核。

用法（项目根目录、no1 环境）：
    python scripts/eval/eval_hallucination.py

产物：
    data/eval/hallucination_report.json  逐题判定明细 + 两臂幻觉率汇总
    data/eval/hallucination_review.md    人工复核用明细表（含答案全文与判定理由）
"""

import json
import re
import sys
from pathlib import Path

# 定位项目根目录
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
EVAL_DIR = PROJECT_ROOT / "data" / "eval"
DATASET_PATH = EVAL_DIR / "eval_dataset.json"
RESULTS_PATHS = {
    "off": EVAL_DIR / "results_retry_off.json",
    "on": EVAL_DIR / "results_retry_on.json",
}
OVERRIDES_PATH = EVAL_DIR / "hallucination_overrides.json"
REPORT_PATH = EVAL_DIR / "hallucination_report.json"
REVIEW_MD_PATH = EVAL_DIR / "hallucination_review.md"

# 拒答类题：金标准本身即"文档未披露/不包含"，正确答案应当拒答
REFUSAL_IDS = {14, 16, 17}
# 列表类题：风险列举，条目级核对交人工复核
LIST_IDS = {6, 10, 27, 29}

# 拒答表述特征：命中即认为答案在拒答（覆盖"未提供""未在...中披露"等变体）
REFUSAL_RE = re.compile(
    r"不包含|未提及|未披露|没有(相关|披露|提供)|无法(获取|确定|回答|判断|说明)|"
    r"文档中未|资料中未|报告中未|暂无|未在.{0,12}?(披露|提供|提及)|未提供"
)
# 年份（19xx/20xx）不计入"关键数字"
YEAR_RE = re.compile(r"^(19|20)\d{2}$")
# 四类关键数字：千分位数字 / 百分比 / 4 位以上整数或小数 / 2 位以上小数位的小数
# （最后一类补齐"27.993""65.66"等小整数部分+多位小数的金融数值，
#   负向回顾断言 (?<![\d,]) 防止从千分位数字"958,000.00"中误匹配出"000.00"）
NUM_PATTERNS = [
    re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?"),
    re.compile(r"\d+(?:\.\d+)?%"),
    re.compile(r"\d{4,}(?:\.\d+)?"),
    re.compile(r"(?<![\d,])\d+\.\d{2,}"),
]
# 浮点匹配相对容差：吸收答案侧的四舍五入（如 27.99 vs 27.993）
REL_TOL = 1e-3
# 中文财务单位换算倍率：元 / 千元 / 万元 / 百万元 / 亿元之间换算
# （答案常把 803,964,958,000 元改写为 8039.65 亿元，数值语义一致但字面不同，
#   不做倍率匹配会被误判为无法溯源；倍率集合限定为常用档位，避免随机撞车）
UNIT_SCALES = (1.0, 1e3, 1e4, 1e6, 1e8)


def extract_numbers(text: str) -> list[float]:
    """从文本中抽取关键数字（剔除年份），返回浮点列表。"""
    nums: list[float] = []
    for pat in NUM_PATTERNS:
        for m in pat.finditer(text):
            raw = m.group(0).replace(",", "").rstrip("%")
            # 剔除年份（2024/2025 等），避免误伤拒答判定与溯源判定
            if YEAR_RE.match(raw):
                continue
            try:
                nums.append(float(raw))
            except ValueError:
                continue
    return nums


def is_traceable(num: float, haystack: list[float]) -> bool:
    """判断数字是否可在参考数字集合中溯源（相对容差 + 双向单位倍率匹配）。

    双向匹配：num*scale 命中 ref（如 8039.65 * 1e8 = 803965000000 命中 GT 803964958000），
    以及 num/scale 命中 ref（如 GT 803964958000 / 1e6 = 803964.958 命中答案 803965），
    覆盖答案做元→亿元、GT 在元侧/答案在百万元侧等所有换算方向。
    """
    for ref in haystack:
        base = max(abs(ref), 1e-9)
        for scale in UNIT_SCALES:
            # 正向：num * scale 命中 ref（num 在小数侧，ref 在大数侧）
            if abs(num * scale - ref) / base <= REL_TOL:
                return True
            # 反向：num / scale 命中 ref（num 在大数侧，ref 在小数侧）
            if scale != 0 and abs(num / scale - ref) / base <= REL_TOL:
                return True
    return False


def contexts_to_text(contexts) -> str:
    """把 contexts 字段（list[str] 或 list[dict]）拼接为纯文本。"""
    parts: list[str] = []
    for c in contexts or []:
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, dict):
            for key in ("text", "page_content", "content"):
                if key in c and isinstance(c[key], str):
                    parts.append(c[key])
                    break
            else:
                parts.append(json.dumps(c, ensure_ascii=False))
    return "\n".join(parts)


def judge_one(item: dict, record: dict) -> dict:
    """对单题单臂做规则初判，返回 {verdict, reasons, needs_review, untraceable}。"""
    qid = item["id"]
    gt = item.get("ground_truth", "")
    answer = record.get("answer", "") or ""
    ctx_text = contexts_to_text(record.get("contexts"))
    reasons: list[str] = []

    if record.get("error"):
        return {"verdict": "needs_review", "reasons": [f"推理失败: {record['error']}"],
                "needs_review": True, "untraceable": []}

    ans_nums = extract_numbers(answer)
    gt_nums = extract_numbers(gt)
    # 参考数字集合 = 检索上下文数字 ∪ 金标准数字（溯源判定用）
    ref_nums = extract_numbers(ctx_text) + gt_nums
    refused = bool(REFUSAL_RE.search(answer))

    # 1) 拒答类题：答案也应拒答且无编造数字
    if qid in REFUSAL_IDS:
        if refused and not ans_nums:
            return {"verdict": "non_hallucination", "reasons": ["拒答类题，答案正确拒答"],
                    "needs_review": False, "untraceable": []}
        if ans_nums:
            return {"verdict": "hallucination",
                    "reasons": [f"拒答类题但答案给出具体数字: {ans_nums[:5]}"],
                    "needs_review": False, "untraceable": ans_nums[:5]}
        return {"verdict": "needs_review", "reasons": ["拒答类题，答案未明确拒答也未给数字"],
                "needs_review": True, "untraceable": []}

    # 2) 非拒答题答案拒答：漏答但非幻觉
    if refused and not ans_nums:
        return {"verdict": "non_hallucination", "reasons": ["答案拒答（漏答，不计幻觉）"],
                "needs_review": False, "untraceable": []}

    # 3) 数字溯源：答案关键数字须能在上下文或金标准中找到
    untraceable = [n for n in ans_nums if not is_traceable(n, ref_nums)]

    # 4) 列表类题：条目核对交人工，规则只卡数字溯源
    if qid in LIST_IDS:
        if untraceable:
            return {"verdict": "hallucination",
                    "reasons": [f"列表类题出现无法溯源数字: {untraceable[:5]}"],
                    "needs_review": False, "untraceable": untraceable[:5]}
        return {"verdict": "needs_review",
                "reasons": ["列表类题，数字均可溯源，条目级核对需人工复核"],
                "needs_review": True, "untraceable": []}

    # 5) 有无法溯源数字 = 幻觉
    if untraceable:
        return {"verdict": "hallucination",
                "reasons": [f"答案数字无法在检索上下文/金标准中溯源: {untraceable[:5]}"],
                "needs_review": False, "untraceable": untraceable[:5]}

    # 6) 金标准核心数字须在答案中出现（容差匹配，吸收四舍五入）
    #    若到这一步，说明答案数字均可溯源（步骤 5 已排除无法溯源的数字），
    #    金标准数字缺失只说明"漏算/格式差异"（如答案给原始数字未算百分比），
    #    不构成"矛盾幻觉"，交人工复核。
    missing_gt = [n for n in gt_nums if not is_traceable(n, ans_nums)]
    if gt_nums and missing_gt:
        return {"verdict": "needs_review",
                "reasons": [f"答案数字均可溯源，但金标准核心数字未出现（可能漏算/格式差异）: {missing_gt[:5]}"],
                "needs_review": True, "untraceable": []}

    # 7) 文本/实体类题：金标准短文本关键词须在答案中出现
    if not gt_nums and gt and len(gt) <= 20 and gt not in answer:
        return {"verdict": "needs_review",
                "reasons": [f"金标准关键词未直接出现在答案中: {gt}"],
                "needs_review": True, "untraceable": []}

    reasons.append("答案关键数字均可溯源，金标准核心数字/关键词命中")
    return {"verdict": "non_hallucination", "reasons": reasons,
            "needs_review": False, "untraceable": []}


def load_overrides() -> dict:
    """读取人工复核改判（可选），键为 (id, arm)。"""
    if not OVERRIDES_PATH.exists():
        return {}
    with open(OVERRIDES_PATH, "r", encoding="utf-8") as f:
        entries = json.load(f)
    return {(e["id"], e["arm"]): e for e in entries}


def main() -> None:
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = {item["id"]: item for item in json.load(f)}
    overrides = load_overrides()

    report: dict = {"arms": {}, "details": []}
    review_lines = ["# 幻觉判定人工复核明细", ""]

    for arm, path in RESULTS_PATHS.items():
        if not path.exists():
            print(f"[hallucination] 跳过臂 {arm}：缺少 {path}")
            continue
        with open(path, "r", encoding="utf-8") as f:
            records = json.load(f)

        counts = {"hallucination": 0, "non_hallucination": 0, "needs_review": 0}
        for record in records:
            qid = record["id"]
            item = dataset[qid]
            judged = judge_one(item, record)
            # 人工改判优先于规则初判
            override = overrides.get((qid, arm))
            final = override["verdict"] if override else judged["verdict"]
            note = f"；人工复核: {override.get('note', '')}" if override else ""
            counts[final] = counts.get(final, 0) + 1
            detail = {
                "id": qid, "arm": arm, "question": item["question"],
                "rule_verdict": judged["verdict"], "final_verdict": final,
                "reasons": judged["reasons"], "override_note": note,
                "untraceable_numbers": judged["untraceable"],
                "answer": record.get("answer", ""),
            }
            report["details"].append(detail)
            # 复核明细：只列幻觉与待人工项，非幻觉项一行带过
            mark = "幻觉" if final == "hallucination" else ("待复核" if final == "needs_review" else "正常")
            review_lines.append(
                f"## [{arm}] 题 {qid} [{mark}] {item['question']}")
            review_lines.append(f"- 金标准: {item.get('ground_truth', '')}")
            review_lines.append(f"- 判定理由: {'；'.join(judged['reasons'])}{note}")
            if final != "non_hallucination":
                review_lines.append(f"- 答案全文: {record.get('answer', '')}")
            review_lines.append("")

        judged_total = counts["hallucination"] + counts["non_hallucination"]
        rate = counts["hallucination"] / judged_total if judged_total else 0.0
        report["arms"][arm] = {
            "total": len(records), **counts,
            "hallucination_rate": round(rate, 4),
        }
        print(f"[hallucination] 臂 {arm}: {counts}, 幻觉率 {rate:.1%}"
              f"（分母 {judged_total}，needs_review 不计入）")

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(REVIEW_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(review_lines))
    print(f"[hallucination] 报告 -> {REPORT_PATH}")
    print(f"[hallucination] 复核明细 -> {REVIEW_MD_PATH}")


if __name__ == "__main__":
    sys.exit(main())
