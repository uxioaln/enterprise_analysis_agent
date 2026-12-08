# -*- coding: utf-8 -*-
"""判分器注册表（确定性检查优先，LLM 判官与人工改判作为链尾可插拔层）。

判分器统一返回结构：
    {"name": 判分器名, "passed": True/False/None, "reasons": [str], ...}
passed=None 表示该题不适用/待人工复核（不计入门禁分母）。

已收敛的判分器（此前散落在 eval_hallucination / agent_e2e_eval / eval_tool_routing）：
    traceability  规则初判（数字溯源含单位倍率 + 拒答类/列表类/实体类分支）
                  <- eval_hallucination.judge_one
    recalc        calculator 派生数字复算（容差溯源）
                  <- agent_e2e_eval._calc_expected_ok
    fidelity      best-answer fidelity（最终答案关键数字集合 == 最优轮 answer_digest）
                  <- agent_e2e_eval._fidelity_ok
    mis_refusal   误拒答（非拒答类题答案命中拒答特征）
                  <- agent_e2e_eval._is_mis_refusal
    must_mention  必需要点命中（字面包含或数字容差匹配，收窄 needs_review 桶）

人工改判（hallucination_overrides.json）优先于规则初判：verdict 覆盖 traceability
结论，mis_refusal 字段可校准误拒答正则误报（缺省不改）。
"""

import json
import re
from pathlib import Path

EVAL_DIR: Path = Path(__file__).resolve().parents[3] / "data" / "eval"
OVERRIDES_PATH: Path = EVAL_DIR / "hallucination_overrides.json"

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
# 四类关键数字：千分位 / 百分比 / 4 位以上整数或小数 / 2 位以上小数位的小数
# （负向回顾断言 (?<![\d,]) 防止从千分位数字"958,000.00"中误匹配出"000.00"）
NUM_PATTERNS = [
    re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?"),
    re.compile(r"\d+(?:\.\d+)?%"),
    re.compile(r"\d{4,}(?:\.\d+)?"),
    re.compile(r"(?<![\d,])\d+\.\d{2,}"),
]
# 浮点匹配相对容差：吸收答案侧的四舍五入（如 27.99 vs 27.993）
REL_TOL = 1e-3
# 中文财务单位换算倍率：元 / 千元 / 万元 / 百万元 / 亿元之间换算
UNIT_SCALES = (1.0, 1e3, 1e4, 1e6, 1e8)


def extract_numbers(text: str) -> list[float]:
    """从文本中抽取关键数字（剔除年份），返回浮点列表。"""
    nums: list[float] = []
    for pat in NUM_PATTERNS:
        for m in pat.finditer(text):
            raw = m.group(0).replace(",", "").rstrip("%")
            if YEAR_RE.match(raw):
                continue
            try:
                nums.append(float(raw))
            except ValueError:
                continue
    return nums


def is_traceable(num: float, haystack: list[float]) -> bool:
    """判断数字是否可在参考数字集合中溯源（相对容差 + 双向单位倍率匹配）。

    双向匹配：num*scale 命中 ref（如 8039.65 * 1e8 = 803965000000 命中 GT），
    以及 num/scale 命中 ref，覆盖答案做元→亿元、GT 在元侧/答案在百万元侧等方向。
    """
    for ref in haystack:
        base = max(abs(ref), 1e-9)
        for scale in UNIT_SCALES:
            if abs(num * scale - ref) / base <= REL_TOL:
                return True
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


# --------------------------------------------------------------------------- #
# 判分器实现
# --------------------------------------------------------------------------- #

def judge_traceability(item: dict, record: dict) -> dict:
    """规则初判（原 eval_hallucination.judge_one，逐字迁移）：幻觉 / 非幻觉 / 待复核。

    口径：数字类题答案关键数字须能在检索上下文或金标准中溯源（浮点容差 +
    单位倍率）且金标准核心数字在答案中出现；拒答类题答案同样应拒答；
    文本/实体类题金标准关键词须在答案中出现；列表类题条目核对交人工。
    """
    qid = item["id"]
    gt = item.get("ground_truth", "")
    answer = record.get("answer", "") or ""
    ctx_text = contexts_to_text(record.get("contexts"))
    reasons: list[str] = []

    if record.get("error"):
        return {"name": "traceability", "verdict": "needs_review",
                "passed": None, "reasons": [f"推理失败: {record['error']}"],
                "untraceable": []}

    ans_nums = extract_numbers(answer)
    gt_nums = extract_numbers(gt)
    # 参考数字集合 = 检索上下文数字 ∪ 金标准数字（溯源判定用）
    ref_nums = extract_numbers(ctx_text) + gt_nums
    refused = bool(REFUSAL_RE.search(answer))

    # 1) 拒答类题：答案也应拒答且无编造数字
    if qid in REFUSAL_IDS:
        if refused and not ans_nums:
            return {"name": "traceability", "verdict": "non_hallucination",
                    "passed": True, "reasons": ["拒答类题，答案正确拒答"],
                    "untraceable": []}
        if ans_nums:
            return {"name": "traceability", "verdict": "hallucination",
                    "passed": False,
                    "reasons": [f"拒答类题但答案给出具体数字: {ans_nums[:5]}"],
                    "untraceable": ans_nums[:5]}
        return {"name": "traceability", "verdict": "needs_review", "passed": None,
                "reasons": ["拒答类题，答案未明确拒答也未给数字"], "untraceable": []}

    # 2) 非拒答题答案拒答：漏答但非幻觉
    if refused and not ans_nums:
        return {"name": "traceability", "verdict": "non_hallucination",
                "passed": True, "reasons": ["答案拒答（漏答，不计幻觉）"],
                "untraceable": []}

    # 3) 数字溯源：答案关键数字须能在上下文或金标准中找到
    untraceable = [n for n in ans_nums if not is_traceable(n, ref_nums)]

    # 4) 列表类题：条目核对交人工，规则只卡数字溯源
    if qid in LIST_IDS:
        if untraceable:
            return {"name": "traceability", "verdict": "hallucination",
                    "passed": False,
                    "reasons": [f"列表类题出现无法溯源数字: {untraceable[:5]}"],
                    "untraceable": untraceable[:5]}
        return {"name": "traceability", "verdict": "needs_review", "passed": None,
                "reasons": ["列表类题，数字均可溯源，条目级核对需人工复核"],
                "untraceable": []}

    # 5) 有无法溯源数字 = 幻觉
    if untraceable:
        return {"name": "traceability", "verdict": "hallucination", "passed": False,
                "reasons": [f"答案数字无法在检索上下文/金标准中溯源: {untraceable[:5]}"],
                "untraceable": untraceable[:5]}

    # 6) 金标准核心数字须在答案中出现（缺失只说明漏算/格式差异，交人工复核）
    missing_gt = [n for n in gt_nums if not is_traceable(n, ans_nums)]
    if gt_nums and missing_gt:
        return {"name": "traceability", "verdict": "needs_review", "passed": None,
                "reasons": [f"答案数字均可溯源，但金标准核心数字未出现（可能漏算/格式差异）: "
                            f"{missing_gt[:5]}"],
                "untraceable": []}

    # 7) 文本/实体类题：金标准短文本关键词须在答案中出现
    if not gt_nums and gt and len(gt) <= 20 and gt not in answer:
        return {"name": "traceability", "verdict": "needs_review", "passed": None,
                "reasons": [f"金标准关键词未直接出现在答案中: {gt}"],
                "untraceable": []}

    reasons.append("答案关键数字均可溯源，金标准核心数字/关键词命中")
    return {"name": "traceability", "verdict": "non_hallucination", "passed": True,
            "reasons": reasons, "untraceable": []}


def judge_mis_refusal(item: dict, record: dict, override: dict | None = None) -> dict:
    """误拒答判定（原 agent_e2e_eval._is_mis_refusal）：非拒答类题答案命中拒答特征。

    overrides 条目的 mis_refusal 字段可人工校准正则误报（false = 误报剔除）。
    """
    qid = item["id"]
    misref = qid not in REFUSAL_IDS and bool(REFUSAL_RE.search(record.get("answer", "") or ""))
    note = ""
    if override is not None and "mis_refusal" in override:
        misref = bool(override["mis_refusal"])
        note = "（人工校准）"
    return {"name": "mis_refusal", "passed": not misref,
            "reasons": [f"误拒答判定{note}: {misref}"], "mis_refusal": misref}


def judge_fidelity(record: dict) -> dict:
    """best-answer fidelity（原 agent_e2e_eval._fidelity_ok）：
    最终答案关键数字集合 == 最优轮 answer_digest。"""
    from src.retry_policy import extract_key_numbers  # 延迟导入避免加载链

    meta = record.get("retry_metadata") or {}
    rounds = meta.get("rounds") or []
    if not rounds:
        return {"name": "fidelity", "passed": True,
                "reasons": ["无重试轮次（enable_retry 未生效或首轮直出）"]}
    best = max(rounds, key=lambda r: (r.get("confidence") or {}).get("overall", 0.0))
    final_digest = extract_key_numbers(record.get("answer", ""))
    best_digest = best.get("answer_digest")
    ok = final_digest == best_digest
    return {"name": "fidelity", "passed": ok,
            "reasons": [f"final={final_digest}, best(attempt {best.get('attempt')})={best_digest}"]}


def judge_recalc(item: dict, record: dict) -> dict:
    """calculator 派生数字复算（原 agent_e2e_eval._calc_expected_ok）：
    答案数字须包含 src.calculator 复算出的派生值（浮点容差溯源）。"""
    from src.calculator import calculate  # 延迟导入避免加载链

    params = item.get("validator_params") or {}
    op, operands, target_unit = params["op"], params["operands"], params.get("target_unit")
    expected = float(calculate(op, operands, target_unit)["value"])
    ans_nums = extract_numbers(record.get("answer", ""))
    ok = is_traceable(expected, ans_nums)
    return {"name": "recalc", "passed": ok,
            "reasons": [f"expected={expected}, answer_nums={ans_nums[:8]}"]}


def judge_must_mention(item: dict, record: dict) -> dict:
    """必需要点命中：token 字面包含于答案，或（可解析为数字时）容差溯源命中。

    用途：traceability 判为 needs_review（金标准核心数字/关键词未直接出现）时，
    must_mention 全命中即可改判非幻觉，收窄 needs_review 桶。
    """
    tokens = item.get("must_mention") or []
    if not tokens:
        return {"name": "must_mention", "passed": None, "reasons": ["无必需要点标注"],
                "hits": []}
    answer = record.get("answer", "") or ""
    ans_nums = extract_numbers(answer)
    hits, misses = [], []
    for token in tokens:
        if token in answer:
            hits.append(token)
            continue
        # 数字类 token：去千分位/百分号后按容差匹配（吸收 27.99 vs 27.993 类差异）
        try:
            num = float(token.replace(",", "").rstrip("%"))
        except ValueError:
            num = None
        if num is not None and is_traceable(num, ans_nums):
            hits.append(token)
        else:
            misses.append(token)
    return {"name": "must_mention", "passed": not misses,
            "reasons": [f"命中 {hits} / 缺失 {misses}"], "hits": hits, "misses": misses}


# --------------------------------------------------------------------------- #
# 人工改判（链尾可插拔层）
# --------------------------------------------------------------------------- #

def load_overrides() -> dict:
    """读取人工复核改判（可选），键为 (id, arm)。"""
    if not OVERRIDES_PATH.exists():
        return {}
    with open(OVERRIDES_PATH, "r", encoding="utf-8") as f:
        entries = json.load(f)
    return {(e["id"], e["arm"]): e for e in entries}


def apply_override(judged: dict, override: dict | None) -> tuple[dict, str]:
    """人工改判优先于规则初判：verdict 覆盖 traceability 结论，返回 (结果, 备注)。

    passed 随 verdict 同步改写（hallucination=False / non_hallucination=True /
    needs_review=None），保持门禁分母口径与旧脚本一致。
    """
    if override is None:
        return judged, ""
    verdict = override.get("verdict")
    if verdict:
        judged = dict(judged)
        judged["verdict"] = verdict
        judged["passed"] = {"hallucination": False, "non_hallucination": True}.get(verdict)
        judged["reasons"] = judged.get("reasons", []) + ["（人工改判）"]
    note = f"人工复核: {override.get('note', '')}" if override else ""
    return judged, note


# 判分器注册表：suite 按 dataset 的 validator 字段分发（确定性优先）
JUDGES = {
    "traceability": judge_traceability,
    "recalc": judge_recalc,
}
