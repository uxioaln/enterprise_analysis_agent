# -*- coding: utf-8 -*-
"""数据集加载与公司名归一化（公共层唯一实现，替代三处复制）。

eval_dataset.json 每题字段（向后兼容：新增标注字段缺省时评测行为不变）：
    id / question / ground_truth / kind / expected_tool   既有字段
    validator           判分器名（traceability / recalc，缺省 traceability）
    validator_params    判分器参数（recalc: op / operands / target_unit）
    risk_level          风险等级切片字段（high / medium / low）
    must_mention        必需要点集合（收窄 needs_review 桶）
    scenario            场景切片字段（financial_indicator / refusal / ...）
    repeat_k            同题重跑次数（pass^k 标注，0 = 只跑一次）

gold_pages.json 按 id 合并进加载结果（字段 gold_pages，供召回类 suite 使用）。
"""

import csv
import json
import re
import sys
from pathlib import Path

# 项目根目录与关键路径（common -> eval -> scripts -> 项目根，共 4 级 parent）
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
EVAL_DIR: Path = PROJECT_ROOT / "data" / "eval"
DATA_ROOT: Path = PROJECT_ROOT / "data" / "stock_data"
DATASET_PATH: Path = EVAL_DIR / "eval_dataset.json"
GOLD_PATH: Path = EVAL_DIR / "gold_pages.json"
SUBSET_PATH: Path = DATA_ROOT / "subset.csv"

# ── /chat 输入契约：问题必须含英文双引号包裹的公司名，且引号内为库中标准短名 ──
# 逻辑与 scripts/eval/run_benchmark.py 的 _ensure_quoted_company 一致（三处复制合一）：
# 把"公司名+企业后缀"整段替换为引号包裹的 subset.csv 短名，保证 LLM 抽取的公司名
# 与库中 company_name 精确一致，否则检索层报 "No report found"。
_QUOTED_COMPANY_RE = re.compile(r'"[^"]{2,50}"')
_COMPANY_SUFFIX_RE = re.compile(r"(股份有限公司|有限责任公司|有限公司|集团)")


def load_company_names() -> list[str]:
    """从 subset.csv 读取公司名列（库中标准短名），用于给问题补英文双引号。"""
    if not SUBSET_PATH.exists():
        return []
    with open(SUBSET_PATH, "r", encoding="utf-8") as f:
        return [row["company_name"].strip() for row in csv.DictReader(f)
                if (row.get("company_name") or "").strip()]


def ensure_quoted_company(question: str, company_names: list[str]) -> str:
    """确保问题含英文双引号包裹的库中标准短名（/chat 接口校验要求）。

    已含引号则原样返回；否则将问题中"公司名+紧跟的企业后缀"整段替换为
    引号包裹的库中标准短名；同位置命中多个公司名时取更长者（更精确）；
    找不到公司名时原样返回（该题会因校验失败被记为 error）。
    """
    if _QUOTED_COMPANY_RE.search(question):
        return question
    best: tuple[int, int, str] | None = None  # (起始位置, 结束位置, 标准短名)
    for c in company_names:
        if not c:
            continue
        idx = question.find(c)
        if idx < 0:
            continue
        # 公司名后紧跟的企业后缀（如有）一并纳入替换范围
        m = _COMPANY_SUFFIX_RE.match(question, idx + len(c))
        end = m.end() if m else idx + len(c)
        # 取出现位置最靠前的；同位置取跨度更长的
        if best is None or idx < best[0] or (idx == best[0] and end > best[1]):
            best = (idx, end, c)
    if best is None:
        return question
    idx, end, company = best
    return question[:idx] + f'"{company}"' + question[end:]


def load_dataset(limit: int = 0, ids: list[int] | None = None,
                 with_gold: bool = True) -> list[dict]:
    """读取评测数据集，返回题目列表（含新标注字段，缺省字段自动补默认值）。

    limit > 0 时截取前 N 题；ids 非空时只保留指定 id（两者同时给出时先按 id
    过滤再截断）。with_gold 时把 gold_pages.json 按 id 合并进 gold_pages 字段。
    """
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"评测集不存在: {DATASET_PATH}")
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)
    if ids:
        wanted = set(ids)
        records = [r for r in records if r.get("id") in wanted]
    if limit and len(records) > limit:
        records = records[:limit]
    # 新标注字段补默认值（旧数据集无这些字段也不影响）
    for r in records:
        r.setdefault("validator", "traceability")
        r.setdefault("validator_params", {})
        r.setdefault("risk_level", "medium")
        r.setdefault("must_mention", [])
        r.setdefault("scenario", "uncategorized")
        r.setdefault("repeat_k", 0)
    if with_gold:
        gold = load_gold()
        for r in records:
            r["gold_pages"] = gold.get(r["id"])
    return records


def load_gold() -> dict[int, dict]:
    """读取金标准页码标注，返回 {题目 id: {"公司": [页码], ...}}。

    兼容两种标注格式（与 eval_recall._load_gold 一致）：
      1. 标准格式 {"id": 1, "gold": {"比亚迪": [57, 58]}}
      2. 简化格式 {"id": 1, "pages": [57, 58]}（归一化为 {"_single_": [57, 58]}）
    """
    if not GOLD_PATH.exists():
        return {}
    with open(GOLD_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    gold: dict[int, dict] = {}
    for entry in raw:
        qid = entry.get("id")
        if qid is None:
            continue
        if not entry.get("gold") and entry.get("pages"):
            gold[int(qid)] = {"_single_": [int(p) for p in entry["pages"]]}
        elif entry.get("gold"):
            gold[int(qid)] = {
                str(c): [int(p) for p in pages if p is not None]
                for c, pages in entry["gold"].items() if pages
            }
    return gold


def check_annotations(items: list[dict]) -> list[str]:
    """校验标注字段完整性，返回告警列表（缺 validator / expected_tool 等）。"""
    warns: list[str] = []
    missing_tool = [r["id"] for r in items if "expected_tool" not in r]
    if missing_tool:
        warns.append(f"缺少 expected_tool 标注的题: {missing_tool}")
    unknown_validator = [r["id"] for r in items
                         if r.get("validator") not in ("traceability", "recalc")]
    if unknown_validator:
        warns.append(f"validator 非法（仅支持 traceability/recalc）: {unknown_validator}")
    need_params = [r["id"] for r in items
                   if r.get("validator") == "recalc"
                   and not (r.get("validator_params") or {}).get("op")]
    if need_params:
        warns.append(f"recalc 题缺少 validator_params.op: {need_params}")
    repeat_items = {r["id"]: r.get("repeat_k", 0) for r in items
                    if r.get("repeat_k", 0) > 0}
    if repeat_items:
        warns.append(f"pass^k 重跑题（repeat_k）: {repeat_items}")
    return warns


# 保证 import common.dataset 时项目根目录可用（suite 脚本也会显式插入）
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
