# -*- coding: utf-8 -*-
"""L3 召回 suite：检索-only Top-k 页码召回率（迁移自 eval_recall.py，行为不变）。

与 /chat 完全同源的检索入口（QuestionsProcessor.retrieve_question_contexts），
双臂（vector 单路向量 / hybrid 向量+LLM 重排）仅 llm_reranking 一个开关不同；
金标准为人工标注的页码（gold_pages.json，--init-gold 生成模板）。

新增：统一 envelope v2.0 + 硬门禁（hybrid 臂 hit@5 >= 0.70，历史实测 0.7407）。

用法（项目根目录执行，需 .env 与已建库，无需拉起 API 服务）：
    python scripts/eval/suite/l3_recall.py --init-gold     # 生成金标准标注模板
    python scripts/eval/suite/l3_recall.py                  # 双臂对比（默认）
    python scripts/eval/suite/l3_recall.py --limit 2        # 冒烟
    python scripts/eval/suite/l3_recall.py --run-dir <dir>
"""

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
EVAL_SCRIPTS_DIR: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EVAL_SCRIPTS_DIR))

import pandas as pd  # noqa: E402

from common.dataset import (DATA_ROOT, EVAL_DIR, load_dataset)  # noqa: E402
from common.env_meta import collect_meta  # noqa: E402
from common.report import new_run_dir, write_envelope  # noqa: E402

from src.pipeline import Pipeline, RunConfig  # noqa: E402

# 评测的 k 值列表（README 口径为 Top-5，附带 1/3 便于观察排序质量）
KS = [1, 3, 5]
# 硬门禁阈值：hybrid 臂 hit@5 下限（历史实测 0.7407）
HYBRID_HIT5_GATE = 0.70

# 臂定义说明（仅 llm_reranking 不同，其余字段保证两臂可比）
_ARM_NOTE = {
    "vector": "单路向量检索（llm_reranking=False）",
    "hybrid": "向量候选 + LLM 重排（llm_reranking=True，HybridRetriever）",
}

# 父文档目录（chunked_reports）：用于建立 file_name -> company_name 归属映射
DOCUMENTS_DIR = DATA_ROOT / "databases" / "chunked_reports"


def _match_companies(question: str, subset_rows: list[dict]) -> list[str]:
    """从问题文本提取公司名（按长度降序包含匹配，命中后移除避免重复计数）。"""
    names = sorted({(r.get("company_name") or "").strip() for r in subset_rows
                    if (r.get("company_name") or "").strip()}, key=len, reverse=True)
    found: list[str] = []
    text = question
    for name in names:
        if name in text:
            found.append(name)
            text = text.replace(name, "")
    return found


def init_gold_template(limit: int) -> None:
    """生成金标准页码标注模板（原 eval_recall.init_gold_template，行为不变）。"""
    records = load_dataset(limit=limit, with_gold=False)
    subset_path = DATA_ROOT / "subset.csv"
    if not subset_path.exists():
        raise FileNotFoundError(f"subset.csv 不存在: {subset_path}，无法预填公司信息。")
    try:
        df = pd.read_csv(subset_path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(subset_path, encoding="gbk")
    subset_rows = df.to_dict(orient="records")
    company_files: dict[str, list[str]] = {}
    for r in subset_rows:
        c = (r.get("company_name") or "").strip()
        fn = (r.get("file_name") or "").strip()
        if c and fn:
            company_files.setdefault(c, []).append(fn)

    template = []
    for rec in records:
        companies = _match_companies(rec.get("question", ""), subset_rows)
        template.append({
            "id": rec["id"],
            "question": rec.get("question", ""),
            "ground_truth": rec.get("ground_truth", ""),
            "companies": companies,
            "pdf_files": {c: company_files.get(c, []) for c in companies},
            # 人工标注：填入 {"公司名": [页码, ...]}，页码为 PDF 页序号
            "gold": {},
        })
        if not companies:
            print(f"[l3_recall] 警告：题目 {rec['id']} 未能匹配到公司名，请人工确认")

    gold_path = EVAL_DIR / "gold_pages.json"
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with open(gold_path, "w", encoding="utf-8") as f:
        json.dump(template, f, ensure_ascii=False, indent=2)
    print(f"[l3_recall] 金标准模板已生成: {gold_path}")
    print("[l3_recall] 请人工翻阅对应 PDF，把每题答案依据所在页码填入 gold 字段，例如：")
    print('        "gold": {"比亚迪": [57, 58]}（单公司题也可用简化格式 "pages": [57]）')


def _build_arm_configs(top_n: int) -> dict[str, RunConfig]:
    """构造各检索臂的 RunConfig（两臂除 llm_reranking 外完全一致）。"""
    base = RunConfig(
        parent_document_retrieval=True,   # 返回整页并按页去重，页码口径与可溯源引用一致
        top_n_retrieval=top_n,
        parallel_requests=1,              # 单题串行，避免重排触发限流
    )
    return {
        "vector": replace(base, llm_reranking=False),
        "hybrid": replace(base, llm_reranking=True, llm_reranking_sample_size=30),
    }


def _build_file_company_map() -> dict[str, str]:
    """扫描 chunked_reports 建立 file_name -> company_name 映射（结果归属判定用）。"""
    mapping: dict[str, str] = {}
    if not DOCUMENTS_DIR.exists():
        print(f"[l3_recall] 警告：文档目录不存在 {DOCUMENTS_DIR}，公司归属将全部退化为页码匹配")
        return mapping
    for path in DOCUMENTS_DIR.glob("*.json"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                doc = json.load(f)
            meta = doc.get("metainfo", {})
            if meta.get("file_name") and meta.get("company_name"):
                mapping[meta["file_name"]] = meta["company_name"]
        except Exception as e:
            print(f"[l3_recall] 警告：读取 {path.name} 失败（跳过）: {e}")
    print(f"[l3_recall] 文档归属映射：{len(mapping)} 份 chunked 报告")
    return mapping


def _company_hits_at_k(candidates: list[dict], company: str, gold_pages: list[int],
                       file_company_map: dict[str, str]) -> dict[int, bool]:
    """判定某公司在前 k 条候选中是否命中金标准页码（原 eval_recall 逻辑迁移）。"""
    if company == "_single_":
        scoped = candidates
    else:
        scoped = [r for r in candidates
                  if file_company_map.get(r.get("file_name", "")) == company]
        if not scoped:
            return {k: False for k in KS}
    pages_ranked = [r.get("page", 0) for r in scoped]
    return {k: any(p in gold_pages for p in pages_ranked[:k]) for k in KS}


def _question_hits(results: list[dict], gold: dict[str, list[int]],
                   file_company_map: dict[str, str]) -> dict[int, bool]:
    """题目级 hit@k：金标准中每家公司均需在前 k 条各自候选中命中页码。"""
    per_company = [_company_hits_at_k(results, c, pages, file_company_map)
                   for c, pages in gold.items()]
    return {k: all(h[k] for h in per_company) for k in KS}


def run(arm_names: list[str], top_n: int = 10, limit: int = 0,
         run_dir: Path | None = None) -> dict:
    """执行检索-only 评测，聚合 hit@k 并产出 envelope。"""
    if top_n < max(KS):
        raise ValueError(f"top_n（{top_n}）需 >= 最大 k 值（{max(KS)}）")
    records = load_dataset(limit=limit, with_gold=True)
    gold = {r["id"]: r["gold_pages"] for r in records if r.get("gold_pages")}
    pending = [r for r in records if r["id"] not in gold or not gold[r["id"]]]
    if pending:
        print(f"[l3_recall] 提示：{len(pending)} 题未标注金标准页码，仅记录检索结果不计入召回："
              f"{[r['id'] for r in pending]}")

    arm_configs = _build_arm_configs(top_n)
    file_company_map = _build_file_company_map()

    per_question: list[dict] = []
    arm_stats: dict[str, dict] = {}
    for arm in arm_names:
        if arm not in arm_configs:
            raise ValueError(f"未知臂名: {arm}（可选: {list(arm_configs)}）")
        cfg = arm_configs[arm]
        pipeline = Pipeline(DATA_ROOT, run_config=cfg)
        n_hit = {k: 0 for k in KS}
        n_valid = 0
        print(f"\n[l3_recall] ===== 臂 {arm}（{_ARM_NOTE.get(arm, '')}）开始检索，"
              f"共 {len(records)} 题 =====")
        for rec in records:
            qid, question = rec["id"], rec.get("question", "")
            entry = next((e for e in per_question if e["id"] == qid), None)
            if entry is None:
                entry = {"id": qid, "question": question,
                         "gold": gold.get(qid, {}), "arms": {}}
                per_question.append(entry)
            t0 = time.time()
            try:
                processor = pipeline._new_single_question_processor()
                results, _company, _is_comp, companies = \
                    processor.retrieve_question_contexts(question)
                top_pages: dict[str, list[int]] = {}
                for r in results[: max(KS)]:
                    c = file_company_map.get(r.get("file_name", ""), "_unknown_")
                    top_pages.setdefault(c, []).append(r.get("page", 0))
                arm_result: dict = {"top_pages": top_pages, "error": None,
                                    "companies_routed": companies or []}
                if qid in gold and gold[qid]:
                    hits = _question_hits(results, gold[qid], file_company_map)
                    arm_result.update({f"hit@{k}": hits[k] for k in KS})
                    n_valid += 1
                    for k in KS:
                        n_hit[k] += 1 if hits[k] else 0
                entry["arms"][arm] = arm_result
                print(f"[l3_recall] [{arm}] 题 {qid} 检索完成（{time.time() - t0:.1f}s），"
                      f"top 页码: {top_pages}")
            except Exception as e:
                entry["arms"][arm] = {"top_pages": {}, "error": str(e),
                                       "companies_routed": []}
                print(f"[l3_recall] [{arm}] 题 {qid} 检索失败: {e}")
        arm_stats[arm] = {
            "n_evaluated": n_valid,
            **{f"hit@{k}": n_hit[k] for k in KS},
            **{f"rate@{k}": (round(n_hit[k] / n_valid, 4) if n_valid else None) for k in KS},
        }
        print(f"[l3_recall] 臂 {arm} 汇总: " + ", ".join(
            f"hit@{k}={n_hit[k]}/{n_valid}" for k in KS))

    # 门禁：hybrid 臂 hit@5（参与臂含 hybrid 时才设门禁；分母 < 20 时挂起为观测值）
    gates = []
    hybrid_rate5 = arm_stats.get("hybrid", {}).get("rate@5")
    if "hybrid" in arm_stats and hybrid_rate5 is not None:
        n_valid = arm_stats["hybrid"].get("n_evaluated", 0)
        suspended = n_valid < 20
        gates.append({
            "name": "hybrid_hit@5>=0.70", "metric": "hybrid_rate@5", "op": ">=",
            "threshold": HYBRID_HIT5_GATE, "value": hybrid_rate5,
            "passed": None if suspended else hybrid_rate5 >= HYBRID_HIT5_GATE,
            "hard": True,
            "detail": (f"样本不足（n={n_valid}<20），门禁挂起，仅作冒烟观测"
                       if suspended else f"{arm_stats['hybrid']['hit@5']}/{n_valid}"),
        })

    env = {
        "schema_version": "2.0",
        "meta": collect_meta(
            arms={a: _ARM_NOTE.get(a, "") for a in arm_names},
            denominator="分母 = 已标注金标准页码且检索成功的题数",
            models={},
            extra={"top_n": top_n, "ks": KS,
                   "unannotated_ids": [r["id"] for r in pending]}),
        "layer": "L3",
        "suite": "l3_recall",
        "metrics": {"L3": arm_stats},
        "records": per_question,
        "gates": gates,
        "slices": {},
    }
    if run_dir is None:
        run_dir = new_run_dir("l3_recall")
    path = write_envelope(run_dir, env)
    print(f"\n[l3_recall] 报告 -> {path}")
    env["_all_gates_passed"] = all(g.get("passed") is not False for g in gates) if gates else True
    return env


def main() -> int:
    parser = argparse.ArgumentParser(description="L3 召回 suite（检索-only Top-k）")
    parser.add_argument("--init-gold", action="store_true",
                        help="生成金标准页码标注模板 data/eval/gold_pages.json 后退出")
    parser.add_argument("--arms", default="vector,hybrid",
                        help="参与的检索臂，逗号分隔（默认 vector,hybrid）")
    parser.add_argument("--top-n", type=int, default=10, help="每臂取前 N 条排序结果")
    parser.add_argument("--limit", type=int, default=0, help="只评测前 N 题（0 表示全部）")
    parser.add_argument("--run-dir", type=str, default="", help="写入指定 run 目录")
    args = parser.parse_args()

    if args.init_gold:
        init_gold_template(args.limit)
        return 0
    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arm_names:
        raise ValueError("--arms 不能为空")
    run_dir = Path(args.run_dir) if args.run_dir else None
    env = run(arm_names, args.top_n, args.limit, run_dir=run_dir)
    return 0 if env.get("_all_gates_passed") else 1


if __name__ == "__main__":
    sys.exit(main())
