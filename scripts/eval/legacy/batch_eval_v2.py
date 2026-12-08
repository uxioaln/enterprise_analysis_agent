# -*- coding: utf-8 -*-
"""
表格行列对齐 + top-K 自适应阶梯的 After 臂批量推理。

与已有 on 臂（scripts/eval/batch_retry_eval.py 的 results_retry_on.json）的关系：
  - Before（复用已有）：base_config + enable_retry_loop=True，旧 chunked_reports/ 旧 vector_dbs/
  - After（本脚本新跑）：base_config + enable_retry_loop=True + adaptive_topk_ladder，
    新 chunked_reports_v2/ 新 vector_dbs_v2/

两臂配置差异仅 (a) adaptive_topk_ladder 与 (b) 数据目录，均为本次"表格感知分块
+ top-K 自适应"改动，可合并归因。误拒答率口径沿用 eval_hallucination.py 的
"答案拒答（漏答，不计幻觉）"标签。

用法（项目根目录、no1 环境）：
    python scripts/eval/batch_eval_v2.py                 # 30 题全量
    python scripts/eval/batch_eval_v2.py --limit 5       # 采样调试

产物：
    data/eval/results_v2_ladder.json   逐题答案 + contexts + confidence + retry_metadata
"""

import argparse
import json
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

from tqdm import tqdm

# 定位项目根目录并加入 sys.path，保证 import src.* 生效
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import Pipeline, base_config  # noqa: E402

DATA_ROOT = PROJECT_ROOT / "data" / "stock_data"
EVAL_DIR = PROJECT_ROOT / "data" / "eval"
DATASET_PATH = EVAL_DIR / "eval_dataset.json"
OUTPUT_PATH = EVAL_DIR / "results_v2_ladder.json"

# v2 数据目录（阶段 2/3 产物）
CHUNKED_V2_DIR = DATA_ROOT / "databases" / "chunked_reports_v2"
VECTOR_DBS_V2_DIR = DATA_ROOT / "databases" / "vector_dbs_v2"

# After 臂配置：base_config + 重试 + top-K 阶梯
# 与已有 on 臂（base_config + enable_retry_loop=True）仅差 ladder + 数据目录
AFTER_CONFIG = replace(
    base_config,
    enable_retry_loop=True,
    adaptive_topk_ladder=[(30, 10), (50, 15), (80, 20)],
    config_suffix="_v2_ladder",
)


def _load_dataset(limit: int) -> list[dict]:
    """读取评估数据集（data/eval/eval_dataset.json，30 题），limit > 0 时截取前 N 题。"""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"未找到评估数据集 {DATASET_PATH}")
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)
    if limit and len(records) > limit:
        records = records[:limit]
    print(f"[v2_eval] 评估数据集: {len(records)} 条问题")
    return records


def main():
    parser = argparse.ArgumentParser(description="After 臂（v2 + ladder）批量推理")
    parser.add_argument("--limit", type=int, default=0, help="仅跑前 N 题（调试用）")
    args = parser.parse_args()

    # 前置检查：v2 数据目录必须存在
    if not CHUNKED_V2_DIR.exists():
        raise FileNotFoundError(
            f"未找到 {CHUNKED_V2_DIR}，请先运行: python scripts/rebuild_chunk_text.py"
        )
    if not VECTOR_DBS_V2_DIR.exists() or not list(VECTOR_DBS_V2_DIR.glob("*.faiss")):
        raise FileNotFoundError(
            f"未找到 {VECTOR_DBS_V2_DIR} 中的 faiss，请先运行: python scripts/rebuild_vector_dbs.py"
        )

    dataset = _load_dataset(args.limit)

    print(f"[v2_eval] 配置: enable_retry_loop={AFTER_CONFIG.enable_retry_loop}, "
          f"adaptive_topk_ladder={AFTER_CONFIG.adaptive_topk_ladder}")
    pipeline = Pipeline(DATA_ROOT, run_config=AFTER_CONFIG)
    # 覆写数据目录到 v2（After 臂专用），不影响 Pipeline 其他路径
    pipeline.paths.documents_dir = CHUNKED_V2_DIR
    pipeline.paths.vector_db_dir = VECTOR_DBS_V2_DIR
    print(f"[v2_eval] 数据目录: documents={CHUNKED_V2_DIR.name}, vector_dbs={VECTOR_DBS_V2_DIR.name}")

    results: list[dict] = []
    for item in tqdm(dataset, desc="[v2_ladder] 生成答案"):
        qid = item.get("id")
        question = item.get("question", "")
        record = {
            "id": qid,
            "question": question,
            "ground_truth": item.get("ground_truth", ""),
            "kind": item.get("kind", "string"),
        }
        try:
            # 单题独立调用（无历史），与 Before on 臂口径一致
            answer_dict, contexts = pipeline.answer_with_contexts(
                question, kind=record["kind"])
            record["answer"] = str(answer_dict.get("final_answer", ""))
            record["contexts"] = contexts
            record["relevant_pages"] = answer_dict.get("relevant_pages", [])
            record["references"] = answer_dict.get("references", [])
            record["prompt_tokens"] = answer_dict.get("prompt_tokens")
            record["completion_tokens"] = answer_dict.get("completion_tokens")
            record["confidence"] = answer_dict.get("confidence")
            record["retry_metadata"] = answer_dict.get("retry_metadata")
        except Exception as err:
            # 单条失败不中断整体流程
            record["answer"] = ""
            record["contexts"] = []
            record["relevant_pages"] = []
            record["error"] = f"{type(err).__name__}: {err}"
            record["traceback"] = traceback.format_exc()
            print(f"\n[v2_eval] 问题 {qid} 失败: {err}")
        results.append(record)
        # 每题后立即落盘，中断可恢复
        with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        time.sleep(0.1)  # 轻缓限速，避免 AGICTO 并发压力

    print(f"\n[v2_eval] 完成，共 {len(results)} 题，输出: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
