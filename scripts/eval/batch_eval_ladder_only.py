# -*- coding: utf-8 -*-
"""
ladder-only 评测：仅启用 top-K 自适应阶梯，沿用原始 chunked_reports/ 与 vector_dbs/。

与已有两臂的关系：
  - Before on 臂（复用 results_retry_on.json）：base_config + enable_retry_loop=True，
    原始数据，ladder=None，误拒答率 7.4%（2/27）
  - v2 + ladder 臂（results_v2_ladder.json）：base_config + retry + ladder，
    v2 数据（text 已改为行列对齐），误拒答率 22.2%（6/27），已判定 text 改动为负效果
  - ladder-only 臂（本脚本新跑）：base_config + retry + ladder，
    原始数据（chunked_reports/、vector_dbs/），用于分离 ladder 的独立增益

设计动机：v2 + ladder 的回归根因是 v2 text（行列对齐稀释 query 关键词）拖累 embedding
召回。ladder 的增益是否独立存在，必须在原数据上重跑才能判定。本臂结果与 Before on 臂
仅差 adaptive_topk_ladder 一个开关，可直接归因。

用法（项目根目录、no1 环境）：
    python scripts/eval/batch_eval_ladder_only.py                 # 30 题全量
    python scripts/eval/batch_eval_ladder_only.py --limit 5       # 采样调试

产物：
    data/eval/results_ladder_only.json   逐题答案 + contexts + confidence + retry_metadata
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
OUTPUT_PATH = EVAL_DIR / "results_ladder_only.json"

# ladder-only 配置：base_config + 重试 + top-K 阶梯
# 与 Before on 臂（base_config + enable_retry_loop=True）仅差 ladder 一个开关
LADDER_ONLY_CONFIG = replace(
    base_config,
    enable_retry_loop=True,
    adaptive_topk_ladder=[(30, 10), (50, 15), (80, 20)],
    config_suffix="_ladder_only",
)


def _load_dataset(limit: int) -> list[dict]:
    """读取评估数据集（data/eval/eval_dataset.json，30 题），limit > 0 时截取前 N 题。"""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"未找到评估数据集 {DATASET_PATH}")
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)
    if limit and len(records) > limit:
        records = records[:limit]
    print(f"[ladder_only] 评估数据集: {len(records)} 条问题")
    return records


def main():
    parser = argparse.ArgumentParser(description="ladder-only（原数据 + 阶梯）批量推理")
    parser.add_argument("--limit", type=int, default=0, help="仅跑前 N 题（调试用）")
    args = parser.parse_args()

    dataset = _load_dataset(args.limit)

    print(f"[ladder_only] 配置: enable_retry_loop={LADDER_ONLY_CONFIG.enable_retry_loop}, "
          f"adaptive_topk_ladder={LADDER_ONLY_CONFIG.adaptive_topk_ladder}")
    # 不覆写 documents_dir / vector_db_dir，沿用 base_config 默认路径（原数据）
    pipeline = Pipeline(DATA_ROOT, run_config=LADDER_ONLY_CONFIG)
    print(f"[ladder_only] 数据目录: documents={pipeline.paths.documents_dir.name}, "
          f"vector_dbs={pipeline.paths.vector_db_dir.name}")

    results: list[dict] = []
    for item in tqdm(dataset, desc="[ladder_only] 生成答案"):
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
            print(f"\n[ladder_only] 问题 {qid} 失败: {err}")
        results.append(record)
        # 每题后立即落盘，中断可恢复
        with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        time.sleep(0.1)  # 轻缓限速，避免 AGICTO 并发压力

    print(f"\n[ladder_only] 完成，共 {len(results)} 题，输出: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
