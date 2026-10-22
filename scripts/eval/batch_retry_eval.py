# -*- coding: utf-8 -*-
"""
幻觉率双臂批量推理：测量"置信度评估 + 自动重试"对幻觉率的削减效果。

用途：补齐 README"评测结果"表中幻觉率一栏（18% -> 7%）的复现口径。
  - off 臂：base_config（enable_retry_loop=False），单趟生成，不做置信度校验；
  - on  臂：replace(base_config, enable_retry_loop=True)，低置信度时自动改写查询重试
    （库级链路 Pipeline._answer_with_retry_loop，与 README 架构图 RT 子图一致）。

两臂仅 enable_retry_loop 一个开关不同，其余检索/生成配置完全一致，保证幻觉率
差异可归因于重试机制本身。每题独立调用（无历史），与 RAGAS 回归的单题口径一致。

产物：data/eval/results_retry_off.json / results_retry_on.json，
  字段含 answer / contexts / relevant_pages / confidence / retry_metadata，
  供 eval_hallucination.py 判定幻觉并计算两臂幻觉率。

用法（项目根目录、no1 环境下执行，需已配置 .env 与建库）：
    python scripts/eval/batch_retry_eval.py                 # 双臂依次跑（off 先 on 后）
    python scripts/eval/batch_retry_eval.py --arms on       # 仅跑重试臂
    python scripts/eval/batch_retry_eval.py --limit 5       # 采样调试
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

# 双臂定义：仅 enable_retry_loop 不同，config_suffix 区分落盘文件名
ARM_CONFIGS = {
    "off": replace(base_config, config_suffix="_retry_off"),
    "on": replace(base_config, enable_retry_loop=True, config_suffix="_retry_on"),
}


def _load_dataset(limit: int) -> list[dict]:
    """读取评估数据集（data/eval/eval_dataset.json，30 题），limit > 0 时截取前 N 题。"""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"未找到评估数据集 {DATASET_PATH}，请先运行: python scripts/eval/build_eval_dataset.py"
        )
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)
    if limit and len(records) > limit:
        records = records[:limit]
    print(f"[retry_eval] 评估数据集: {len(records)} 条问题")
    return records


def _run_arm(arm: str, dataset: list[dict]) -> Path:
    """对单一臂批量推理，写出 results_retry_{arm}.json，返回输出路径。"""
    run_config = ARM_CONFIGS[arm]
    print(f"\n[retry_eval] 臂: {arm} (enable_retry_loop={run_config.enable_retry_loop})")
    pipeline = Pipeline(DATA_ROOT, run_config=run_config)

    results: list[dict] = []
    for item in tqdm(dataset, desc=f"[{arm}] 生成答案"):
        qid = item.get("id")
        question = item.get("question", "")
        record = {
            "id": qid,
            "question": question,
            "ground_truth": item.get("ground_truth", ""),
            "kind": item.get("kind", "string"),
        }
        try:
            # 单题独立调用（无历史），与 RAGAS 回归口径一致
            answer_dict, contexts = pipeline.answer_with_contexts(
                question, kind=record["kind"])
            record["answer"] = str(answer_dict.get("final_answer", ""))
            record["contexts"] = contexts
            record["relevant_pages"] = answer_dict.get("relevant_pages", [])
            record["references"] = answer_dict.get("references", [])
            record["prompt_tokens"] = answer_dict.get("prompt_tokens")
            record["completion_tokens"] = answer_dict.get("completion_tokens")
            # 重试臂附加字段：置信度与重试元数据（off 臂为空）
            record["confidence"] = answer_dict.get("confidence")
            record["retry_metadata"] = answer_dict.get("retry_metadata")
        except Exception as err:
            # 单条失败不中断整体流程，记录错误信息
            record["answer"] = ""
            record["contexts"] = []
            record["relevant_pages"] = []
            record["error"] = f"{type(err).__name__}: {err}"
            record["traceback"] = traceback.format_exc()
            print(f"\n[retry_eval] 臂 {arm} 问题 {qid} 失败: {err}")
        results.append(record)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    output_path = EVAL_DIR / f"results_retry_{arm}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[retry_eval] 臂 {arm} 完成 -> {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="幻觉率双臂批量推理（retry off / on）")
    parser.add_argument("--arms", default="off,on",
                        help="参与的臂，逗号分隔（默认 off,on，先 off 后 on）")
    parser.add_argument("--limit", type=int, default=0,
                        help="只跑前 N 题（0 表示全部 30 题）")
    args = parser.parse_args()

    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    invalid = [a for a in arm_names if a not in ARM_CONFIGS]
    if invalid:
        raise ValueError(f"未知臂: {invalid}，可选: {list(ARM_CONFIGS)}")

    dataset = _load_dataset(args.limit)
    t0 = time.time()
    for arm in arm_names:
        _run_arm(arm, dataset)
    print(f"\n[retry_eval] 全部臂完成，总耗时 {time.time() - t0:.1f} 秒")


if __name__ == "__main__":
    main()
