# -*- coding: utf-8 -*-
"""L2 轨迹层 suite：消费 L3 envelope 中的 retry_metadata.rounds，零成本出轨迹指标。

不重跑 LLM：直接读取同 run（或 latest）的 l3_e2e envelope 的 records.trace：
    - 平均 attempts（重试轮次）、forced_exit 率（置信度未达标被迫退出的比例）
    - 改写策略分布（expand / refine / decompose / rephrase）
    - 重复检索率（跨轮 query 归一化后重复出现，说明改写没有带来新信息）

定位诉求：L3 幻觉率 / 任务成功率退化时，先看本层判断"哪一步出错"——
attempts 升高 + forced_exit 升高 = 检索质量或改写质量退化。

用法（项目根目录执行）：
    python scripts/eval/suite/l2_trajectory.py --run-dir <dir>   # 读指定 run 的 l3_e2e
    python scripts/eval/suite/l2_trajectory.py                   # 读 reports_v2/latest
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
EVAL_SCRIPTS_DIR: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EVAL_SCRIPTS_DIR))

from common.env_meta import collect_meta  # noqa: E402
from common.report import LATEST_DIR, new_run_dir, read_envelope, write_envelope  # noqa: E402

# query 归一化：去空白与标点后比较，判断跨轮重复检索
_QUERY_STRIP_RE = re.compile(r"[\s，。、；？！\"'（）()【】\[\]:：,\.]+")


def _normalize_query(q: str) -> str:
    return _QUERY_STRIP_RE.sub("", q or "")


def run(run_dir: Path | None = None, out_run_dir: Path | None = None) -> dict:
    """读取 L3 envelope 计算轨迹指标；run_dir 缺省用 reports_v2/latest。"""
    source = run_dir or LATEST_DIR
    env_l3 = read_envelope(source, "l3_e2e")
    if env_l3 is None:
        print(f"[l2_trajectory] 未找到 L3 envelope（{source / 'l3_e2e.json'}），"
              f"请先在同 run 目录运行 l3_e2e")
        return {"_all_gates_passed": None, "skipped": True}

    records = env_l3.get("records") or []
    traces = [r.get("trace") or {} for r in records]
    n = len(traces)
    attempts_list = [t.get("attempts", 0) or 0 for t in traces]
    n_forced = sum(1 for t in traces if t.get("forced_exit"))
    strategy_counter: Counter = Counter()
    repeated_query_ids: list[int] = []
    for r, t in zip(records, traces):
        queries = [_normalize_query(rd.get("query")) for rd in (t.get("rounds") or [])]
        queries = [q for q in queries if q]
        for rd in (t.get("rounds") or []):
            if rd.get("strategy"):
                strategy_counter[rd["strategy"]] += 1
        # 跨轮重复检索：归一化 query 去重后仍少于轮数，说明存在重复
        if queries and len(set(queries)) < len(queries):
            repeated_query_ids.append(r.get("id"))

    avg_attempts = sum(attempts_list) / n if n else 0.0
    forced_rate = n_forced / n if n else 0.0
    repeat_query_rate = len(repeated_query_ids) / n if n else 0.0

    metrics = {
        "L2": {
            "n_records": n,
            "avg_attempts": round(avg_attempts, 4),
            "forced_exit_rate": round(forced_rate, 4),
            "repeat_query_rate": round(repeat_query_rate, 4),
            "repeat_query_ids": sorted(set(repeated_query_ids)),
            "strategy_distribution": dict(strategy_counter),
        }
    }
    # 软门禁（报告性质，不阻断）：forced_exit 率与重复检索率的观测阈值
    gates = [
        {"name": "forced_exit率<=0.3", "metric": "forced_exit_rate", "op": "<=",
         "threshold": 0.3, "value": round(forced_rate, 4),
         "passed": forced_rate <= 0.3, "hard": False,
         "detail": f"{n_forced}/{n} 题被迫退出（重试用尽仍未达置信度阈值）"},
        {"name": "重复检索率<=0.3", "metric": "repeat_query_rate", "op": "<=",
         "threshold": 0.3, "value": round(repeat_query_rate, 4),
         "passed": repeat_query_rate <= 0.3, "hard": False,
         "detail": f"{len(set(repeated_query_ids))}/{n} 题存在跨轮重复 query"},
    ]

    env = {
        "schema_version": "2.0",
        "meta": collect_meta(
            arms={"trajectory": f"消费 {source.name} 的 l3_e2e trace（零 LLM 成本）"},
            denominator="分母 = L3 全部 run 记录（含 pass^k 重跑记录）",
            models=env_l3.get("meta", {}).get("models", {}),
            extra={"source_run": source.name}),
        "layer": "L2",
        "suite": "l2_trajectory",
        "metrics": metrics,
        "records": [
            {"id": r.get("id"), "arm": "chat", "repeat_i": r.get("repeat_i", 0),
             "judges": [],
             "trace": r.get("trace") or {},
             "verdict": r.get("verdict")}
            for r in records
        ],
        "gates": gates,
        "slices": {},
    }
    out_dir = out_run_dir or run_dir or new_run_dir("l2_trajectory")
    path = write_envelope(out_dir, env)
    print(f"[l2_trajectory] avg_attempts={avg_attempts:.2f} forced_exit_rate={forced_rate:.1%} "
          f"repeat_query_rate={repeat_query_rate:.1%} 报告 -> {path}")
    env["_all_gates_passed"] = True
    return env


def main() -> int:
    parser = argparse.ArgumentParser(description="L2 轨迹层 suite（消费 L3 trace，零成本）")
    parser.add_argument("--run-dir", type=str, default="",
                        help="读取 L3 envelope 的 run 目录（缺省 reports_v2/latest）；"
                             "结果也写回该目录")
    args = parser.parse_args()
    run_dir = Path(args.run_dir) if args.run_dir else None
    env = run(run_dir=run_dir, out_run_dir=run_dir)
    if env.get("skipped"):
        return 2
    return 0 if env.get("_all_gates_passed") else 1


if __name__ == "__main__":
    sys.exit(main())
