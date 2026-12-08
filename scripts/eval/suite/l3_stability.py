# -*- coding: utf-8 -*-
"""L3 长程稳定 suite：包装既有 long_range_stability.py（行为完全保留）。

原脚本走完整 HTTP /chat 链路做多轮对话，观测会话事实（session_facts）与
L2 滚动摘要的协同工作，含数字一致性探针（防长程数字漂移的头条指标）。
为不改动已验收脚本，本 suite 以子进程方式调用原脚本（传参 --base-url
指向 run_suite 拉起的服务），完成后读取其 JSON 产物包装为统一 envelope：
    数字一致率     探针答案命中首次答案关键数字的比例（硬门禁 >= 0.9）
    最终active事实数 / token 节省率等作为 L3 指标透传。

前置：服务端需开启 context_compression.enable_l2 / enable_session_facts
（当前 config.json 已开启）；服务由 run_suite 统一拉停。

用法（项目根目录执行，需已启动服务或由 run_suite 编排）：
    python scripts/eval/suite/l3_stability.py --base-url http://127.0.0.1:8310 \
        --max-rounds 12 --probe-every 3 --run-dir <dir>
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
EVAL_SCRIPTS_DIR: Path = Path(__file__).resolve().parents[1]
LEGACY_SCRIPT: Path = EVAL_SCRIPTS_DIR / "long_range_stability.py"
EVAL_DIR: Path = PROJECT_ROOT / "data" / "eval"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EVAL_SCRIPTS_DIR))

from common.env_meta import collect_meta  # noqa: E402
from common.report import new_run_dir, write_envelope  # noqa: E402

# 数字一致率硬门禁阈值（历史实测 30 轮 10/10 = 1.0）
CONSISTENCY_GATE = 0.9


def run(base_url: str = "http://127.0.0.1:8310", max_rounds: int = 12,
        probe_every: int = 3, run_dir: Path | None = None) -> dict:
    """调用原长程脚本并包装其产物为 envelope；产物 tag 用 run 目录名隔离。"""
    tag = run_dir.name if run_dir else f"v2_{datetime.now().strftime('%H%M%S')}"
    # 原脚本产物命名：session_facts_stability[_tag].json（suffix = "_" + --tag）
    out_json = EVAL_DIR / f"session_facts_stability_{tag}.json"
    cmd = [sys.executable, str(LEGACY_SCRIPT),
           "--base-url", base_url,
           "--max-rounds", str(max_rounds),
           "--probe-every", str(probe_every),
           "--tag", tag]
    print(f"[l3_stability] 调用原脚本: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        raise RuntimeError(f"long_range_stability.py 执行失败（退出码 {result.returncode}）")
    if not out_json.exists():
        # 兜底：允许直接传带下划线前缀的 tag（历史调用习惯）
        alt = EVAL_DIR / f"session_facts_stability{tag}.json"
        if alt.exists():
            out_json = alt
    if not out_json.exists():
        raise FileNotFoundError(f"长程稳定产物不存在: {out_json}")
    with open(out_json, "r", encoding="utf-8") as f:
        raw = json.load(f)
    summary = raw.get("summary") or {}
    consistency = summary.get("数字一致率")

    gates = [{
        "name": "数字一致率>=0.9", "metric": "probe_consistency", "op": ">=",
        "threshold": CONSISTENCY_GATE, "value": consistency,
        "passed": (consistency is not None and consistency >= CONSISTENCY_GATE),
        "hard": True,
        "detail": f"探针命中 {summary.get('探针命中数')}/{summary.get('探针总数')}，"
                  f"失败轮数 {summary.get('失败轮数')}",
    }]

    token_save = summary.get("token节省") or {}
    env = {
        "schema_version": "2.0",
        "meta": collect_meta(
            arms={"stability": f"HTTP /chat 长程多轮（{max_rounds} 轮 + 探针）"},
            denominator="数字一致率分母 = 探针总数（剔除失败轮）",
            models={},
            extra={"source_json": str(out_json), "base_url": base_url}),
        "layer": "L3",
        "suite": "l3_stability",
        "metrics": {"L3": {
            "rounds": summary.get("数据轮数"),
            "probe_total": summary.get("探针总数"),
            "probe_consistency": consistency,
            "failed_rounds": summary.get("失败轮数"),
            "final_active_facts": summary.get("最终active事实数"),
            "token_saved_rate": token_save.get("累计节省率"),
        }},
        "records": [
            {"id": i, "arm": "stability", "repeat_i": 0, "judges": [], "round": r}
            for i, r in enumerate(raw.get("rounds") or [])
        ],
        "gates": gates,
        "slices": {},
    }
    out_dir = run_dir or new_run_dir("l3_stability")
    path = write_envelope(out_dir, env)
    print(f"[l3_stability] 数字一致率={consistency} 报告 -> {path}")
    env["_all_gates_passed"] = gates[0]["passed"]
    return env


def main() -> int:
    parser = argparse.ArgumentParser(description="L3 长程稳定 suite（包装既有脚本）")
    parser.add_argument("--base-url", default="http://127.0.0.1:8310", help="服务地址")
    parser.add_argument("--max-rounds", type=int, default=12, help="数据集提问轮数")
    parser.add_argument("--probe-every", type=int, default=3, help="探针间隔轮数")
    parser.add_argument("--run-dir", type=str, default="", help="写入指定 run 目录")
    args = parser.parse_args()
    run_dir = Path(args.run_dir) if args.run_dir else None
    env = run(base_url=args.base_url, max_rounds=args.max_rounds,
              probe_every=args.probe_every, run_dir=run_dir)
    return 0 if env.get("_all_gates_passed") else 1


if __name__ == "__main__":
    sys.exit(main())
