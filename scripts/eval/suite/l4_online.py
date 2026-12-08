# -*- coding: utf-8 -*-
"""L4 在线业务层 suite：延迟分位（P50/P95）与每题 token 成本（自 run_benchmark 拆出）。

单臂（当前 config.json 在线配置，无 env 覆盖）：拉起本地 uvicorn 服务，
逐题调 /chat（stream=false，每题独立会话），从服务日志解析逐题 token 用量，
输出延迟分位与成本指标。token 解析复用 common/server.parse_new_tokens
（日志正则口径，Langfuse 接入后可替换数据源，见重构方案"可选扩展"节）。

每题独立会话（与 run_benchmark 相同口径）：多轮长程场景由 l3_stability 覆盖。

用法（项目根目录执行，需 .env 与已建库）：
    python scripts/eval/suite/l4_online.py --limit 5            # 冒烟
    python scripts/eval/suite/l4_online.py                       # 全量
    python scripts/eval/suite/l4_online.py --run-dir <dir>
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
EVAL_SCRIPTS_DIR: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EVAL_SCRIPTS_DIR))

import requests  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from common.dataset import load_company_names, load_dataset  # noqa: E402
from common.env_meta import collect_meta  # noqa: E402
from common.report import new_run_dir, write_envelope  # noqa: E402
from common.server import (CHAT_TIMEOUT, parse_new_tokens,  # noqa: E402
                           start_server, stop_server)

DEFAULT_PORT = 8310


def _ask_one(api_base: str, q: dict, company_names: list[str],
             log_path: Path, lines_parsed: int) -> tuple[dict, int]:
    """单题执行：调 /chat（stream=false）取答案并解析该题新增 token 用量。

    返回 (本题记录, 新的日志解析行数游标)。口径与 run_benchmark._ask_one 一致。
    """
    from common.dataset import ensure_quoted_company

    question_sent = ensure_quoted_company(q["question"], company_names)
    rec: dict = {
        "id": q["id"], "arm": "online", "repeat_i": 0,
        "question": q["question"], "question_sent": question_sent,
        "duration_s": None, "input_tokens": 0, "completion_tokens": 0,
        "llm_calls": 0, "final_prompt_tokens_est": 0,
    }
    try:
        resp = requests.post(
            f"{api_base}/chat",
            json={"session_id": f"l4-online-q{q['id']:03d}", "question": question_sent},
            params={"stream": "false"},
            timeout=CHAT_TIMEOUT,
        )
        if resp.status_code == 200:
            data = resp.json()
            rec["answer"] = str(data.get("answer", ""))[:200]  # 摘要即可，全量在服务端
            rec["duration_s"] = data.get("elapsed_seconds")
        else:
            rec["error"] = f"HTTP {resp.status_code}: {resp.text[:200]}"
    except requests.RequestException as err:
        rec["error"] = f"{type(err).__name__}: {err}"

    stats, lines_parsed = parse_new_tokens(log_path, lines_parsed)
    rec.update(stats)
    return rec, lines_parsed


def _percentile(values: list[float], q: float) -> float | None:
    """线性插值分位数（statistics.quantiles 兼容小样本的手工实现）。"""
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(s) - 1)
    frac = pos - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac, 1)


def run(limit: int = 0, port: int = DEFAULT_PORT,
        run_dir: Path | None = None,
        base_url: str | None = None,
        log_path: Path | None = None) -> dict:
    """执行 L4 在线评测，产出 envelope。

    base_url + log_path 传入时复用已启动的外部服务（run_suite 统一拉停，
    token 解析读外部服务的日志文件），否则自起自停。
    """
    load_dotenv()
    items = load_dataset(limit=limit, with_gold=False)
    company_names = load_company_names()
    print(f"[l4_online] 评测集: {len(items)} 题，"
          f"服务 {'复用 ' + base_url if base_url else f'端口 {port}（自起自停）'}")

    if log_path is None:
        log_path = PROJECT_ROOT / "data" / "eval" / "l4_online_server.log"
    records: list[dict] = []
    if base_url:
        api_base = base_url
        proc, log_f = None, None
        # 复用外部服务：日志解析游标从当前末尾起步，跳过既有流量
        _, lines_parsed = parse_new_tokens(log_path, 0) if log_path.exists() else ({}, 0)
    else:
        proc, log_f = start_server(port, log_path)
        api_base = f"http://127.0.0.1:{port}"
        # 跳过服务启动期间的日志行（仅推进游标），避免启动流量归入第 1 题
        _, lines_parsed = parse_new_tokens(log_path, 0)
    try:
        t0 = time.time()
        for q in items:
            rec, lines_parsed = _ask_one(api_base, q, company_names, log_path, lines_parsed)
            records.append(rec)
            status = "成功" if not rec.get("error") else f"失败({rec['error'][:60]})"
            print(f"[l4_online] 题 {q['id']}: {status} | duration={rec['duration_s']}s "
                  f"| input_tokens={rec['input_tokens']}")
        print(f"[l4_online] 执行完成，耗时 {time.time() - t0:.1f} 秒")
    finally:
        if proc is not None:
            stop_server(proc, log_f)

    ok = [r for r in records if not r.get("error")]
    durations = [r["duration_s"] for r in ok if r.get("duration_s") is not None]
    metrics = {
        "L4": {
            "total": len(records),
            "success": len(ok),
            "failed": len(records) - len(ok),
            "p50_latency_s": _percentile(durations, 0.50),
            "p95_latency_s": _percentile(durations, 0.95),
            "mean_latency_s": round(statistics.mean(durations), 1) if durations else None,
            "avg_input_tokens": round(statistics.mean([r["input_tokens"] for r in ok]), 1)
            if ok else None,
            "avg_completion_tokens": round(statistics.mean([r["completion_tokens"] for r in ok]), 1)
            if ok else None,
            "avg_llm_calls": round(statistics.mean([r["llm_calls"] for r in ok]), 1)
            if ok else None,
        }
    }
    # L4 无既定阈值门禁（延迟/token 成本随外部 API 波动），全软门禁观测
    gates = [{
        "name": "请求失败数为0", "metric": "failed", "op": "==", "threshold": 0,
        "value": metrics["L4"]["failed"], "passed": metrics["L4"]["failed"] == 0,
        "hard": True,
        "detail": f"HTTP 层失败 {metrics['L4']['failed']} 题（网络/服务异常，非质量口径）",
    }]

    env = {
        "schema_version": "2.0",
        "meta": collect_meta(
            arms={"online": f"HTTP /chat 单臂（当前在线配置，端口 {port}）"},
            denominator="延迟分位分母 = 成功题的 elapsed_seconds；token 为服务日志解析口径",
            models={},
            extra={"token_source": "server_log"}),
        "layer": "L4",
        "suite": "l4_online",
        "metrics": metrics,
        "records": records,
        "gates": gates,
        "slices": {},
    }
    out_dir = run_dir or new_run_dir("l4_online")
    path = write_envelope(out_dir, env)
    print(f"[l4_online] P50={metrics['L4']['p50_latency_s']}s P95={metrics['L4']['p95_latency_s']}s "
          f"报告 -> {path}")
    env["_all_gates_passed"] = gates[0]["passed"]
    return env


def main() -> int:
    parser = argparse.ArgumentParser(description="L4 在线层 suite（延迟分位与 token 成本）")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 题（0 表示全部）")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="本地 API 服务端口")
    parser.add_argument("--base-url", type=str, default="",
                        help="复用已启动的外部服务地址（如 http://127.0.0.1:8310）")
    parser.add_argument("--log-path", type=str, default="",
                        help="复用外部服务时的服务日志路径（token 解析用）")
    parser.add_argument("--run-dir", type=str, default="", help="写入指定 run 目录")
    args = parser.parse_args()
    run_dir = Path(args.run_dir) if args.run_dir else None
    env = run(limit=args.limit, port=args.port, run_dir=run_dir,
              base_url=args.base_url or None,
              log_path=Path(args.log_path) if args.log_path else None)
    return 0 if env.get("_all_gates_passed") else 1


if __name__ == "__main__":
    sys.exit(main())
