# -*- coding: utf-8 -*-
"""一键评测编排入口（新评测体系的唯一入口）。

按依赖顺序跑四层 suite，自动起停服务，产出统一 envelope 与 dashboard：
    L1  l1_tool          工具路由准确率（LLM，无服务）
    L3  l3_recall        检索召回（索引，无服务）
    L3  l3_e2e           /chat 臂端到端（in-process，含 pass^k）
    L2  l2_trajectory    轨迹层（消费同 run 的 l3_e2e trace，零成本）
    L3  l3_stability     长程稳定（HTTP 服务，需 L2/会话事实开关）
    L4  l4_online        延迟分位与 token 成本（HTTP 服务）

用法（项目根目录执行，需 .env 与已建库）：
    python scripts/eval/suite/run_suite.py --smoke          # 各 suite limit=2 冒烟
    python scripts/eval/suite/run_suite.py                   # 全量（含 pass^k 重跑）
    python scripts/eval/suite/run_suite.py --layer L3        # 只跑 L3
    python scripts/eval/suite/run_suite.py --limit 10        # 全 suite 限 10 题
    python scripts/eval/suite/run_suite.py --label passk      # run 目录带标签
    python scripts/eval/suite/run_suite.py --compare 20261206T1000 20261206T1400
                                                            # 跨版本对比

产物（data/eval/reports_v2/）：
    runs/<run_id>/   该次全部 suite envelope JSON + dashboard.md
    latest/          最新 run 拷贝（稳定查看路径）
    compares/        --compare 产出的对比报告
退出码：所有硬门禁通过 = 0；否则 = 1（l2 缺 L3 数据属 skipped 不算失败）。
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
EVAL_SCRIPTS_DIR: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EVAL_SCRIPTS_DIR))

from common.report import (RUNS_DIR, compare_runs,  # noqa: E402
                           render_dashboard, sync_latest)
from common.server import start_server, stop_server

DEFAULT_PORT = 8310

# suite 分层登记：name -> (layer, 是否需要 HTTP 服务)
SUITES: list[tuple[str, str]] = [
    ("l1_tool", "L1"),
    ("l3_recall", "L3"),
    ("l3_e2e", "L3"),
    ("l2_trajectory", "L2"),
    ("l3_stability", "L3"),
    ("l4_online", "L4"),
]


def _suite_argv(suite: str, run_dir: Path, smoke: bool, limit: int) -> list[str]:
    """构造各 suite 的命令行参数（smoke 模式收敛为小样本快跑）。"""
    argv = ["--run-dir", str(run_dir)]
    if smoke:
        if suite == "l1_tool":
            return argv + ["--limit", "2", "--rounds", "1"]
        if suite == "l3_recall":
            return argv + ["--limit", "2"]
        if suite == "l3_e2e":
            return argv + ["--limit", "2", "--force-repeat", "2"]
        if suite == "l3_stability":
            return argv + ["--max-rounds", "4", "--probe-every", "2"]
        if suite == "l4_online":
            return argv + ["--limit", "2"]
        return argv  # l2_trajectory 读同 run 的 L3 数据，无需参数
    if limit and suite in ("l1_tool", "l3_recall", "l3_e2e", "l4_online"):
        return argv + ["--limit", str(limit)]
    return argv


def _run_suite(suite: str, argv: list[str]) -> int:
    """以子进程运行单个 suite 脚本，返回其退出码。"""
    script = Path(__file__).resolve().parent / f"{suite}.py"
    cmd = [sys.executable, str(script)] + argv
    print(f"\n{'=' * 60}\n[run_suite] 执行: {' '.join(cmd)}\n{'=' * 60}")
    t0 = time.time()
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    print(f"[run_suite] {suite} 完成，退出码 {result.returncode}，"
          f"耗时 {time.time() - t0:.1f} 秒")
    return result.returncode


def run_all(smoke: bool = False, layers: set[str] | None = None,
            limit: int = 0, label: str = "") -> int:
    """按依赖顺序执行各 suite，产出 dashboard 并同步 latest。"""
    from common.report import new_run_dir

    tag = label or ("smoke" if smoke else "full")
    run_dir = new_run_dir(tag)
    print(f"[run_suite] 本次运行目录: {run_dir}")

    todo = [(s, layer) for s, layer in SUITES
            if layers is None or layer in layers]
    results: dict[str, int] = {}

    # 服务依赖组（l3_stability / l4_online 共用一个服务实例）
    server_suites = [s for s, _ in todo if s in ("l3_stability", "l4_online")]
    need_server = bool(server_suites)

    for suite, _layer in todo:
        if suite in ("l3_stability", "l4_online"):
            continue  # 服务组统一在后面处理
        argv = _suite_argv(suite, run_dir, smoke, limit)
        if suite == "l2_trajectory":
            # L2 消费同 run 的 l3_e2e；若未跑 L3 则跳过（退出码 2 = skipped）
            if not (run_dir / "l3_e2e.json").exists():
                print(f"[run_suite] 跳过 {suite}：本次未运行 l3_e2e，无 trace 可消费")
                results[suite] = 2
                continue
        results[suite] = _run_suite(suite, argv)

    # 服务组：统一拉起一个服务，l3_stability 与 l4_online 复用后统一停止
    if need_server:
        log_path = run_dir / "server.log"
        print(f"\n[run_suite] 拉起共享服务（l3_stability / l4_online 复用，端口 {DEFAULT_PORT}）")
        proc, log_f = start_server(DEFAULT_PORT, log_path)
        base_url = f"http://127.0.0.1:{DEFAULT_PORT}"
        try:
            for suite in ("l3_stability", "l4_online"):
                if suite not in [s for s, _ in todo]:
                    continue
                argv = _suite_argv(suite, run_dir, smoke, limit)
                if suite == "l4_online":
                    # 复用共享服务：传 base-url 与日志路径（token 解析读服务日志）
                    argv += ["--base-url", base_url, "--log-path", str(log_path)]
                results[suite] = _run_suite(suite, argv)
        finally:
            stop_server(proc, log_f)

    # 汇总：dashboard + latest 同步
    render_dashboard(run_dir)
    sync_latest(run_dir)
    print(f"\n[run_suite] 汇总:")
    hard_failed = []
    for suite, code in results.items():
        mark = ("PASS" if code == 0 else ("SKIPPED" if code == 2 else "FAIL"))
        if code == 1:
            hard_failed.append(suite)
        print(f"  [{mark}] {suite}")
    print(f"[run_suite] dashboard -> {run_dir / 'dashboard.md'}")
    print(f"[run_suite] latest -> data/eval/reports_v2/latest/")
    return 1 if hard_failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="一键评测编排（四层全套，自动起停服务）")
    parser.add_argument("--smoke", action="store_true",
                        help="冒烟模式：各 suite 小样本快跑（l1/l3 限 2 题，长程 4 轮）")
    parser.add_argument("--layer", type=str, default="",
                        help="只跑指定层（L1/L2/L3/L4，逗号分隔可多选；缺省全部）")
    parser.add_argument("--limit", type=int, default=0,
                        help="全 suite 题数上限（0 表示全量，smoke 模式忽略）")
    parser.add_argument("--label", type=str, default="",
                        help="run 目录标签（如 passk / regression），缺省 smoke/full")
    parser.add_argument("--compare", type=str, nargs=2, metavar=("RUN_A", "RUN_B"),
                        help="对比两个 run（如 --compare 20261206T1000 20261206T1400）")
    args = parser.parse_args()

    if args.compare:
        a, b = args.compare
        dir_a = RUNS_DIR / a if not Path(a).is_absolute() else Path(a)
        dir_b = RUNS_DIR / b if not Path(b).is_absolute() else Path(b)
        for d in (dir_a, dir_b):
            if not d.exists():
                print(f"[run_suite] run 目录不存在: {d}（可用目录见 {RUNS_DIR}）")
                return 1
        compare_runs(dir_a, dir_b)
        return 0

    layers = {x.strip().upper() for x in args.layer.split(",") if x.strip()} or None
    if layers and not layers <= {"L1", "L2", "L3", "L4"}:
        print(f"[run_suite] 非法层名: {layers}（仅支持 L1/L2/L3/L4）")
        return 1
    return run_all(smoke=args.smoke, layers=layers, limit=args.limit, label=args.label)


if __name__ == "__main__":
    sys.exit(main())
