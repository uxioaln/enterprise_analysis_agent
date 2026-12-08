# -*- coding: utf-8 -*-
"""服务启停与服务器日志 token 解析（抽取自 scripts/eval/run_benchmark.py）。

供需要走真实 HTTP /chat 链路的 suite（l3_stability / l4_online）使用：
    start_server(port, log_path, env_extra)   拉起 uvicorn 子进程并等 /health 就绪
    stop_server(proc)                          先 terminate 后 kill
    parse_new_tokens(log_path, lines_parsed)   增量解析服务日志中的 token 用量
"""

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import requests

# 项目根目录（common -> eval -> scripts -> 项目根，共 4 级 parent）
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]

# 服务管理参数（与 run_benchmark 一致）
SERVER_START_TIMEOUT = 120     # 等待 /health 就绪的超时（秒），需覆盖 FAISS 索引加载
CHAT_TIMEOUT = 600             # 单题 /chat 超时（评测链路含多步工具调用）

# 服务日志中的 token 用量正则（与 run_benchmark 一致）：
# 1) agent 链路打印的完整 ChatCompletion repr：
#    usage=CompletionUsage(completion_tokens=N, prompt_tokens=N, ...)
# 2) generate_answer_from_contexts 打印的 tiktoken 估算：final_prompt tokens=N
_RE_INPUT_TOKENS = re.compile(r"prompt_tokens=(\d+)")
_RE_OUTPUT_TOKENS = re.compile(r"completion_tokens=(\d+)")
_RE_EST_PROMPT = re.compile(r"final_prompt tokens=(\d+)")


def start_server(port: int, log_path: Path,
                 env_extra: dict[str, str] | None = None):
    """启动本地 API 服务子进程（uvicorn），stdout/stderr 汇入日志文件供 token 解析。

    env_extra：注入子进程的 KB_ 前缀环境变量（如固定 L1/L2 开关）；
    返回 (子进程句柄, 打开的日志文件句柄)。
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "w", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"      # 关闭子进程输出缓冲，保证 token 日志及时落盘
    env["PYTHONIOENCODING"] = "utf-8"  # 固定子进程输出编码，避免中文日志乱码
    if env_extra:
        env.update(env_extra)
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "uvicorn", "app.main:app",
         "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(PROJECT_ROOT), stdout=log_f, stderr=subprocess.STDOUT, env=env,
    )
    print(f"[server] 启动 API 服务: port={port}（env 覆盖: {env_extra or '无'}），"
          f"服务日志: {log_path}")
    api_base = f"http://127.0.0.1:{port}"
    deadline = time.time() + SERVER_START_TIMEOUT
    while time.time() < deadline:
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"API 服务启动失败（退出码 {proc.returncode}），详见 {log_path}")
        try:
            if requests.get(f"{api_base}/health", timeout=3).status_code == 200:
                print("[server] API 服务就绪")
                return proc, log_f
        except requests.RequestException:
            pass
        time.sleep(2)
    proc.terminate()
    log_f.close()
    raise RuntimeError(f"等待 API 服务就绪超时（{SERVER_START_TIMEOUT} 秒），详见 {log_path}")


def stop_server(proc: subprocess.Popen, log_f=None) -> None:
    """停止 API 服务子进程：先 terminate，超时则 kill；附带关闭日志句柄。"""
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    finally:
        if log_f is not None and not getattr(log_f, "closed", True):
            log_f.close()


def parse_new_tokens(log_path: Path, lines_parsed: int) -> tuple[dict, int]:
    """解析服务日志自第 lines_parsed 行之后的新增行，累计 token 用量。

    返回 (token 统计, 新的已完成行数)。
    末行若无换行符视为写入中，留待下次解析，避免截断行漏配/误配。
    """
    stats = {"input_tokens": 0, "completion_tokens": 0,
             "llm_calls": 0, "final_prompt_tokens_est": 0}
    try:
        content = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return stats, lines_parsed
    # split 后最后一段是空串（以换行结尾）或写入中的半行，统一剔除
    complete_lines = content.split("\n")[:-1]
    for line in complete_lines[lines_parsed:]:
        m = _RE_INPUT_TOKENS.search(line)
        if m:
            stats["input_tokens"] += int(m.group(1))
            stats["llm_calls"] += 1
        m = _RE_OUTPUT_TOKENS.search(line)
        if m:
            stats["completion_tokens"] += int(m.group(1))
        m = _RE_EST_PROMPT.search(line)
        if m:
            stats["final_prompt_tokens_est"] += int(m.group(1))
    return stats, len(complete_lines)
