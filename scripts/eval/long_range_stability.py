# -*- coding: utf-8 -*-
"""
session_facts（方案二）长程验证脚本：通过真实 HTTP /chat 链路进行多轮对话，
逐轮观测"会话关键事实"功能的运行状态并计算量化指标。

验证对象（需服务端 config.json 已开启以下开关，否则脚本会给出明确告警）：
    context_compression.enable_l2 = true
    context_compression.l2_strategy = "llm"      # L2 LLM 增量摘要（方案一）
    context_compression.enable_session_facts = true  # 会话关键事实（方案二）

测试原理：
    1) 以固定 session_id 顺序调用 POST /chat（SSE 流式），逐轮累积真实对话历史；
    2) 每轮 done 后等待 --settle-secs 秒（后台 facts 任务异步落库），随后读取
       SQLite 的 session_facts 表与 sessions.metadata(l2_summary) 做快照，
       通过相邻快照 diff 推断本轮 facts 操作（新增/更新/删除/无变化）；
    3) 每隔 --probe-every 轮插入一次"数字一致性探针"：重述早期某轮的原问题
       （加"根据之前对话"前缀），检查答案中的关键数字是否与该轮首次答案一致
       —— 这是 facts 注入防止长程数字漂移的头条指标；
    4) 全程记录 L2 滚动摘要的覆盖轮数与长度，验证方案一/方案二协同工作。

与原长程稳定性脚本的区别：
    原脚本直调 Pipeline（绕过服务层），无法覆盖 facts 链路；
    本脚本走完整 HTTP 服务链路。RAGAS faithfulness 依赖 retrieved_contexts，
    HTTP done 事件不携带上下文文本，故本脚本不评估 faithfulness，
    聚焦 facts 可观测指标与数字一致性。

用法（在项目根目录执行，服务已启动且开启上述开关）：
    python scripts/eval/long_range_stability.py --max-rounds 12 --probe-every 3

输入：
    data/eval/eval_dataset.json   评估数据集（build_eval_dataset 产物）
    data/chat_history.db          服务运行产生的会话库（--db-path 可覆盖）

输出：
    data/eval/session_facts_stability[_tag].json   逐轮明细与汇总指标
    data/eval/session_facts_stability[_tag].md     可读报告（明细表 + 探针现场）

指标设计：
    数字一致率     : 探针答案命中首次答案关键数字的比例（头条指标，
                     直接证明 facts 注入防止长程数字漂移）；
                     开/关 enable_session_facts 各跑一次（--tag 区分输出文件），
                     两次数字一致率之差即方案二的效果证据；
    最终active事实数: 末轮 session_facts 表 active 条数（佐证抽取链路在工作）。
    逐轮明细中的 facts 增/改/删仅作讲解素材（如"用户修正数字触发 UPDATE"），
    不作为汇总指标。
"""

import argparse
import csv
import json
import re
import sqlite3
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

# tiktoken 用于本地估算"无 L2 压缩基线"的 prompt token 数：把全部历史对话原文
# + 当前问题拼接后计数，与服务端真实 prompt_tokens 对比，得出 L2 压缩的节省量。
# 复用项目内 src/api_requests.py 的 o200k_base 编码口径，保持与服务端 tiktoken
# 估算一致；tiktoken 缺失时基线记 None（不阻塞主验证流程，仅跳过 token 节省指标）
try:
    import tiktoken as _tiktoken_mod
    _ENCODER = _tiktoken_mod.get_encoding("o200k_base")
except Exception:
    _ENCODER = None

# 项目根目录定位（保证 import src.* 可用；本脚本主要用 stdlib，保留以兼容环境）
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

EVAL_DIR = PROJECT_ROOT / "data" / "eval"
DATASET_PATH = EVAL_DIR / "eval_dataset.json"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "chat_history.db"

# 数字抽取正则：匹配整数/小数/千分位数字（如 147,693,604,994.14）
_NUMBER_RE = re.compile(r"\d[\d,]*\.?\d*")
# 有效关键数字的最小位数（过滤页码、年份等短数字，聚焦金额/指标数值）
_MIN_KEY_DIGITS = 5

# 公司名库（subset.csv）路径，用于给问题补英文双引号（与 run_benchmark 一致）
SUBSET_PATH = PROJECT_ROOT / "data" / "stock_data" / "subset.csv"
# /chat 的问题校验正则（与 app/schemas.py 保持一致）：必须包含英文双引号包裹的公司名
_QUOTED_COMPANY_RE = re.compile(r'"[^"]{2,50}"')
# 公司名后可能紧跟的企业后缀
_COMPANY_SUFFIX_RE = re.compile(r"(股份有限公司|有限责任公司|有限公司|集团)")


def _load_dataset() -> list[dict]:
    """读取评估数据集，若不存在则提示先运行 build_eval_dataset。"""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"未找到评估数据集 {DATASET_PATH}，请先运行: python scripts/eval/build_eval_dataset.py"
        )
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _pick_question(dataset: list[dict], round_no: int, mode: str) -> dict:
    """按提问模式选取第 round_no 轮（1-based）的问题：sequence 循环取题，repeat 固定首题。"""
    if mode == "repeat":
        return dataset[0]
    return dataset[(round_no - 1) % len(dataset)]


def _load_company_names() -> list[str]:
    """从 subset.csv 读取公司名列，用于给问题补英文双引号（/chat 校验要求）。"""
    if not SUBSET_PATH.exists():
        return []
    with open(SUBSET_PATH, "r", encoding="utf-8") as f:
        return [row["company_name"].strip() for row in csv.DictReader(f)
                if (row.get("company_name") or "").strip()]


def _ensure_quoted_company(question: str, company_names: list[str]) -> str:
    """确保问题包含英文双引号包裹的公司名（满足 /chat 接口校验）。

    已含引号则原样返回；否则将问题中"公司名+紧跟的企业后缀"整段替换为
    引号包裹的库中标准短名（如"比亚迪股份有限公司"替换为 "比亚迪"），
    保证 LLM 从引号内提取的公司名与库中 company_name 精确一致；
    同位置命中多个公司名时取更长者（更精确）；找不到公司名时原样返回
    （该题会因校验失败被记为 error）。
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


def _normalize_number(text: str) -> str:
    """数字归一化：去掉千分位逗号，便于跨格式包含判定。"""
    return text.replace(",", "")


def _estimate_baseline_tokens(history: list[dict], question: str, base_overhead: int = 0) -> int | None:
    """本地估算"无 L2 压缩基线"的 prompt token 数。

    基线口径：固定基础开销 + 历史全量 token + 当前问题 token。
    - 固定基础开销（base_overhead）：近似 system prompt + 检索结果 + 推理框架提示，
      由 main 阶段取"第 1 轮真实 prompt_tokens - 第 1 轮问题 token"作为常数代入；
      第 1 轮无此前数据时传 0，汇总阶段统一重算修正。
    - 历史全量 token：把全部历史 question+answer 原文用 tiktoken 计数（不做 L2 摘要）。
    与服务端真实 prompt_tokens（已含 L2 压缩后历史）对比，差值即 L2 节省量。
    tiktoken 不可用时返回 None，仅跳过 token 节省指标，不阻塞主验证。
    """
    if _ENCODER is None:
        return None
    # 拼接顺序与项目 prompts 中"对话历史"段一致：每轮 "问题\n答案"
    parts = []
    for h in history or []:
        q = (h.get("question") or "").strip()
        a = (h.get("final_answer") or h.get("answer") or "").strip()
        if q or a:
            parts.append(f"问题：{q}\n答案：{a}")
    parts.append(f"问题：{question.strip()}")
    baseline_text = "\n\n".join(parts)
    # 历史与问题的 token 数 + 固定基础开销
    return base_overhead + len(_ENCODER.encode(baseline_text))


def _count_text_tokens(text: str) -> int | None:
    """用 tiktoken 计数单段文本 token 数，编码缺失时返回 None。"""
    if _ENCODER is None:
        return None
    return len(_ENCODER.encode(text or ""))


def _extract_key_number(answer: str) -> str | None:
    """从答案文本中抽取"关键数字"：位数最多的那个（通常是核心金额/指标值）。

    返回归一化后的数字串；无达到最小位数的数字时返回 None（该轮不参与探针）。
    """
    candidates = [
        _normalize_number(m) for m in _NUMBER_RE.findall(answer or "")
    ]
    candidates = [c for c in candidates if len(c.rstrip(".").replace(".", "")) >= _MIN_KEY_DIGITS]
    if not candidates:
        return None
    # 位数最多者视为关键数字；并列取先出现者
    return max(candidates, key=len)


def _chat_once(base_url: str, session_id: str, question: str, timeout: int = 400) -> dict:
    """调用一次 POST /chat（SSE），读取完整事件流并解析出 done/error 事件数据。

    返回 dict：{ok, answer, elapsed, error}；HTTP 或服务端 error 事件均记 ok=False。
    """
    body = json.dumps({"session_id": session_id, "question": question}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat", data=body,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        return {"ok": False, "answer": "", "elapsed": None, "error": f"{type(e).__name__}: {e}"}

    # 解析 SSE 帧：event: xxx \n data: {json} \n\n
    done_data, error_data = None, None
    for block in raw.split("\n\n"):
        block = block.strip()
        if not block or block.startswith(":"):
            continue  # 跳过空块与 keep-alive 注释帧
        event, data_lines = None, []
        for line in block.splitlines():
            if line.startswith("event:"):
                event = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:"):].strip())
        if event == "done" and data_lines:
            try:
                done_data = json.loads("".join(data_lines))
            except json.JSONDecodeError:
                pass
        elif event == "error" and data_lines:
            error_data = "".join(data_lines)

    if done_data is not None:
        return {
            "ok": True,
            "answer": str(done_data.get("answer", "")),
            "elapsed": done_data.get("elapsed_seconds"),
            # 服务端真实 token 用量（services.py done 事件额外暴露）：
            # prompt_tokens=AGICTO 实际计费输入 token，context_tokens=tiktoken 估算的
            # 最终 prompt 长度，completion_tokens=输出 token；任一缺失记 None
            "prompt_tokens": done_data.get("prompt_tokens"),
            "context_tokens": done_data.get("context_tokens"),
            "completion_tokens": done_data.get("completion_tokens"),
            "error": None,
        }
    return {"ok": False, "answer": "", "elapsed": None,
            "prompt_tokens": None, "context_tokens": None, "completion_tokens": None,
            "error": error_data or "未收到 done 事件"}


def _snapshot_facts(db_path: Path, session_id: str) -> list[dict]:
    """读取指定会话 session_facts 全量行（含非 active），按 fact_id 升序。

    表不存在（旧库或未升级）时抛 RuntimeError 并给出明确提示。
    """
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT fact_id, fact_text, status, version FROM session_facts "
            "WHERE session_id = ? ORDER BY fact_id ASC",
            (session_id,),
        ).fetchall()
    except sqlite3.OperationalError as e:
        raise RuntimeError(
            f"session_facts 表不存在或不可读（{e}），请确认服务已启动过并完成建表迁移"
        )
    finally:
        conn.close()
    return [dict(r) for r in rows]


def _load_history(db_path: Path, session_id: str) -> list[dict]:
    """读取指定会话的全部历史问答记录（按时间升序），供基线 token 估算。

    返回 [{question, final_answer}, ...]；首轮历史为空列表。
    """
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT question, answer FROM chat_history "
            "WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
    except sqlite3.OperationalError:
        return []  # 表缺失时返回空，不阻塞主流程
    finally:
        conn.close()
    return [{"question": r["question"], "final_answer": r["answer"]} for r in rows]


def _snapshot_l2(db_path: Path, session_id: str) -> tuple[str, int]:
    """读取 sessions.metadata 中的 L2 滚动摘要状态：(摘要文本, 已覆盖轮数)。"""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT metadata FROM sessions WHERE session_id = ?", (session_id,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return ("", 0)
    try:
        meta = json.loads(row["metadata"] or "{}")
    except (json.JSONDecodeError, TypeError):
        return ("", 0)
    return (str(meta.get("l2_summary", "") or ""), int(meta.get("l2_summary_covered", 0) or 0))


def _diff_facts(prev: list[dict], curr: list[dict]) -> dict:
    """对比相邻两轮 facts 快照，推断本轮发生的操作次数。

    added:   新出现的 fact_id；
    updated: 同一 fact_id version 增加；
    deleted: status 由 active 变为非 active；
    无变化轮（noop 或 LLM 失败跳过）三项均为 0，无法从快照区分，统一记为 quiet。
    """
    prev_by_id = {f["fact_id"]: f for f in prev}
    curr_by_id = {f["fact_id"]: f for f in curr}
    added = sum(1 for fid in curr_by_id if fid not in prev_by_id)
    updated = sum(
        1 for fid in curr_by_id
        if fid in prev_by_id and curr_by_id[fid]["version"] > prev_by_id[fid]["version"]
    )
    deleted = sum(
        1 for fid in curr_by_id
        if fid in prev_by_id
        and prev_by_id[fid]["status"] == "active"
        and curr_by_id[fid]["status"] != "active"
    )
    return {"added": added, "updated": updated, "deleted": deleted,
            "quiet": int(added == 0 and updated == 0 and deleted == 0)}


def _active_count(facts: list[dict]) -> int:
    """统计快照中 active 状态的事实条数。"""
    return sum(1 for f in facts if f["status"] == "active")


def _write_markdown_report(result: dict, out_path: Path) -> Path:
    """将验证结果渲染为 Markdown 报告（指标汇总 + 逐轮明细 + 探针现场 + token 节省）。"""
    s = result["summary"]
    lines = [
        "# session_facts 长程验证报告",
        "",
        f"- 会话：`{s['session_id']}` | 模式：{s['mode']} | 数据轮：{s['数据轮数']} | 探针轮：{s['探针轮数']}",
        f"- 数字一致率（头条指标）：**{s['数字一致率']}**（{s['探针命中数']}/{s['探针总数']}）",
        f"- 最终 active 事实数：{s['最终active事实数']}",
    ]
    # token 节省汇总块（字段缺失时跳过）
    tk = s.get("token节省")
    if tk:
        lines += [
            f"- L2 压缩 token 节省：累计 {tk['累计节省token']} token"
            f"（{tk['累计节省率']:.1%}，基线 {tk['累计基线token']} → 真实 {tk['累计真实token']}，{tk['统计轮数']} 轮）",
            f"- 末轮 token：基线 {tk['末轮基线token']} → 真实 {tk['末轮真实token']}，"
            f"节省 {tk['末轮节省token']}（{tk['末轮节省率']:.1%}）",
        ]
    lines += [
        "",
        "## 逐轮明细",
        "",
        "| 轮次 | 类型 | 问题 | facts增/改/删 | active总数 | l2覆盖 | 探针 | 基线tok | 真实tok | 节省 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in result["rounds"]:
        q = (r.get("question") or "")[:24].replace("|", " ").replace("\n", " ")
        d = r.get("facts_diff") or {}
        diff_str = f"{d.get('added', 0)}/{d.get('updated', 0)}/{d.get('deleted', 0)}"
        probe_str = ""
        if r.get("type") == "probe":
            probe_str = "命中" if r.get("probe_hit") else "未命中"
        # token 列：基线 / 真实 prompt_tokens / 节省（含节省率）
        bl = r.get("baseline_tokens")
        pt = r.get("prompt_tokens")
        sv = r.get("token_saved")
        sr = r.get("token_saved_rate")
        bl_s = str(bl) if bl is not None else "N/A"
        pt_s = str(pt) if pt is not None else "N/A"
        if sv is not None and sr is not None:
            sv_s = f"{sv}({sr:.0%})"
        else:
            sv_s = "N/A"
        lines.append(
            f"| {r['round']} | {r.get('type', 'data')} | {q} | {diff_str} "
            f"| {r.get('facts_active_total', 'N/A')} | {r.get('l2_covered', 'N/A')} | {probe_str} "
            f"| {bl_s} | {pt_s} | {sv_s} |"
        )

    # 未命中探针现场（便于人工核查漂移原因）
    misses = [r for r in result["rounds"] if r.get("type") == "probe" and not r.get("probe_hit")]
    if misses:
        lines += ["", "## 未命中探针现场", ""]
        for r in misses:
            lines += [
                f"- 第 {r['round']} 轮（溯源第 {r.get('probe_source_round')} 轮）：{r.get('question', '')}",
                f"  - 期望关键数字：`{r.get('probe_expected')}`",
                f"  - 实际答案（前 200 字）：{(r.get('answer') or '')[:200]}",
            ]
    lines.append("")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="session_facts 长程验证：多轮对话观测 facts 演变与数字一致性"
    )
    parser.add_argument("--base-url", default="http://localhost:8000", help="服务地址")
    parser.add_argument("--session-id", default="",
                        help="固定会话 ID（默认按时间戳生成，便于 DB 中定位本轮测试）")
    parser.add_argument("--mode", choices=["sequence", "repeat"], default="sequence",
                        help="提问模式：sequence 按数据集顺序循环（默认），repeat 固定首题追问")
    parser.add_argument("--max-rounds", type=int, default=12, help="数据集提问轮数（不含探针），默认 12")
    parser.add_argument("--probe-every", type=int, default=3,
                        help="每隔几轮数据轮插入一次数字一致性探针，默认 3；0 表示关闭探针")
    parser.add_argument("--settle-secs", type=float, default=10.0,
                        help="每轮 done 后等待后台 facts 任务落库的秒数，默认 10")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH), help="会话库路径")
    parser.add_argument("--timeout", type=int, default=400, help="单轮 HTTP 超时秒数")
    parser.add_argument("--tag", default="",
                        help="输出文件名后缀标签（A/B 对比用，如 on/off：开/关 enable_session_facts 各跑一次）")
    args = parser.parse_args()

    if args.max_rounds < 1:
        raise ValueError("--max-rounds 必须 >= 1")

    dataset = _load_dataset()
    if not dataset:
        raise ValueError(f"评估数据集为空: {DATASET_PATH}")

    # 加载公司名库，发送前给问题补英文双引号（否则 /chat 校验 422）
    company_names = _load_company_names()
    if not company_names:
        print(f"[stability] 警告：未加载到公司名库 {SUBSET_PATH}，问题可能因缺少引号被 /chat 拒绝")

    db_path = Path(args.db_path)
    session_id = args.session_id or f"facts-stability-{datetime.now():%Y%m%d-%H%M%S}"
    print(f"[stability] 会话: {session_id} | 服务: {args.base_url} | 数据轮: {args.max_rounds}")
    print(f"[stability] 数据集: {len(dataset)} 条 | 探针间隔: 每 {args.probe_every} 轮 | DB: {db_path}")

    rounds_data: list[dict] = []   # 逐轮观测记录（数据轮与探针轮混排，按发生顺序）
    prev_facts: list[dict] = []    # 上一轮 facts 快照（用于 diff）
    probe_pool: list[dict] = []    # 可溯源的早期数据轮（含关键数字），供探针选题
    service_calls = 0              # 实际 HTTP 调用计数（数据轮 + 探针轮）

    def _do_round(round_tag: int, question: str, rtype: str, probe_src: dict | None = None) -> dict:
        """执行一轮（数据轮或探针轮）：调用 /chat -> 等待落库 -> 快照 diff -> 记录。"""
        nonlocal prev_facts, service_calls
        rec: dict = {"round": round_tag, "type": rtype, "question": question}
        service_calls += 1

        # 1) 调用服务完成一轮问答（发送前补英文双引号公司名以满足接口校验）
        question_sent = _ensure_quoted_company(question, company_names)
        # 在调用前先读历史，记录"历史全量 token"用于汇总阶段估算无压缩基线；
        # 此时 DB 里的历史是本轮之前的全部问答（本轮答案尚未写入），与基线口径一致
        history_before = _load_history(db_path, session_id)
        # 暂存原始 token 计数，汇总阶段根据"第 1 轮真实 - 第 1 轮问题 token"作为
        # 固定基础开销，统一重算每轮基线（避免逐轮估算时基础开销未知导致负节省）
        rec["history_tokens"] = _count_text_tokens(
            "\n\n".join(f"问题：{h.get('question','')}\n答案：{h.get('final_answer','')}"
                       for h in history_before)
        )
        rec["question_tokens"] = _count_text_tokens(question_sent)
        resp = _chat_once(args.base_url, session_id, question_sent, timeout=args.timeout)
        rec["answer"] = resp["answer"]
        rec["elapsed"] = resp["elapsed"]
        # 记录服务端真实 token 用量（services.py done 事件暴露）
        rec["prompt_tokens"] = resp.get("prompt_tokens")
        rec["context_tokens"] = resp.get("context_tokens")
        rec["completion_tokens"] = resp.get("completion_tokens")
        # 基线/节省在汇总阶段统一计算（依赖第 1 轮真实 token 推算固定基础开销）
        rec["baseline_tokens"] = None
        rec["token_saved"] = None
        rec["token_saved_rate"] = None
        if not resp["ok"]:
            rec["error"] = resp["error"]
            rounds_data.append(rec)
            print(f"[stability] 第 {round_tag} 轮（{rtype}）调用失败: {resp['error']}")
            return rec

        # 2) 等待后台 facts 任务完成落库，再做快照
        time.sleep(args.settle_secs)
        try:
            curr_facts = _snapshot_facts(db_path, session_id)
        except RuntimeError as e:
            rec["error"] = str(e)
            rounds_data.append(rec)
            print(f"[stability] 第 {round_tag} 轮快照失败: {e}")
            return rec
        l2_summary, l2_covered = _snapshot_l2(db_path, session_id)

        # 3) diff 推断本轮 facts 操作；记录 L2 摘要状态
        rec["facts_diff"] = _diff_facts(prev_facts, curr_facts)
        rec["facts_active_total"] = _active_count(curr_facts)
        rec["l2_covered"] = l2_covered
        rec["l2_summary_len"] = len(l2_summary)
        prev_facts = curr_facts

        # 4) 探针轮：核对答案是否命中溯源轮的首次关键数字
        if rtype == "probe" and probe_src is not None:
            rec["probe_source_round"] = probe_src["round"]
            rec["probe_expected"] = probe_src["key_number"]
            expected = probe_src["key_number"]
            rec["probe_hit"] = bool(
                expected and expected in _normalize_number(resp["answer"])
            )

        rounds_data.append(rec)
        d = rec["facts_diff"]
        extra = ""
        if rtype == "probe":
            extra = f" | 探针{'命中' if rec.get('probe_hit') else '未命中'}(期望 {rec.get('probe_expected')})"
        # token 行：基线/真实/节省/节省率（None 时显示 N/A）
        tk = (f" | tok 基线={rec.get('baseline_tokens') or 'N/A'}"
              f" 真实={rec.get('prompt_tokens') or 'N/A'}"
              f" 节省={rec.get('token_saved') if rec.get('token_saved') is not None else 'N/A'}")
        if rec.get("token_saved_rate") is not None:
            tk += f"({rec['token_saved_rate']:.1%})"
        print(
            f"[stability] 第 {round_tag} 轮（{rtype}）facts 增{d['added']}/改{d['updated']}/删{d['deleted']}"
            f" | active={rec['facts_active_total']} | l2覆盖={l2_covered} | 耗时={rec['elapsed']}s{extra}{tk}"
        )
        return rec

    # ---------------- 主循环：数据轮与探针轮交替 ----------------
    round_tag = 0
    for data_round in range(1, args.max_rounds + 1):
        item = _pick_question(dataset, data_round, args.mode)
        round_tag += 1
        rec = _do_round(round_tag, item.get("question", ""), "data")
        # 数据轮答案含关键数字时纳入探针溯源池
        if rec.get("answer") and not rec.get("error"):
            key_num = _extract_key_number(rec["answer"])
            if key_num:
                probe_pool.append({
                    "round": round_tag,
                    "question": item.get("question", ""),
                    "key_number": key_num,
                })

        # 到达探针时点且溯源池非空：重述最早一轮的问题，检验数字是否漂移
        if args.probe_every > 0 and data_round % args.probe_every == 0 and probe_pool:
            src = probe_pool[0]  # 固定溯源最早一轮，最大化历史跨度
            round_tag += 1
            probe_q = f"根据我们之前的对话直接回答：{src['question']}"
            _do_round(round_tag, probe_q, "probe", probe_src=src)

    # ---------------- 汇总指标计算（ ----------------
    data_recs = [r for r in rounds_data if r["type"] == "data"]
    probe_recs = [r for r in rounds_data if r["type"] == "probe"]
    valid_recs = [r for r in rounds_data if not r.get("error")]

    final_active = valid_recs[-1]["facts_active_total"] if valid_recs else 0

    # 数字一致率：探针命中数 / 探针总数（无探针时为 None）
    probe_hits = sum(1 for r in probe_recs if r.get("probe_hit"))
    probe_total = len(probe_recs)
    consistency = round(probe_hits / probe_total, 4) if probe_total else None

    # L2 压缩 token 节省汇总：仅统计成功轮且有有效 token 字段者
    # 基线口径：固定基础开销 + 历史全量 token + 当前问题 token
    #   固定基础开销 = 第 1 轮真实 prompt_tokens - 第 1 轮问题 token
    #   （近似 system prompt + 检索结果 + 推理框架提示，假设各轮近似不变）
    tok_recs = [r for r in valid_recs
                if isinstance(r.get("prompt_tokens"), int)
                and isinstance(r.get("question_tokens"), int)]
    # 推算固定基础开销：仅当第 1 轮成功且 question_tokens 有效时
    if tok_recs and tok_recs[0].get("history_tokens") is not None:
        first = tok_recs[0]
        # 第 1 轮历史为空，history_tokens=0；真实 prompt = 基础开销 + 问题 token
        base_overhead = max(0, first["prompt_tokens"] - first["question_tokens"])
        # 倒填每轮基线/节省
        for r in tok_recs:
            ht = r.get("history_tokens") or 0
            bl = base_overhead + ht + r["question_tokens"]
            r["baseline_tokens"] = bl
            saved = bl - r["prompt_tokens"]
            r["token_saved"] = saved
            r["token_saved_rate"] = round(saved / bl, 4) if bl > 0 else None
        sum_baseline = sum(r["baseline_tokens"] for r in tok_recs)
        sum_real = sum(r["prompt_tokens"] for r in tok_recs)
        sum_saved = sum(r["token_saved"] for r in tok_recs)
        # 末轮（长程场景的代表轮）：基线、真实、节省、节省率
        last = tok_recs[-1]
        summary_token = {
            "固定基础开销": base_overhead,
            "统计轮数": len(tok_recs),
            "累计基线token": sum_baseline,
            "累计真实token": sum_real,
            "累计节省token": sum_saved,
            "累计节省率": round(sum_saved / sum_baseline, 4) if sum_baseline > 0 else None,
            "末轮基线token": last["baseline_tokens"],
            "末轮真实token": last["prompt_tokens"],
            "末轮节省token": last["token_saved"],
            "末轮节省率": last.get("token_saved_rate"),
        }
    else:
        summary_token = None

    summary = {
        "session_id": session_id,
        "mode": args.mode,
        "数据轮数": len(data_recs),
        "探针轮数": probe_total,
        "失败轮数": sum(1 for r in rounds_data if r.get("error")),
        "数字一致率": consistency,
        "探针命中数": probe_hits,
        "探针总数": probe_total,
        "最终active事实数": final_active,
        "token节省": summary_token,
    }

    # 配置告警：超过 L2 保留窗口（默认 4 轮）仍无摘要状态，说明服务端开关未生效
    if len(data_recs) > 5 and not any(r.get("l2_covered") for r in data_recs):
        print("[stability] 警告：多轮后 l2_summary 仍为空，请检查服务端 "
              "enable_l2 / l2_strategy=llm 是否已开启")
    if len(data_recs) > 3 and final_active == 0:
        print("[stability] 警告：多轮后无 active facts，请检查服务端 "
              "enable_session_facts 是否已开启（或 facts 后台任务持续失败，查看服务日志）")

    result = {"summary": summary, "rounds": rounds_data}
    # 输出文件名：--tag 用于 A/B 对比（如 session_facts_stability_on.json / _off.json）
    suffix = f"_{args.tag}" if args.tag else ""
    json_path = EVAL_DIR / f"session_facts_stability{suffix}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    md_path = _write_markdown_report(result, EVAL_DIR / f"session_facts_stability{suffix}.md")

    print("\n===== session_facts 验证摘要 =====")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"\n[stability] JSON 明细: {json_path}")
    print(f"[stability] Markdown 报告: {md_path}")


if __name__ == "__main__":
    main()
