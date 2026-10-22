# -*- coding: utf-8 -*-
"""
L2 LLM 增量摘要器：多轮对话记忆的滚动压缩（LLM 版）。

与 src/context_compression.py 中的 L2HistoryCompressor（纯规则版）互补：
- 规则版：固定模板拼接（主题/结论各截 50 字），零成本但语义细节丢失严重，
  第三轮后指代与关键数字基本不可用；
- 本版：把"已持久化的滚动摘要 + 新增对话轮次"交给 LLM 融合为更新后的摘要，
  保留公司名、文档名、年份、关键数字、结论与用户口径偏好；
  用户后续修改/否定过的内容以最新表述为准（增量融合天然解决冲突）。

增量机制（摘要状态持久化在会话存储 sessions.metadata）：
- summary: 滚动摘要文本；covered_rounds: 摘要已覆盖的历史轮数；
- 每次请求仅把"上次摘要之后新完成的轮次"折叠进摘要，
  LLM 调用成本与会话总长度解耦（稳态每轮最多 1 次短调用）；
- 无新增轮次时直接复用已存摘要，零 LLM 调用。

降级策略（不阻塞主链路）：
- LLM 调用失败且已有旧摘要：沿用旧摘要，未覆盖的轮次以原文拼接
  （信息无损，下轮请求会重试折叠同一批轮次）；
- LLM 调用失败且无旧摘要：回退到 L2HistoryCompressor 规则摘要。

依赖：src.api_requests.async_chat_completion（内置 llm 桶限流与 300s 超时）。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from src.api_requests import async_chat_completion
from src.context_compression import L2HistoryCompressor, Message

logger = logging.getLogger(__name__)

# 系统提示：定义"旧摘要 + 新增轮次 -> 新摘要"的融合规则
_SYSTEM_PROMPT = (
    "你是多轮对话记忆压缩助手。给你一段已有多轮对话摘要和若干新增对话轮次，"
    "请融合为一份更新后的对话摘要。要求："
    "1. 保留关键事实：公司/产品名称、文档名称、年份、关键数字与结论、"
    "用户明确提出的口径或偏好；"
    "2. 用户对先前内容的修改或否定，以最新表述为准，被否定的内容不再保留；"
    "3. 用第三人称客观陈述，不要使用对话格式，不要添加任何解释或前缀；"
    "4. 只输出更新后的摘要文本本身。"
)


@dataclass
class L2SummaryResult:
    """compress_history 的返回结果。

    history:        压缩后的历史（1 条摘要占位对 + 最近 N 轮完整记录，原 dict 引用不修改）；
    summary:        最新滚动摘要（调用方据此持久化）；
    covered_rounds: 摘要覆盖的历史轮数（调用方据此持久化）；
    used_llm:       本次是否实际调用了 LLM（复用旧摘要时为 False）；
    degraded:       是否发生降级（LLM 失败回退旧摘要/规则摘要）。
    """

    history: list[dict] = field(default_factory=list)
    summary: str = ""
    covered_rounds: int = 0
    used_llm: bool = False
    degraded: bool = False


class L2LLMSummarizer:
    """L2 LLM 增量摘要器。

    使用方式（每个请求一次）：
        stored_summary, covered = await storage.get_l2_summary(session_id)
        result = await summarizer.compress_history(history, stored_summary, covered)
        # result.history 喂给下游推理；result.summary/covered_rounds 写回存储
    """

    def __init__(
        self,
        max_rounds: int = 4,
        model: str = "qwen-plus",
        summary_max_chars: int = 600,
        round_answer_max_chars: int = 1500,
        chat_fn: Callable[..., Awaitable[str]] = async_chat_completion,
    ) -> None:
        self.max_rounds = max_rounds                # 保留完整记录的最近轮数（与规则版语义一致）
        self.model = model                          # 摘要使用的 LLM 模型
        self.summary_max_chars = summary_max_chars  # 摘要长度上限（字），超出硬截断
        self.round_answer_max_chars = round_answer_max_chars  # 送入 LLM 的单轮回答截断长度（控制 prompt 成本）
        self._chat_fn = chat_fn                     # 可注入的 chat 函数（默认 AGICTO 异步出口，测试可替换）
        # 规则压缩器实例：max_rounds=0 时 compress 只输出覆盖全部输入的摘要消息，
        # 用于"LLM 失败且无旧摘要"场景的降级兜底
        self._rule_fallback = L2HistoryCompressor(max_rounds=0)

    async def compress_history(
        self,
        history: list[dict],
        stored_summary: str = "",
        covered_rounds: int = 0,
    ) -> L2SummaryResult:
        """压缩对话历史：早期轮次折叠进 LLM 滚动摘要，最近 max_rounds 轮原样保留。

        history:        会话存储中的完整历史 [{question, answer/final_answer, ...}]；
        stored_summary: 上次请求持久化的滚动摘要（首轮为空串）；
        covered_rounds: 该摘要已覆盖的历史轮数（首轮为 0）。
        """
        total = len(history)
        # 1) 未超保留窗口：无需压缩，原样透传，摘要状态保持不变
        if total <= self.max_rounds:
            return L2SummaryResult(
                history=list(history),
                summary=stored_summary,
                covered_rounds=covered_rounds,
            )

        # 2) 计算摘要目标覆盖轮数、最近保留轮与待折叠的新增轮次
        target_cover = total - self.max_rounds
        recent = history[target_cover:]
        # covered_rounds 异常大于 target_cover（如历史被裁剪过）时按 0 增量处理
        delta = history[covered_rounds:target_cover] if covered_rounds < target_cover else []

        summary, used_llm, degraded = stored_summary, False, False

        # 3) 有新增轮次：调用 LLM 把"旧摘要 + 新增轮次"融合为新摘要
        if delta:
            try:
                summary = await self._merge_summary(stored_summary, delta)
                used_llm = True
            except Exception as exc:
                degraded = True
                logger.warning("L2 LLM 摘要失败，进入降级路径: %s", exc)
                if stored_summary:
                    # 3a) 已有旧摘要：沿用（covered_rounds 不推进，下轮重试同一批 delta）；
                    # 未覆盖的 delta 轮以原文拼接在摘要之后，保证本轮信息无损
                    compressed = (
                        [{"question": "[对话历史摘要]", "final_answer": stored_summary}]
                        + list(history[covered_rounds:target_cover])
                        + list(recent)
                    )
                    return L2SummaryResult(
                        history=compressed,
                        summary=stored_summary,
                        covered_rounds=covered_rounds,
                        degraded=True,
                    )
                # 3b) 无旧摘要：回退规则摘要（覆盖全部早期轮，摘要状态可正常推进）
                summary = self._rule_summary(history[:target_cover])
        elif not summary:
            # 4) 无新增轮但摘要为空（异常状态：摘要丢失而 covered 已推进）：规则兜底重建
            summary = self._rule_summary(history[:target_cover])
            degraded = True

        # 5) 组装：1 条摘要占位对 + 最近 max_rounds 轮完整记录（原 dict 引用，内容不修改）
        compressed = [{"question": "[对话历史摘要]", "final_answer": summary}, *recent]
        return L2SummaryResult(
            history=compressed,
            summary=summary,
            covered_rounds=target_cover,
            used_llm=used_llm,
            degraded=degraded,
        )

    async def _merge_summary(self, old_summary: str, delta_rounds: list[dict]) -> str:
        """调用 LLM 把旧摘要与新增轮次融合为新摘要，返回截断后的摘要文本。"""
        human = (
            f"【已有对话摘要】\n{old_summary or '（空）'}\n\n"
            f"【新增对话轮次】\n{self._render_rounds(delta_rounds)}\n\n"
            f"请输出更新后的对话摘要（不超过{self.summary_max_chars}字）："
        )
        text = await self._chat_fn(
            model=self.model,
            temperature=0.1,
            system_content=_SYSTEM_PROMPT,
            human_content=human,
        )
        text = (text or "").strip()
        if not text:
            raise RuntimeError("L2 LLM 摘要返回空内容")
        # 硬截断兜底：防止模型不遵守长度指令导致摘要无限增长
        return text[: self.summary_max_chars]

    def _render_rounds(self, rounds: list[dict]) -> str:
        """把待折叠轮次渲染为"第N轮 问/答"文本，作为 LLM 的输入材料。"""
        lines: list[str] = []
        for i, turn in enumerate(rounds, 1):
            q = (turn.get("question", "") or "").strip()
            # 存储记录为 answer 键，推理链路为 final_answer 键，两者兼容
            a = (turn.get("final_answer") or turn.get("answer", "") or "").strip()
            # 单轮回答截断：控制 prompt 长度与调用成本（摘要只需结论粒度）
            if len(a) > self.round_answer_max_chars:
                a = a[: self.round_answer_max_chars]
            lines.append(f"第{i}轮\n问：{q}\n答：{a}")
        return "\n\n".join(lines)

    def _rule_summary(self, early_rounds: list[dict]) -> str:
        """规则摘要兜底：把早期轮次转为 Message 序列后复用 L2HistoryCompressor。"""
        msgs: list[Message] = []
        for turn in early_rounds:
            q = (turn.get("question", "") or "").strip()
            a = (turn.get("final_answer") or turn.get("answer", "") or "").strip()
            if q:
                msgs.append(Message(role="user", content=q))
            if a:
                msgs.append(Message(role="assistant", content=a))
        if not msgs:
            return L2HistoryCompressor._FALLBACK_SUMMARY
        # max_rounds=0：compress 返回仅含 1 条覆盖全部输入的摘要消息
        compressed = self._rule_fallback.compress(msgs)
        return compressed[0].content if compressed else L2HistoryCompressor._FALLBACK_SUMMARY


# ==================== 无网络自测（注入假 chat_fn，不调用真实 LLM） ====================

if __name__ == "__main__":
    import asyncio

    async def _main() -> None:
        # 构造 7 轮测试历史（question/answer 键，与会话存储格式一致）
        qa_pairs = [
            (f"第{i}轮问题：公司{i}的营收是多少？", f"第{i}轮结论：公司{i}营收为{i}00亿元。")
            for i in range(1, 8)
        ]
        history = [{"question": q, "answer": a} for q, a in qa_pairs]

        # ---- 用例 1：未超窗（4 轮 <= max_rounds=4）原样透传 ----
        llm = L2LLMSummarizer(max_rounds=4)
        r1 = await llm.compress_history(history[:4])
        assert r1.history == history[:4] and r1.summary == "" and r1.covered_rounds == 0
        assert not r1.used_llm and not r1.degraded
        print("用例 1 通过：未超窗原样透传")

        # ---- 用例 2：正常 LLM 融合（假 chat_fn 返回固定摘要）----
        calls: list[str] = []

        async def fake_chat(model: str, temperature: float,
                            system_content: str, human_content: str) -> str:
            calls.append(human_content)
            return "用户询问了公司1至公司5的营收，结论分别为100至500亿元。"

        llm_ok = L2LLMSummarizer(max_rounds=4, chat_fn=fake_chat)
        r2 = await llm_ok.compress_history(history, stored_summary="", covered_rounds=0)
        # 7 轮历史：覆盖前 3 轮，保留最近 4 轮
        assert r2.used_llm and not r2.degraded
        assert r2.covered_rounds == 3 and len(r2.history) == 5
        assert r2.history[0]["question"] == "[对话历史摘要]"
        assert "公司1至公司5" in r2.history[0]["final_answer"]
        # 最近 4 轮原文引用不变
        assert r2.history[1:] == history[3:]
        # 送入 LLM 的材料只含前 3 轮（增量折叠）
        assert "第3轮问题" in calls[0] and "第4轮问题" not in calls[0]
        print("用例 2 通过：LLM 增量融合 + 最近轮原样保留")

        # ---- 用例 3：无新增轮次时复用旧摘要，零 LLM 调用 ----
        calls.clear()
        r3 = await llm_ok.compress_history(history, stored_summary=r2.summary,
                                           covered_rounds=r2.covered_rounds)
        assert not calls, "无新增轮次不应调用 LLM"
        assert not r3.used_llm and r3.summary == r2.summary and r3.covered_rounds == 3
        print("用例 3 通过：无新增轮次复用旧摘要")

        # ---- 用例 4：LLM 失败且有旧摘要 -> 沿用旧摘要 + delta 轮原文拼接 ----
        async def fail_chat(**kwargs) -> str:
            raise RuntimeError("模拟 LLM 超时")

        llm_fail = L2LLMSummarizer(max_rounds=4, chat_fn=fail_chat)
        r4 = await llm_fail.compress_history(history, stored_summary="旧摘要", covered_rounds=2)
        assert r4.degraded and not r4.used_llm
        assert r4.summary == "旧摘要" and r4.covered_rounds == 2  # 状态不推进，下轮重试
        # 结构：摘要占位 + 未覆盖的第3轮原文 + 最近4轮 = 6 条
        assert len(r4.history) == 6 and r4.history[1] == history[2]
        print("用例 4 通过：LLM 失败沿用旧摘要且信息无损")

        # ---- 用例 5：LLM 失败且无旧摘要 -> 回退规则摘要 ----
        r5 = await llm_fail.compress_history(history, stored_summary="", covered_rounds=0)
        assert r5.degraded and r5.covered_rounds == 3
        assert "用户之前询问了" in r5.summary  # 规则摘要句式
        assert r5.history[1:] == history[3:]
        print("用例 5 通过：LLM 失败回退规则摘要")

        print("\n全部用例通过")

    asyncio.run(_main())
