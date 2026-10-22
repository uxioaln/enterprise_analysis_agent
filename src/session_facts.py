# -*- coding: utf-8 -*-
"""
会话关键事实管理器：从每轮问答中抽取原子事实，冲突裁决后写入 session_facts 表。

定位：L2 LLM 增量摘要（src/l2_llm_summarizer.py）的增强方案（方案二）。
- 摘要解决"对话讲了什么"的宏观背景，但关键数字/结论在长摘要中仍可能被稀释；
- 本模块把"公司名/文档名/年份/关键数字/结论/用户口径"抽成独立原子事实持久化，
  检索时随摘要一起注入 prompt，保证关键数字级信息在多轮后仍精确可用。

冲突裁决机制（参考 Mem0 四操作，简化实现）：
- ADD：新事实与现有事实不重复，直接新增；
- UPDATE：新事实修正/更新了某条现有事实（如数字口径变化），原地更新保持 fact_id 稳定；
- DELETE：新事实明确否定了某条现有事实，标记 deleted；
- NOOP：语义重复，不做任何操作。
候选检索简化：会话级事实量小（上限几十条），不走向量检索，
用字符 bigram 重合度在内存中初选候选，最终由 LLM 裁决。

LLM 调用成本：每轮问答最多 2 次短调用（抽取 1 次 + 裁决 1 次），
无候选冲突的新事实直接 ADD 不触发裁决调用；
任何 LLM 失败均整体跳过本轮写入（skipped=True），不影响主服务链路。

依赖：src.api_requests.async_chat_completion（内置 llm 桶限流与 300s 超时）。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Awaitable, Callable

from json_repair import repair_json

from src.api_requests import async_chat_completion

logger = logging.getLogger(__name__)

# 事实状态常量（与 session_facts.status 列取值一致）
STATUS_ACTIVE = "active"
STATUS_DELETED = "deleted"

# 抽取提示：从单轮问答中抽取原子事实，输出 JSON 数组
_EXTRACT_SYSTEM_PROMPT = (
    "你是事实抽取助手。从一轮问答中抽取需要长期记住的原子事实。"
    "要求："
    "1. 只抽取客观关键事实：公司/产品名称、文档名称、年份、关键数字与结论、"
    "用户明确提出的口径或偏好；"
    "2. 每条事实独立完整、脱离上下文也能理解（不得使用“该公司”“上述文档”等指代）；"
    "3. 忽略寒暄、过程性描述与无信息量的内容；"
    "4. 严格输出 JSON：{\"facts\": [\"事实1\", \"事实2\"]}，无事实时输出 {\"facts\": []}。"
)

# 裁决提示：对每条新事实与其相似旧事实做 ADD/UPDATE/DELETE/NOOP 裁决
_ADJUDICATE_SYSTEM_PROMPT = (
    "你是记忆冲突裁决助手。给你若干条“新事实”，每条附带会话中已存在的相似旧事实"
    "（含 fact_id）。请逐条裁决，操作定义："
    "ADD：新事实与所有旧事实都不重复，需要新增（target_id 填 null，new_text 填新事实原文）；"
    "UPDATE：新事实修正或更新了某条旧事实（如数字、结论变化），"
    "target_id 填被更新的旧事实 fact_id，new_text 填合并后的最新事实文本；"
    "DELETE：新事实明确否定了某条旧事实（如用户推翻先前结论），"
    "target_id 填被否定的旧事实 fact_id，new_text 填空串；"
    "NOOP：新事实与某条旧事实语义重复，无需任何操作（target_id 填 null，new_text 填空串）。"
    "严格输出 JSON：{\"ops\": [{\"fact\": \"新事实原文\", \"op\": \"ADD|UPDATE|DELETE|NOOP\", "
    "\"target_id\": 数字或null, \"new_text\": \"...\"}]}，ops 数量必须与新事实数量一致。"
)


@dataclass
class FactUpdateReport:
    """一轮事实更新的统计报告。

    extracted: 本轮从问答中抽取到的原子事实数；
    added/updated/deleted/noop: 四操作各自执行的次数；
    skipped: 是否因 LLM 失败整体跳过本轮写入（主链路不受影响）。
    """

    extracted: int = 0
    added: int = 0
    updated: int = 0
    deleted: int = 0
    noop: int = 0
    skipped: bool = False


def _bigrams(text: str) -> set[str]:
    """提取文本的字符 bigram 集合（去除空白与标点，仅用于候选粗筛）。"""
    cleaned = "".join(ch for ch in text if ch.isalnum())
    if len(cleaned) < 2:
        return {cleaned} if cleaned else set()
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}


def _overlap_score(a: set[str], b: set[str]) -> float:
    """两个 bigram 集合的重合度：|交| / min(|A|, |B|)，对短句更宽容。"""
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, min(len(a), len(b)))


def _parse_llm_json(text: str) -> dict:
    """解析 LLM 返回的 JSON 文本：json_repair 修复兜底，兼容返回 str 或已解析对象。"""
    repaired = repair_json(text or "", return_objects=True)
    # return_objects=True 时已解析为 dict/list；为 str 时再走 json.loads
    if isinstance(repaired, dict):
        return repaired
    try:
        parsed = json.loads(repaired or "{}")
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def format_facts_for_prompt(facts: list[dict]) -> str:
    """把 active 事实列表渲染为注入 prompt 的“关键事实”文本块。"""
    lines = [f"- {f['fact_text']}" for f in facts if f.get("fact_text")]
    return "关键事实：\n" + "\n".join(lines) if lines else ""


class SessionFactsManager:
    """会话关键事实管理器：抽取 -> 候选粗筛 -> LLM 四操作裁决 -> 落库。

    使用方式（每轮问答完成后后台调用一次）：
        report = await manager.update_session_facts(session_id, question, answer)
    """

    def __init__(
        self,
        storage,
        model: str = "qwen-plus",
        max_facts: int = 50,
        answer_max_chars: int = 1500,
        candidate_top_k: int = 5,
        candidate_min_score: float = 0.1,
        chat_fn: Callable[..., Awaitable[str]] = async_chat_completion,
    ) -> None:
        self.storage = storage                      # 会话存储后端（SQLite/内存，需实现 facts CRUD）
        self.model = model                          # 抽取与裁决使用的 LLM 模型
        self.max_facts = max_facts                  # 单会话 active 事实上限，超出后跳过新增
        self.answer_max_chars = answer_max_chars    # 送入 LLM 的回答截断长度（控制 prompt 成本）
        self.candidate_top_k = candidate_top_k      # 每条新事实参与裁决的候选旧事实上限
        self.candidate_min_score = candidate_min_score  # 候选粗筛的最低 bigram 重合度
        self._chat_fn = chat_fn                     # 可注入的 chat 函数（默认 AGICTO 异步出口）

    async def update_session_facts(
        self, session_id: str, question: str, answer: str
    ) -> FactUpdateReport:
        """从最新一轮问答中抽取事实并裁决落库，返回统计报告。

        任何 LLM 调用失败都整体跳过本轮写入（skipped=True），
        已持久化的旧事实不受影响，下一轮问答会带着新内容重新抽取裁决。
        """
        report = FactUpdateReport()

        # 第 1 步：LLM 抽取本轮问答中的原子事实
        try:
            new_facts = await self._extract_facts(question, answer)
        except Exception as exc:
            logger.warning("会话事实抽取失败，跳过本轮写入: %s", exc)
            report.skipped = True
            return report
        report.extracted = len(new_facts)
        if not new_facts:
            return report

        # 第 2 步：读出当前会话全部 active 旧事实，作为冲突候选池
        active_facts = await self.storage.get_active_facts(session_id)

        # 第 3 步：逐条新事实粗筛候选；无候选的直接 ADD，有候选的攒批裁决
        pending: list[tuple[str, list[dict]]] = []  # (新事实, 候选旧事实列表)
        for fact_text in new_facts:
            candidates = self._shortlist_candidates(fact_text, active_facts)
            if not candidates:
                # 无任何相似旧事实：必然 ADD，无需消耗 LLM 裁决调用
                if len(active_facts) + report.added >= self.max_facts:
                    continue  # 超出单会话事实上限，跳过新增
                await self.storage.insert_fact(session_id, fact_text)
                report.added += 1
            else:
                pending.append((fact_text, candidates))

        # 第 4 步：有候选冲突的新事实，批量交给 LLM 做四操作裁决
        if pending:
            try:
                ops = await self._adjudicate(pending)
            except Exception as exc:
                logger.warning("会话事实裁决失败，跳过本轮裁决写入: %s", exc)
                report.skipped = True
                return report
            # 第 5 步：按裁决结果落库（target_id 无效的操作安全跳过）
            active_by_id = {f["fact_id"]: f for f in active_facts}
            for op in ops:
                action = str(op.get("op", "")).upper()
                target_id = op.get("target_id")
                new_text = (op.get("new_text") or "").strip()
                if action == "ADD" and new_text:
                    if len(active_facts) + report.added >= self.max_facts:
                        continue
                    await self.storage.insert_fact(session_id, new_text)
                    report.added += 1
                elif action == "UPDATE" and new_text and target_id in active_by_id:
                    await self.storage.update_fact(int(target_id), new_text)
                    report.updated += 1
                elif action == "DELETE" and target_id in active_by_id:
                    await self.storage.mark_fact_status(int(target_id), STATUS_DELETED)
                    report.deleted += 1
                else:
                    # NOOP 或非法输出：不计数也不落库（NOOP 计数仅用于观测）
                    if action == "NOOP":
                        report.noop += 1
        return report

    async def _extract_facts(self, question: str, answer: str) -> list[str]:
        """调用 LLM 从单轮问答中抽取原子事实，返回事实文本列表。"""
        # 回答截断：控制 prompt 长度与调用成本（事实抽取只需结论粒度）
        truncated_answer = answer[: self.answer_max_chars]
        human = (
            f"【用户问题】\n{question}\n\n"
            f"【回答】\n{truncated_answer}\n\n"
            "请抽取原子事实，输出 JSON："
        )
        text = await self._chat_fn(
            model=self.model,
            temperature=0.0,
            system_content=_EXTRACT_SYSTEM_PROMPT,
            human_content=human,
        )
        # qwen-plus 仅支持 json_object：prompt 约束 + json_repair 解析兜底
        parsed = _parse_llm_json(text or "")
        facts = parsed.get("facts", [])
        if not isinstance(facts, list):
            return []
        # 过滤空串与非字符串项，统一去空白
        return [str(f).strip() for f in facts if str(f).strip()]

    def _shortlist_candidates(self, fact_text: str, active_facts: list[dict]) -> list[dict]:
        """用字符 bigram 重合度为新事实粗筛候选旧事实（内存计算，不走向量检索）。"""
        target = _bigrams(fact_text)
        scored = [
            (f, _overlap_score(target, _bigrams(f.get("fact_text", ""))))
            for f in active_facts
        ]
        # 达到最低重合度的按分数降序取 top_k，作为 LLM 裁决的候选集
        matched = [(f, s) for f, s in scored if s >= self.candidate_min_score]
        matched.sort(key=lambda x: x[1], reverse=True)
        return [f for f, _ in matched[: self.candidate_top_k]]

    async def _adjudicate(self, pending: list[tuple[str, list[dict]]]) -> list[dict]:
        """把"新事实 + 候选旧事实"批量交给 LLM 裁决，返回四操作列表。"""
        # 渲染裁决输入：每条新事实附候选旧事实（fact_id + 文本）
        blocks: list[str] = []
        for i, (fact_text, candidates) in enumerate(pending, 1):
            cand_lines = "\n".join(
                f"  - fact_id={c['fact_id']}: {c['fact_text']}" for c in candidates
            )
            blocks.append(f"新事实{i}：{fact_text}\n相似旧事实：\n{cand_lines}")
        human = "\n\n".join(blocks) + "\n\n请逐条裁决，输出 JSON："
        text = await self._chat_fn(
            model=self.model,
            temperature=0.0,
            system_content=_ADJUDICATE_SYSTEM_PROMPT,
            human_content=human,
        )
        parsed = _parse_llm_json(text or "")
        ops = parsed.get("ops", [])
        return ops if isinstance(ops, list) else []


# ==================== 无网络自测（注入假 chat_fn，不调用真实 LLM） ====================

if __name__ == "__main__":
    import asyncio

    async def _main() -> None:
        from app.storage import InMemorySessionStorage

        storage = InMemorySessionStorage()
        session_id = "facts-test"

        # ---- 用例 1：抽取 + 无候选直接 ADD（仅 1 次抽取调用，无裁决调用） ----
        calls: list[str] = []

        async def fake_chat_extract(model: str, temperature: float,
                                    system_content: str, human_content: str) -> str:
            calls.append(system_content)
            return '{"facts": ["公司A 2023年营收为100亿元", "公司A 2023年净利润为10亿元"]}'

        mgr = SessionFactsManager(storage=storage, chat_fn=fake_chat_extract)
        r1 = await mgr.update_session_facts(session_id, "公司A 2023年营收和净利润？", "营收100亿，净利润10亿")
        assert r1.extracted == 2 and r1.added == 2 and not r1.skipped
        assert len(calls) == 1  # 无候选冲突，不触发裁决调用
        facts = await storage.get_active_facts(session_id)
        assert len(facts) == 2
        print("用例 1 通过：无候选直接 ADD")

        # ---- 用例 2：有候选走 LLM 裁决（UPDATE 保持 fact_id 稳定） ----
        async def fake_chat_adjudicate(model: str, temperature: float,
                                       system_content: str, human_content: str) -> str:
            if "事实抽取" in system_content:
                return '{"facts": ["公司A 2023年营收修正为120亿元"]}'
            # 裁决调用：返回 UPDATE，target_id 指向第 1 条事实
            fid = facts[0]["fact_id"]
            return json.dumps({"ops": [{"fact": "公司A 2023年营收修正为120亿元",
                                        "op": "UPDATE", "target_id": fid,
                                        "new_text": "公司A 2023年营收为120亿元（修正后）"}]},
                              ensure_ascii=False)

        mgr2 = SessionFactsManager(storage=storage, chat_fn=fake_chat_adjudicate)
        r2 = await mgr2.update_session_facts(session_id, "营收数据修正一下", "营收修正为120亿元")
        assert r2.extracted == 1 and r2.updated == 1 and not r2.skipped
        facts2 = await storage.get_active_facts(session_id)
        assert len(facts2) == 2  # UPDATE 不增加条数
        updated = [f for f in facts2 if f["fact_id"] == facts[0]["fact_id"]][0]
        assert updated["version"] == 2 and "120亿" in updated["fact_text"]
        print("用例 2 通过：候选冲突走裁决 UPDATE，fact_id 稳定")

        # ---- 用例 3：裁决 DELETE + NOOP ----
        async def fake_chat_delete(model: str, temperature: float,
                                   system_content: str, human_content: str) -> str:
            if "事实抽取" in system_content:
                return '{"facts": ["公司A 2023年净利润数据作废"]}'
            fid = facts2[1]["fact_id"]  # 净利润事实
            return json.dumps({"ops": [{"fact": "公司A 2023年净利润数据作废",
                                        "op": "DELETE", "target_id": fid, "new_text": ""}]},
                              ensure_ascii=False)

        mgr3 = SessionFactsManager(storage=storage, chat_fn=fake_chat_delete)
        r3 = await mgr3.update_session_facts(session_id, "净利润数据作废", "好的，已作废")
        assert r3.deleted == 1
        facts3 = await storage.get_active_facts(session_id)
        assert len(facts3) == 1  # 只剩营收事实
        print("用例 3 通过：裁决 DELETE 标记删除")

        # ---- 用例 4：LLM 失败整体跳过，旧事实不受影响 ----
        async def fake_chat_fail(model: str, temperature: float,
                                 system_content: str, human_content: str) -> str:
            raise RuntimeError("模拟 LLM 超时")

        mgr4 = SessionFactsManager(storage=storage, chat_fn=fake_chat_fail)
        r4 = await mgr4.update_session_facts(session_id, "新问题", "新回答")
        assert r4.skipped and r4.extracted == 0
        facts4 = await storage.get_active_facts(session_id)
        assert facts4 == facts3  # 旧事实原样保留
        print("用例 4 通过：LLM 失败整体跳过，旧事实不受影响")

        # ---- 用例 5：format_facts_for_prompt 渲染注入文本 ----
        block = format_facts_for_prompt(facts4)
        assert block.startswith("关键事实：") and "120亿" in block
        assert format_facts_for_prompt([]) == ""
        print("用例 5 通过：facts 注入文本渲染")

        print("全部 5 个用例通过")

    asyncio.run(_main())
