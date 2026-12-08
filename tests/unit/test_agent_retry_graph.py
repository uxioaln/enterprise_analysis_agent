# -*- coding: utf-8 -*-
# 单元测试：StateGraph 图内置信度重试回环、checkpointer 断点续跑与人机 interrupt
#
# 覆盖范围：
#   1. 图内重试回环（app/agent.py）
#      - retry_loop.enable=false 时线性直出（行为同四节点线性图）
#      - 低置信度触发 rewrite_query 改写重试，达标后 finalize 输出
#      - 重试次数用尽 forced_exit，采纳历史 overall 最优轮答案
#      - 改写信息（strategy/rationale）回填最近一轮 retry_metadata
#   2. 人机 interrupt + checkpointer 断点续跑
#      - human_review 开启且低置信度时 human_gate 挂起，返回 interrupt 负载
#      - 共享 checkpointer 跨 ToolAgent 实例按 thread_id(session_id) 恢复
#      - resume("accept") 采纳当前最优答案结束；resume("retry") 继续改写重试
#   3. 链路透传
#      - Pipeline.answer_with_tools 从在线配置注入 retry_config 并透传 session_id/resume
#      - PipelineService.answer_question_sync 透传 session_id/resume_decision
#      - process_chat 收到 interrupted 答案时推 interrupt 事件、不写历史；
#        resume_decision 恢复时跳过历史读取与 L2 压缩
#   4. ChatRequest.resume_decision 入参校验
import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.agent import ToolAgent
from app.schemas import ChatRequest
from app.services import PipelineService, process_chat
from app.storage import InMemorySessionStorage
from src.pipeline import Pipeline
from src.query_rewriter import RewrittenQuery
from src.retrieval_evaluator import ConfidenceScore


# ---------- 假 LLM / 假 processor：无网络调用，驱动图节点流转 ----------


class _FakeLLM:
    """假 LLM：按 system 提示区分"选工具"与"抽参"两步，直接返回 dict。

    对齐 BaseDashscopeProcessor.send_message 的行为（始终返回解析后的 dict），
    使 _chat_json 走 isinstance(text, dict) 分支，不触发 json.loads 二次解析。
    """

    def send_message(self, model, system_content, human_content):
        if "参数抽取器" in system_content:
            return {"company_name": "兴业银行", "query": "不良贷款率"}
        return {"tool": "search_knowledge_base"}


class _FakeProcessor:
    """假 processor：检索返回固定片段，生成返回固定答案，并记录生成调用次数。"""

    def __init__(self):
        self.openai_processor = _FakeLLM()
        self.gen_calls = 0
        # 临时分块库目录（含"兴业银行"条目）：对齐 QuestionsProcessor 的
        # documents_dir 契约，供 load_schema 的公司名归一化匹配（L0 精确命中）；
        # 目录随实例生命周期自动清理
        self._tmp = tempfile.TemporaryDirectory()
        documents_dir = Path(self._tmp.name)
        (documents_dir / "doc.json").write_text(
            json.dumps({"metainfo": {"company_name": "兴业银行", "sha1": "s0"},
                        "content": {"chunks": [], "pages": []}}, ensure_ascii=False),
            encoding="utf-8")
        self.documents_dir = documents_dir

    def _retrieve_for_company(self, company_name, query):
        return [{"text": f"兴业银行2024年不良贷款率为1.07%（查询：{query}）", "page": 57}]

    def generate_answer_from_contexts(self, question, contexts, kind,
                                      company_name=None, retrieval_results=None,
                                      history=None, **kw):
        self.gen_calls += 1
        return {
            "final_answer": "1.07%",
            "step_by_step_analysis": "s",
            "reasoning_summary": "r",
            "relevant_pages": [57],
            "references": ["ref"],
        }


# ---------- mock 评估器 / 改写器 fixtures ----------


@pytest.fixture
def mock_evaluator(monkeypatch):
    """假置信度评估器：按 scores 队列依次返回预置 overall 分，并记录调用。

    节点内为延迟导入（from src.retrieval_evaluator import evaluate），
    直接替换模块属性即可生效；monkeypatch 在测试结束后自动还原。
    """
    state = {"scores": [], "calls": []}

    def fake_evaluate(query, docs, answer, model="qwen-plus"):
        overall = state["scores"].pop(0)
        state["calls"].append({"query": query, "overall": overall})
        return ConfidenceScore(
            overall=overall,
            retrieval_confidence=overall,
            faithfulness=overall,
            completeness=overall,
            critique="c",
            should_retry=overall <= 0.8,
        )

    monkeypatch.setattr("src.retrieval_evaluator.evaluate", fake_evaluate)
    return state


@pytest.fixture
def mock_rewriter(monkeypatch):
    """假查询改写器：在查询后追加限定词，并记录每次改写的入参。"""
    calls = []

    def fake_rewrite(original_query, current_query, critique,
                     prev_docs_summary="", model="qwen-plus"):
        calls.append({"original": original_query, "current": current_query})
        return RewrittenQuery(
            rewritten_query=current_query + "（改写）",
            rewrite_strategy="expand",
            rationale="r",
        )

    monkeypatch.setattr("src.query_rewriter.rewrite_query", fake_rewrite)
    return calls


# 图内重试回环的标准配置（对应 config.json retry_loop 段）
RETRY_CONFIG = {
    "enable": True,
    "max_retries": 2,
    "threshold": 0.8,
    "eval_model": "m",
    "rewrite_model": "m",
    "human_review": False,
}

QUESTION = '"兴业银行" 2024 年不良贷款率'


class TestRetryLoopGraph:
    """图内置信度校验与自动重试回环（evaluate/rewrite_query/finalize 条件边）"""

    def test_linear_output_when_retry_disabled(self):
        """enable=false 时 generate 直出 END：无 confidence 字段，仅生成一次"""
        agent = ToolAgent(processor=_FakeProcessor())
        ans, _ctx = agent.answer(QUESTION, session_id="ut-linear",
                                 retry_config={"enable": False})
        assert ans["final_answer"] == "1.07%"
        assert "confidence" not in ans
        assert agent.processor.gen_calls == 1

    def test_retry_once_then_pass(self, mock_evaluator, mock_rewriter):
        """首轮 0.5 未达标 -> 改写重试 -> 第二轮 0.9 达标，共 2 轮"""
        mock_evaluator["scores"][:] = [0.5, 0.9]
        agent = ToolAgent(processor=_FakeProcessor())
        ans, _ctx = agent.answer(QUESTION, session_id="ut-retry-pass",
                                 retry_config=RETRY_CONFIG)

        rm = ans["retry_metadata"]
        # 达标停止：final_confidence 为达标轮，forced_exit 为 False
        assert ans["confidence"]["overall"] == 0.9
        assert rm["total_attempts"] == 2
        assert rm["forced_exit"] is False
        assert agent.processor.gen_calls == 2
        # 改写信息回填到触发重试的第一轮元数据
        assert rm["rounds"][0]["strategy"] == "expand"
        assert rm["rounds"][0]["rationale"] == "r"
        assert rm["rounds"][0]["confidence"]["overall"] == 0.5
        # 改写基于首轮原始问题（original_question 不随回环漂移）
        assert mock_rewriter[0]["original"] == QUESTION

    def test_forced_exit_adopts_best_answer(self, mock_evaluator, mock_rewriter):
        """三轮均低分（0.4/0.6/0.5）-> forced_exit，采纳历史最优的第 2 轮"""
        mock_evaluator["scores"][:] = [0.4, 0.6, 0.5]
        agent = ToolAgent(processor=_FakeProcessor())
        ans, _ctx = agent.answer(QUESTION, session_id="ut-forced-exit",
                                 retry_config=RETRY_CONFIG)

        rm = ans["retry_metadata"]
        # max_retries=2 即最多 3 轮，轮数用尽强制退出
        assert rm["total_attempts"] == 3
        assert rm["forced_exit"] is True
        # 采纳历史 overall 最优轮（第 2 轮 0.6），而非最后一轮（0.5）
        assert ans["confidence"]["overall"] == 0.6
        assert rm["final_confidence"]["overall"] == 0.6
        # 未达标两轮均触发改写
        assert len(mock_rewriter) == 2


class TestHumanInterrupt:
    """人机 interrupt 挂起与 checkpointer 断点续跑（human_gate 节点）"""

    HUMAN_CONFIG = dict(RETRY_CONFIG, human_review=True)

    def test_interrupt_suspends_with_payload(self, mock_evaluator):
        """human_review 开启且低置信度：invoke 挂起，返回 interrupt 负载"""
        mock_evaluator["scores"][:] = [0.5]
        agent = ToolAgent(processor=_FakeProcessor())
        ans, ctx = agent.answer(QUESTION, session_id="ut-interrupt",
                                retry_config=self.HUMAN_CONFIG)

        assert ans["interrupted"] is True
        payload = ans["interrupt"]
        # 负载携带裁决上下文：类型 / 轮次 / 置信度 / 可选项
        assert payload["type"] == "low_confidence"
        assert payload["attempt"] == 1
        assert payload["confidence"]["overall"] == 0.5
        assert set(payload["options"]) == {"accept", "retry"}
        # 挂起时不产出上下文与最终答案
        assert ctx == []
        assert ans["final_answer"] == ""

    def test_resume_accept_finishes_with_best(self, mock_evaluator, mock_rewriter):
        """resume("accept")：从断点恢复，采纳当前最优答案结束，不再评估/改写"""
        mock_evaluator["scores"][:] = [0.5]
        agent = ToolAgent(processor=_FakeProcessor())
        ans, _ = agent.answer(QUESTION, session_id="ut-resume-accept",
                              retry_config=self.HUMAN_CONFIG)
        assert ans["interrupted"] is True

        # 断点续跑：新建 ToolAgent 实例（模拟新请求），共享 checkpointer 按
        # 同一 thread_id(session_id) 恢复图状态
        resumed = ToolAgent(processor=_FakeProcessor())
        ans2, _ = resumed.answer(QUESTION, session_id="ut-resume-accept",
                                 resume="accept", retry_config=self.HUMAN_CONFIG)

        rm2 = ans2["retry_metadata"]
        assert ans2["final_answer"] == "1.07%"
        # 人工采纳结束：非 forced_exit，轮数保持挂起前的 1 轮
        assert rm2["forced_exit"] is False
        assert rm2["total_attempts"] == 1
        # 恢复后未再触发评估与改写
        assert mock_evaluator["calls"] == [{"query": QUESTION, "overall": 0.5}]
        assert mock_rewriter == []

    def test_resume_retry_continues_loop(self, mock_evaluator, mock_rewriter):
        """resume("retry")：从断点恢复并继续改写重试，第二轮达标后输出"""
        mock_evaluator["scores"][:] = [0.5]
        agent = ToolAgent(processor=_FakeProcessor())
        ans, _ = agent.answer(QUESTION, session_id="ut-resume-retry",
                              retry_config=self.HUMAN_CONFIG)
        assert ans["interrupted"] is True

        mock_evaluator["scores"][:] = [0.9]  # 改写后第二轮达标
        resumed = ToolAgent(processor=_FakeProcessor())
        ans2, _ = resumed.answer(QUESTION, session_id="ut-resume-retry",
                                 resume="retry", retry_config=self.HUMAN_CONFIG)

        rm2 = ans2["retry_metadata"]
        assert rm2["total_attempts"] == 2
        assert ans2["confidence"]["overall"] == 0.9
        # 挂起前的第一轮已回填改写信息（断点状态完整恢复）
        assert rm2["rounds"][0]["strategy"] == "expand"


class TestPipelineRetryConfigInjection:
    """Pipeline.answer_with_tools：从在线配置注入 retry_config 并透传断点参数"""

    def test_retry_config_injected_from_online_config(self, monkeypatch):
        """retry_config 取自 get_config().retry_loop，session_id/resume 原样透传"""
        # 绕过 Pipeline.__init__，仅注入 answer_with_tools 依赖的两个属性
        pipeline = Pipeline.__new__(Pipeline)
        pipeline.run_config = MagicMock(answering_model="qwen-plus")
        pipeline._new_single_question_processor = lambda: object()

        fake_retry_loop = MagicMock(
            enable=True, max_retries=3, threshold=0.7,
            eval_model="e", rewrite_model="r", human_review=True,
        )
        monkeypatch.setattr("app.config.get_config",
                            lambda: MagicMock(retry_loop=fake_retry_loop))

        fake_agent = MagicMock()
        fake_agent.answer.return_value = ({"final_answer": "x"}, [])
        monkeypatch.setattr("app.agent.ToolAgent",
                            MagicMock(return_value=fake_agent))

        result = pipeline.answer_with_tools(QUESTION, session_id="s-inject")

        assert result == {"final_answer": "x"}
        # ToolAgent 以 answering_model 构建
        _, kwargs = fake_agent.answer.call_args
        assert kwargs["session_id"] == "s-inject"
        assert kwargs["resume"] is None
        # retry_config 完整映射在线配置（含 human_review 开关）
        assert kwargs["retry_config"] == {
            "enable": True,
            "max_retries": 3,
            "threshold": 0.7,
            "eval_model": "e",
            "rewrite_model": "r",
            "human_review": True,
        }


class TestServicePassthrough:
    """PipelineService / process_chat：断点参数透传与 interrupt 事件流"""

    @pytest.fixture
    def service(self, mock_pipeline):
        return PipelineService(mock_pipeline)

    @pytest.fixture
    def storage(self):
        return InMemorySessionStorage()

    def test_answer_question_sync_passes_session_and_resume(self, service, mock_pipeline):
        """answer_question_sync 透传 session_id/resume_decision 到 Pipeline"""
        service.answer_question_sync(QUESTION, history=[],
                                     session_id="s-pass", resume_decision="retry")
        _, kwargs = mock_pipeline.answer_single_question.call_args
        assert kwargs["session_id"] == "s-pass"
        assert kwargs["resume"] == "retry"
        assert kwargs["history"] == []

    @pytest.mark.asyncio
    async def test_interrupt_event_and_no_history_write(self, service, storage, mock_pipeline):
        """图挂起时推 interrupt 事件：不含 done，且不写会话历史"""
        mock_pipeline.answer_single_question.return_value = {
            "interrupted": True,
            "interrupt": {"type": "low_confidence", "attempt": 1},
        }
        events = []
        async for msg in process_chat(service, storage, "s-int", QUESTION):
            events.append(_parse_single_sse(msg))

        event_names = [e["event"] for e in events]
        assert "interrupt" in event_names
        assert "done" not in event_names
        interrupt_data = [e for e in events if e["event"] == "interrupt"][0]["data"]
        assert interrupt_data["session_id"] == "s-int"
        assert interrupt_data["payload"]["type"] == "low_confidence"
        # 挂起轮次不落历史，等裁决完成后再统一写入
        assert await storage.get_history("s-int") == []

    @pytest.mark.asyncio
    async def test_resume_skips_history_load(self, service, storage, mock_pipeline):
        """resume_decision 恢复时跳过历史读取（history=[]），decision 透传为 resume"""
        # 预置一条历史：正常路径会读出，resume 路径应忽略
        await storage.append_record("s-resume", "q0", {"final_answer": "a0"})

        async for _ in process_chat(service, storage, "s-resume", QUESTION,
                                    resume_decision="accept"):
            pass

        _, kwargs = mock_pipeline.answer_single_question.call_args
        assert kwargs["history"] == []
        assert kwargs["resume"] == "accept"
        assert kwargs["session_id"] == "s-resume"


class TestChatRequestResumeDecision:
    """ChatRequest.resume_decision 入参校验"""

    BASE = {"session_id": "s-valid", "question": '"兴业银行" 2024 年不良贷款率是多少？'}

    def test_none_by_default(self):
        """默认 None：普通问答请求不受影响"""
        req = ChatRequest(**self.BASE)
        assert req.resume_decision is None

    @pytest.mark.parametrize("decision", ["accept", "retry"])
    def test_valid_decisions(self, decision):
        """合法裁决值 accept / retry 均可通过校验"""
        req = ChatRequest(**self.BASE, resume_decision=decision)
        assert req.resume_decision == decision

    def test_invalid_decision_rejected(self):
        """非法裁决值（如 continue）应抛 ValidationError"""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            ChatRequest(**self.BASE, resume_decision="continue")


# ---------- 辅助函数 ----------


def _parse_single_sse(raw: str) -> dict:
    """解析单条 SSE 消息，返回 {event, data}（与 test_chat_service.py 同款）"""
    event = None
    data_str = None
    for line in raw.strip().split("\n"):
        if line.startswith("event: "):
            event = line[len("event: "):]
        elif line.startswith("data: "):
            data_str = line[len("data: "):]
    return {"event": event, "data": json.loads(data_str) if data_str else {}}
