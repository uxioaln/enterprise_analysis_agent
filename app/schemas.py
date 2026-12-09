# Pydantic 数据模型定义
import re
from typing import Any, List, Optional

from pydantic import BaseModel, Field, field_validator

# 会话 ID 仅允许字母、数字、下划线、连字符
_SESSION_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")
# 问题中必须出现被英文双引号包裹的公司名（公司名长度 2-50）
_QUOTED_COMPANY_PATTERN = re.compile(r'"[^"]{2,50}"')


class ChatRequest(BaseModel):
    """POST /chat 请求体"""
    session_id: str = Field(..., description="会话 ID，用于关联同一会话的多轮问答，长度 3-64，仅允许字母、数字、下划线与连字符")
    question: str = Field(..., description="用户问题，需用英文双引号包裹公司名，长度 10-500")
    resume_decision: Optional[str] = Field(
        default=None,
        description="人机中断裁决（仅上一轮返回 interrupt 后携带）：accept=采纳当前最佳答案结束，retry=继续改写重试；"
                    "携带时 question 仍需传原问题但不参与重跑，图从 checkpointer 断点恢复",
    )
    resume_token: Optional[str] = Field(
        default=None,
        description="挂起时 interrupt 事件 payload 下发的一次性裁决 token；"
                    "携带 resume_decision 时必填，用于裁决归属校验（防越权裁决他人会话挂起），"
                    "校验通过即消费失效",
    )

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, v: str) -> str:
        """校验会话 ID：长度 3-64，仅允许 a-zA-Z0-9_-"""
        if len(v) < 3 or len(v) > 64:
            raise ValueError("会话 ID 长度需在 3-64 个字符之间")
        if not _SESSION_ID_PATTERN.fullmatch(v):
            raise ValueError("会话 ID 仅允许字母、数字、下划线与连字符")
        return v

    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        """校验问题：长度 10-500，且必须包含被英文双引号包裹的公司名"""
        if len(v) < 10 or len(v) > 500:
            raise ValueError("问题长度需在 10-500 个字符之间")
        if not _QUOTED_COMPANY_PATTERN.search(v):
            raise ValueError("问题中必须使用英文双引号包裹公司名")
        return v

    @field_validator("resume_decision")
    @classmethod
    def validate_resume_decision(cls, v: Optional[str]) -> Optional[str]:
        """校验人机中断裁决：仅允许 accept / retry"""
        if v is None:
            return v
        if v not in ("accept", "retry"):
            raise ValueError("resume_decision 仅允许 accept 或 retry")
        return v

    @field_validator("resume_token")
    @classmethod
    def validate_resume_token(cls, v: Optional[str]) -> Optional[str]:
        """校验裁决 token：非空长度上限 128，纯装饰性清洗（真校验在 services 层比对）"""
        if v is None:
            return v
        v = v.strip()
        if len(v) > 128:
            raise ValueError("resume_token 长度超限")
        return v or None


class ConfidenceScore(BaseModel):
    """置信度评估结果（低置信度自动查询改写重试）"""
    overall: float = 0.0
    retrieval_confidence: float = 0.0
    faithfulness: float = 0.0
    completeness: float = 0.0
    critique: str = ""
    should_retry: bool = False


class RetryMetadata(BaseModel):
    """重试循环元数据（每轮 query / confidence / critique / strategy）"""
    rounds: List[Any] = []
    forced_exit: bool = False
    total_attempts: int = 0
    final_confidence: Any = None


class ChatResponse(BaseModel):
    """POST /chat 非流式（stream=false）响应体：完整结构化答案"""
    session_id: str
    question: str
    answer: str = ""
    answer_statement: str = ""
    step_by_step_analysis: str = ""
    reasoning_summary: str = ""
    relevant_pages: List[Any] = []
    references: List[Any] = []
    elapsed_seconds: float = 0.0
    confidence: Optional[ConfidenceScore] = None
    retry_metadata: Optional[RetryMetadata] = None
    forced_exit: bool = False
    # 人机 interrupt：retry_loop.human_review 开启且低置信度时图挂起，
    # interrupted=True 且 interrupt_payload 携带裁决上下文（轮次/置信度/反思），
    # 客户端携带 resume_decision 重新请求即可从断点恢复
    interrupted: bool = False
    interrupt_payload: Optional[Any] = None


class QARecord(BaseModel):
    """单条问答历史记录"""
    question: str
    answer: str
    step_by_step_analysis: str = ""
    reasoning_summary: str = ""
    relevant_pages: List[Any] = []
    references: List[Any] = []
    elapsed_seconds: float = 0.0
    created_at: str = ""
    confidence: Optional[Any] = None
    retry_metadata: Optional[Any] = None
    forced_exit: bool = False


class HistoryResponse(BaseModel):
    """GET /history/{session_id} 响应体"""
    session_id: str
    total: int
    records: List[QARecord]


class UploadResponse(BaseModel):
    """POST /upload 响应体（同步入库旧契约，保留供 ingest_pdf 直连流程使用）"""
    status: str
    file_name: str
    company_name: str
    sha1: str = ""
    message: str = ""
    elapsed_seconds: float = 0.0


class TaskSubmitResponse(BaseModel):
    """POST /upload 异步化响应体：受理成功即返回 Celery 任务 ID"""
    task_id: str
    status: str = "pending"


class CompanyCandidate(BaseModel):
    """上传侧反显确认：抽取引擎产出的单个公司名候选（spec R1-1）"""
    company_name: str
    score: float = 0.0
    source: str = ""


class UploadPendingResponse(BaseModel):
    """POST /upload（skip_confirm=false 确认流）响应体：待用户确认公司名（spec R2-1）

    status 固定为 pending_confirmation；确认前不写 subset、不启动解析（R2-2），
    客户端收集用户选择后调 POST /upload/confirm。
    """
    upload_id: str
    file_name: str
    candidates: List[CompanyCandidate] = []
    status: str = "pending_confirmation"
    # 抽取详情：扉页自标注的公司简称/全称/证券代码（可能为 None，R4-1 沉淀用）
    full_name: Optional[str] = None
    short_name: Optional[str] = None
    stock_code: Optional[str] = None


class ConfirmUploadRequest(BaseModel):
    """POST /upload/confirm 请求体（spec R3-1）

    company_name：用户选定的候选或手输修正值（2-50 字）；
    full_name：可选的公司注册全称（手输或修正时携带，R4-1）；
    force：手输名与已有公司相似被反问（409）后，用户确认关联已有条目时置 true。
    """
    upload_id: str = Field(..., min_length=8, max_length=64, description="上传时返回的待确认上传 ID")
    company_name: str = Field(..., min_length=2, max_length=50, description="确认的公司名（候选之一或手输修正值）")
    full_name: Optional[str] = Field(default=None, max_length=50, description="公司注册全称（可选）")
    force: bool = Field(default=False, description="歧义反问后确认关联已有公司条目时置 true")

    @field_validator("upload_id")
    @classmethod
    def validate_upload_id(cls, v: str) -> str:
        """校验上传 ID：仅允许字母、数字、连字符（uuid 格式，防路径穿越）"""
        if not re.fullmatch(r"[0-9a-zA-Z-]+", v):
            raise ValueError("upload_id 仅允许字母、数字与连字符")
        return v


class ConfirmUploadResponse(BaseModel):
    """POST /upload/confirm 响应体：确认成功返回 Celery 任务 ID（spec R3-2）"""
    task_id: str
    status: str = "pending"
    company_name: str
    file_name: str
    sha1: str = ""


class TaskStatusResponse(BaseModel):
    """GET /tasks/{task_id} 响应体：Celery 任务状态查询"""
    task_id: str
    status: str = "pending"
    detail: Optional[Any] = None


class HealthResponse(BaseModel):
    """GET /health 响应体"""
    status: str


class ChatDoneEvent(BaseModel):
    """SSE done 事件携带的完整结果信息"""
    session_id: str
    question: str
    answer: str
    relevant_pages: List[Any] = []
    references: List[Any] = []
    elapsed_seconds: float = 0.0
