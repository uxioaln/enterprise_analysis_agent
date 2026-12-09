# API 路由定义：upload / upload/confirm / tasks / chat / history / health
import asyncio
import logging
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Optional

from celery.result import AsyncResult
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from app.celery_app import celery_app
from app.agent import InterruptStateError, ResumeTokenError
from app.schemas import (
    ChatRequest,
    ChatResponse,
    CompanyCandidate,
    ConfirmUploadRequest,
    ConfirmUploadResponse,
    HealthResponse,
    HistoryResponse,
    TaskStatusResponse,
    TaskSubmitResponse,
    UploadPendingResponse,
)
from app.services import PipelineService, process_chat
from app.storage import SessionStorage
from app.tasks import parse_and_index_pdf
from app.upload_confirmation import (
    cleanup_expired,
    delete_pending_upload,
    load_pending_meta,
    move_pdf_to_reports,
    new_upload_id,
    pending_root,
    save_pending_upload,
)

router = APIRouter()

logger = logging.getLogger(__name__)

# 单次读取上传文件的块大小（1MB）
_UPLOAD_CHUNK_SIZE = 1024 * 1024
# 上传文件大小上限（50MB）
MAX_UPLOAD_SIZE = 50 * 1024 * 1024


# ---------- 依赖注入 ----------

def get_pipeline_service(request: Request) -> PipelineService:
    """从 app.state 获取 PipelineService 实例"""
    return request.app.state.pipeline_service


def get_storage(request: Request) -> SessionStorage:
    """从 app.state 获取会话存储实例（SQLite 或内存，统一异步接口）"""
    return request.app.state.storage


async def _persist_upload_file(file: UploadFile, dest_path: Path) -> int:
    """把上传文件分块写入目标路径（.uploading 临时文件 + 原子改名），返回字节数。

    确认流与 skip 流共用（T4）；size 上限、流式分块行为与原实现一致。
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_buffer = dest_path.with_suffix(dest_path.suffix + ".uploading")
    total_written = 0
    try:
        with open(tmp_buffer, "wb") as out:
            while True:
                chunk = await file.read(_UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=400,
                        detail=f"文件过大，上限 {MAX_UPLOAD_SIZE // (1024 * 1024)}MB",
                    )
                out.write(chunk)
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, lambda: tmp_buffer.replace(dest_path))
    except HTTPException:
        tmp_buffer.unlink(missing_ok=True)
        raise
    except Exception as e:
        tmp_buffer.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"文件保存失败: {e}")
    finally:
        await file.close()
    return total_written


# ---------- 接口 ----------
@router.get("/", include_in_schema=False)
async def root():
    """根路径直接返回前端聊天页面（static/index.html）。

    Swagger 已在 app.main.create_app 中通过 docs_url=None 关闭，
    故不再重定向到 /docs，而是直接给使用者展示 agent 问答前端。
    """
    index_path = Path(__file__).resolve().parent.parent / "static" / "index.html"
    return FileResponse(index_path)

@router.post("/upload", response_model=None, status_code=202,
             responses={202: {"model": TaskSubmitResponse}})
async def upload_pdf(
    file: UploadFile = File(..., description="待上传的 PDF 研报文件"),
    company_name: Optional[str] = Form(default=None, max_length=50,
                                      description="文件所属公司名。skip_confirm=true 时必填；确认流可留空由系统自动识别"),
    skip_confirm: bool = Form(default=True,
                              description="true=跳过反显确认，保持旧行为（评测脚本兼容，NFR-5）；"
                                          "false=进入确认流：抽取候选返回 pending_confirmation，确认后才入库（R2）"),
    service: PipelineService = Depends(get_pipeline_service),
):
    """上传 PDF：默认保持旧行为（受理即登记 subset 并提交 Celery 任务，返回 202 与 task_id）。

    skip_confirm=false 时走反显确认流（spec docs/upload_confirmation_spec.md R2）：
    保存到 pending 目录 -> 同步抽取公司名候选（只读前 3 页，R2-1）->
    返回 pending_confirmation；确认前不写 subset、不启动解析、不可被检索（R2-2）。
    客户端收集用户选择后调 POST /upload/confirm 完成入库。
    """
    # 校验文件名与扩展名
    if not file.filename:
        raise HTTPException(status_code=400, detail="缺少文件名")
    file_name = Path(file.filename).name
    if not file_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="仅支持 PDF 文件")

    if skip_confirm:
        # 旧路径（评测脚本兼容通道，R6-1）：行为与改造前完全一致
        if not company_name or len(company_name.strip()) < 2:
            raise HTTPException(status_code=400, detail="skip_confirm=true 时公司名必填（2-50 字）")
        company_name = company_name.strip()
        dest_path = service.pdf_reports_dir / file_name
        await _persist_upload_file(file, dest_path)

        # 受理前置步骤：登记 subset.csv（取得 sha1）（阻塞操作放线程池）
        try:
            loop = asyncio.get_running_loop()
            info = await loop.run_in_executor(
                None, lambda: service.register_pdf(file_name, company_name)
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"文件登记失败: {e}")

        # 提交 Celery 异步任务：MinerU 解析（签名 URL 直传本地文件）-> 分块 -> 向量化入库
        try:
            task = parse_and_index_pdf.delay(
                company_name, file_name, info["sha1"]
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"异步任务提交失败: {e}")

        return TaskSubmitResponse(task_id=task.id, status="pending")

    # ---------- 反显确认流（R2-1）：先存临时目录，抽取候选，再登记 pending ----------
    upload_id = new_upload_id()
    tmp_dir = Path(tempfile.mkdtemp(prefix="kb_upload_"))
    tmp_path = tmp_dir / file_name
    try:
        await _persist_upload_file(file, tmp_path)

        # 同步抽取公司名候选与扉页详情（只读前 3 页，秒级；阻塞操作放线程池，C-2/NFR-1）
        # extract_company_info 一次解析 PDF 前几页同时给出候选与详情，避免重复 IO
        loop = asyncio.get_running_loop()
        from src.company_extractor import extract_company_info
        candidates, details = await loop.run_in_executor(
            None, lambda: extract_company_info(tmp_path, file_name)
        )

        # 惰性清理超期未确认上传（R8-1，无 beat 依赖的兜底路径）
        root = pending_root(service.pipeline.paths.root_path)
        await loop.run_in_executor(None, lambda: cleanup_expired(root))

        # 移入 pending 目录并登记 meta（确认前不写 subset、不启动解析，R2-2）
        await loop.run_in_executor(
            None,
            lambda: save_pending_upload(
                root, upload_id, tmp_path, file_name,
                candidates, company_name_hint=(company_name or "").strip(),
                details=details,
            ),
        )
    except HTTPException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    except Exception as e:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"上传受理失败: {e}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return UploadPendingResponse(
        upload_id=upload_id,
        file_name=file_name,
        candidates=[CompanyCandidate(**c) for c in candidates],
        full_name=details.get("full_name"),
        short_name=details.get("short_name"),
        stock_code=details.get("stock_code"),
    )


@router.post("/upload/confirm", response_model=ConfirmUploadResponse, status_code=202,
             responses={409: {"description": "手输名与已有公司相似（detail.conflict_with 携带已有名）或并发重复确认"}})
async def confirm_upload(
    body: ConfirmUploadRequest,
    service: PipelineService = Depends(get_pipeline_service),
):
    """确认上传的公司名并完成入库（spec R3）。

    动作：移动 PDF 到 pdf_reports -> 写 subset.csv（含 full_name，R4-1）->
    提交既有 Celery 任务 -> 删除 pending 目录（一次性确认，R3-4）。

    歧义校验（R3-3）：手输/选定公司名经查询侧 company_matcher 规范化匹配，
    若命中已有公司且名字不同，返回 409 并携带 conflict_with（已有规范名），
    前端反问用户；用户确认关联已有条目后携带 force=true 重发，此时以已有
    规范名登记（防止同一公司分裂为两个 key，RK-4 缓解）。
    与已有公司名精确相等（L0）不视为冲突：同公司多文档是正常场景。
    """
    root = pending_root(service.pipeline.paths.root_path)
    meta = load_pending_meta(root, body.upload_id)
    if meta is None:
        raise HTTPException(status_code=404, detail="上传不存在或已确认（upload_id 无效或已处理）")
    file_name = str(meta.get("file_name", ""))

    company_name = body.company_name.strip()
    # 歧义校验：与知识库已有公司规范化匹配（documents_dir 与检索层同源）
    from src.company_matcher import match_company
    matched = match_company(service.pipeline.paths.documents_dir, company_name)
    if matched is not None and matched.name != company_name:
        if not body.force:
            # 反问：前端展示"是否就是已有公司 X"，用户确认则 force 重发
            raise HTTPException(
                status_code=409,
                detail={
                    "message": f"公司名与已有条目相似，是否关联已有公司：{matched.name}？",
                    "conflict_with": matched.name,
                },
            )
        # force：关联已有条目，以库中规范名登记（防重复 key）
        company_name = matched.name

    # full_name 以服务端从文档抽取的扉页全称为准（R4-1）；客户端传值仅在服务端抽取
    # 为空时才采信，且必须是规范公司全称（标准后缀结尾），防止任意字符串污染
    # subset.csv 的 full_name 列（该列会被检索侧当作公司别名使用）
    from src.company_extractor import is_company_full_name
    server_full_name = str(meta.get("details", {}).get("full_name") or "").strip()
    client_full_name = (body.full_name or "").strip()
    if server_full_name:
        full_name = server_full_name
    elif client_full_name:
        if not is_company_full_name(client_full_name):
            raise HTTPException(
                status_code=400,
                detail="full_name 需为规范公司全称（以股份有限公司/有限责任公司/集团有限公司/有限公司结尾）",
            )
        full_name = client_full_name
    else:
        full_name = None

    # 移动 PDF 到正式目录（原子移动；并发双确认时第二请求在此抛 FileNotFoundError）
    loop = asyncio.get_running_loop()
    try:
        await loop.run_in_executor(
            None, lambda: move_pdf_to_reports(root, body.upload_id, service.pdf_reports_dir)
        )
    except FileExistsError as e:
        raise HTTPException(status_code=409, detail=f"pdf_reports 已存在同名文件: {e}")
    except FileNotFoundError as e:
        raise HTTPException(status_code=409, detail=f"并发确认或上传已被清理: {e}")

    # 记录登记前该文件是否已在 subset.csv 中：回滚时只允许删除本次新增的行，
    # 复用既有行（同名文件重复上传）时删除会误伤存量条目
    subset_existed = await loop.run_in_executor(
        None, lambda: service.has_subset_entry(file_name)
    )

    # 登记 subset（含 full_name）并提交既有 Celery 任务
    try:
        info = await loop.run_in_executor(
            None, lambda: service.register_pdf(file_name, company_name, full_name=full_name)
        )
        task = parse_and_index_pdf.delay(company_name, file_name, info["sha1"])
    except Exception as e:
        # 登记或提交失败：回滚（删除本次新增的 subset 条目 + 移回 PDF），保证不出现
        # "文件在正式目录但无任务"或"确认失败却留下孤儿 subset 条目"的中间态（R2-2）。
        # 顺序：先删 subset 行（纯 CSV 操作），再把 PDF 移回 pending；回滚用
        # save_pending_upload 重建目录并回写 meta.json——该目录可能已被 TTL 清理，
        # 直接 shutil.move 会因目标目录不存在抛错并逃逸出 except，导致 PDF 留在
        # 正式目录且 subset 行未清理
        if not subset_existed:
            await loop.run_in_executor(None, lambda: service.remove_subset_entry(file_name))
        try:
            await loop.run_in_executor(
                None,
                lambda: save_pending_upload(
                    root, body.upload_id, service.pdf_reports_dir / file_name, file_name,
                    meta.get("candidates") or [],
                    company_name_hint=str(meta.get("company_name_hint") or ""),
                    details=meta.get("details") or {},
                ),
            )
        except OSError as rollback_err:
            logger.warning(
                "确认失败回滚移动 PDF 失败(%s)，文件留在 %s 待人工处理",
                rollback_err, service.pdf_reports_dir / file_name,
            )
        raise HTTPException(status_code=500, detail=f"确认入库失败（已回滚）: {e}")

    # 收尾：删除 pending 目录（一次性确认语义，R3-4）+ 惰性清理
    await loop.run_in_executor(None, lambda: delete_pending_upload(root, body.upload_id))
    await loop.run_in_executor(None, lambda: cleanup_expired(root))

    return ConfirmUploadResponse(
        task_id=task.id,
        status="pending",
        company_name=company_name,
        file_name=file_name,
        sha1=info["sha1"],
    )


@router.get("/tasks/{task_id}", response_model=TaskStatusResponse)
async def get_task_status(task_id: str):
    """查询 PDF 入库异步任务状态：pending（排队/执行中）/ success / failure"""
    result = AsyncResult(task_id, app=celery_app)
    state = result.state
    if state == "SUCCESS":
        status = "success"
        detail = result.result if isinstance(result.result, dict) else str(result.result)
    elif state == "FAILURE":
        status = "failure"
        detail = str(result.result)
    else:
        # PENDING / STARTED / RETRY 等统一视为处理中
        status = "pending"
        detail = None
    return TaskStatusResponse(task_id=task_id, status=status, detail=detail)


@router.post("/chat")
async def chat(
    body: ChatRequest,
    request: Request,
    stream: bool = Query(default=True, description="是否流式响应（SSE），false 时返回标准 JSON"),
    service: PipelineService = Depends(get_pipeline_service),
    storage: SessionStorage = Depends(get_storage),
):
    """问答接口：默认 SSE 流式逐句返回，stream=false 时返回标准 JSON（ChatResponse 模型）"""
    if not stream:
        # 非流式：同步获取完整答案后一次性返回标准 JSON（ChatResponse 模型）
        t0 = time.time()
        try:
            answer_dict = await service.answer_question(
                body.question,
                session_id=body.session_id,
                resume_decision=body.resume_decision,
                resume_token=body.resume_token,
            )
        except InterruptStateError as e:
            # 人机中断状态防护（挂起/裁决状态不匹配）：以 409 返回可读错误；
            # 业务参数校验的 ValueError 不在捕获范围，保持原有 500 语义不混入 409
            raise HTTPException(status_code=409, detail=str(e))
        except ResumeTokenError as e:
            # 裁决 token 归属校验失败（缺失/不匹配/已消费）：403 拒绝越权裁决
            raise HTTPException(status_code=403, detail=str(e))
        elapsed = time.time() - t0
        # 人机 interrupt 挂起：图已落断点，直接返回 interrupt 负载，不写会话历史；
        # 客户端携带 resume_decision 重新请求即可从断点恢复
        if answer_dict.get("interrupted"):
            return ChatResponse(
                session_id=body.session_id,
                question=body.question,
                elapsed_seconds=round(elapsed, 2),
                interrupted=True,
                interrupt_payload=answer_dict.get("interrupt"),
            )
        # 异步写入会话历史（完整保留推理与引用字段 + 重试元数据）
        retry_meta = answer_dict.get("retry_metadata")
        forced_exit = bool(retry_meta.get("forced_exit", False)) if isinstance(retry_meta, dict) else False
        await storage.append_record(
            body.session_id,
            body.question,
            answer_dict.get("final_answer", ""),
            step_by_step_analysis=answer_dict.get("step_by_step_analysis", ""),
            reasoning_summary=answer_dict.get("reasoning_summary", ""),
            relevant_pages=answer_dict.get("relevant_pages", []),
            references=answer_dict.get("references", []),
            elapsed_seconds=elapsed,
            confidence=answer_dict.get("confidence"),
            retry_metadata=answer_dict.get("retry_metadata"),
            forced_exit=forced_exit,
        )
        return ChatResponse(
            session_id=body.session_id,
            question=body.question,
            answer=answer_dict.get("final_answer", ""),
            # 完整陈述句版答案：供评测（RAGAS faithfulness 拆句）与展示使用
            answer_statement=answer_dict.get("answer_statement", ""),
            step_by_step_analysis=answer_dict.get("step_by_step_analysis", ""),
            reasoning_summary=answer_dict.get("reasoning_summary", ""),
            relevant_pages=answer_dict.get("relevant_pages", []),
            references=answer_dict.get("references", []),
            elapsed_seconds=round(elapsed, 2),
            confidence=answer_dict.get("confidence"),
            retry_metadata=answer_dict.get("retry_metadata"),
            forced_exit=forced_exit,
        )

    # 注入 Request 对象供 process_chat 检测客户端断开，断开后立即取消模型流；
    # resume_decision / resume_token 透传用于人机 interrupt 后的断点恢复与裁决归属校验
    generator = process_chat(
        service, storage, body.session_id, body.question,
        request=request, resume_decision=body.resume_decision,
        resume_token=body.resume_token,
    )
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # 关闭 Nginx 等反向代理的缓冲，保证 SSE 及时下发
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/history/{session_id}", response_model=HistoryResponse)
async def get_history(
    session_id: str,
    storage: SessionStorage = Depends(get_storage),
):
    """获取指定会话的全部历史问答记录，不存在时返回 404"""
    records = await storage.get_history(session_id)
    if not records:
        raise HTTPException(status_code=404, detail=f"未找到会话: {session_id}")
    return HistoryResponse(session_id=session_id, total=len(records), records=records)


@router.get("/health", response_model=HealthResponse)
async def health():
    """健康检查"""
    return HealthResponse(status="ok")
