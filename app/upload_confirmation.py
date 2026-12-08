# -*- coding: utf-8 -*-
"""待确认上传的存储管理（上传侧反显确认方案 T4/T5/T8，spec 见 docs/upload_confirmation_spec.md）。

pending 目录布局（文件系统即状态机，避免引入新存储表）：
    data/stock_data/pending_uploads/{upload_id}/
        {原文件名}.pdf    # 待确认的 PDF（保留原名，文件名本身是抽取信号）
        meta.json         # 元数据：file_name / 候选列表 / 创建时间

状态语义：
    - 目录存在 = pending_confirmation（待确认，R2-3）
    - 目录不存在 = 从未上传 / 已确认（确认时移走 PDF 并删除整个目录，R3-4 一次性确认）
    - 目录存在但 PDF 缺失 = 确认进行中的竞态窗口（并发双确认，R3-4 防护）

TTL 清理（R8-1）：
    cleanup_expired 按目录 mtime 清理超期未确认的上传（默认 24 小时），
    由两处触发：POST /upload 与 POST /upload/confirm 的惰性清理（无 Redis/Celery beat
    依赖，保证单 worker 部署也满足 A-7），以及 Celery beat 周期任务
    （app.tasks.cleanup_pending_uploads，部署了 beat 时兜底）。
"""
from __future__ import annotations

import json
import logging
import shutil
import time
import uuid
from pathlib import Path
from typing import Optional

_log = logging.getLogger(__name__)

# pending 上传的根目录名（挂载在 data/stock_data/ 下）
PENDING_DIR_NAME = "pending_uploads"
# 未确认上传的存活时间（秒），默认 24 小时（spec R8-1）
PENDING_TTL_SECONDS = 24 * 3600


def new_upload_id() -> str:
    """生成新的上传 ID：uuid4 十六进制，满足 ConfirmUploadRequest 的字符校验。"""
    return uuid.uuid4().hex


def pending_root(data_root: Path) -> Path:
    """返回 pending 上传根目录（不主动创建，由写侧按需创建）。"""
    return Path(data_root) / PENDING_DIR_NAME


def _upload_dir(root: Path, upload_id: str) -> Path:
    """单个上传的目录路径。upload_id 已由 schema 层校验字符集，无路径穿越风险。"""
    return root / upload_id


def save_pending_upload(
    root: Path,
    upload_id: str,
    pdf_src: Path,
    file_name: str,
    candidates: list[dict],
    company_name_hint: str = "",
    details: Optional[dict] = None,
) -> Path:
    """登记一条 pending 上传：移动 PDF 到 pending 目录并写 meta.json。

    details：抽取引擎从扉页拿到的公司详情（full_name/short_name/stock_code，
    可能为 None），确认时若无手输 full_name 则以其回填 subset.csv（R4-1）。
    """
    upload_dir = _upload_dir(root, upload_id)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / file_name
    shutil.move(str(pdf_src), str(dest))
    meta = {
        "upload_id": upload_id,
        "file_name": file_name,
        "company_name_hint": company_name_hint,
        "candidates": candidates,
        "details": details or {},
        "created_at": time.time(),
    }
    (upload_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return dest


def load_pending_meta(root: Path, upload_id: str) -> Optional[dict]:
    """读取 pending 上传的元数据；不存在（从未上传或已确认）返回 None。"""
    meta_path = _upload_dir(root, upload_id) / "meta.json"
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        _log.warning("读取 pending 上传 meta 失败(upload_id=%s): %s", upload_id, exc)
        return None


def take_pending_pdf(root: Path, upload_id: str) -> Optional[Path]:
    """取走 pending PDF 的路径（校验存在性），供确认接口移动到正式目录。

    返回 None 表示目录在但 PDF 不在（并发双确认竞态，R3-4）或 meta 不存在。
    """
    meta = load_pending_meta(root, upload_id)
    if meta is None:
        return None
    pdf_path = _upload_dir(root, upload_id) / str(meta.get("file_name", ""))
    if not pdf_path.exists():
        return None
    return pdf_path


def move_pdf_to_reports(root: Path, upload_id: str, pdf_reports_dir: Path) -> Path:
    """把 pending PDF 移动到正式目录 pdf_reports，返回目标路径（原子移动）。

    调用方在 register_pdf 成功后调用 delete_pending_upload 收尾。
    目标已存在同名文件时抛 FileExistsError，由 API 层转 409。
    """
    meta = load_pending_meta(root, upload_id)
    if meta is None:
        raise FileNotFoundError(f"上传不存在或已确认: {upload_id}")
    pdf_path = _upload_dir(root, upload_id) / str(meta.get("file_name", ""))
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF 已被其他请求取走(并发确认): {upload_id}")
    pdf_reports_dir.mkdir(parents=True, exist_ok=True)
    dest = Path(pdf_reports_dir) / str(meta.get("file_name", ""))
    if dest.exists():
        raise FileExistsError(f"pdf_reports 已存在同名文件: {dest.name}")
    shutil.move(str(pdf_path), str(dest))
    return dest


def delete_pending_upload(root: Path, upload_id: str) -> None:
    """删除整个 pending 上传目录（确认成功后的收尾，R3-4 一次性确认语义）。"""
    upload_dir = _upload_dir(root, upload_id)
    if upload_dir.exists():
        shutil.rmtree(upload_dir, ignore_errors=True)


def cleanup_expired(root: Path, ttl_seconds: int = PENDING_TTL_SECONDS) -> int:
    """惰性清理超期未确认的上传（R8-1），返回清理条数。

    按目录 mtime 判断过期；目录缺失或部分损坏均安全跳过。
    任何单条清理失败只记日志不中断，保证不影响上传主流程。
    """
    root = Path(root)
    if not root.is_dir():
        return 0
    now = time.time()
    cleaned = 0
    for upload_dir in root.iterdir():
        if not upload_dir.is_dir():
            continue
        try:
            if now - upload_dir.stat().st_mtime > ttl_seconds:
                shutil.rmtree(upload_dir, ignore_errors=True)
                cleaned += 1
                _log.info("[pending清理] 已删除超期未确认上传: %s", upload_dir.name)
        except OSError as exc:
            _log.warning("[pending清理] 清理 %s 失败: %s", upload_dir.name, exc)
    return cleaned
