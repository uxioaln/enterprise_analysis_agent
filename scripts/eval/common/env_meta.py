# -*- coding: utf-8 -*-
"""环境元信息采集：每份评测 envelope 落盘时统一写 meta，保证跨版本可比性。

meta 字段（envelope schema v2.0 约定）：
    timestamp   生成时间
    git_rev     当前代码版本（git short rev，取不到记 unknown）
    python      Python 解释器版本
    models      本次评测涉及的模型（answering / eval / rewrite / routing 等）
    arms        参与的评测臂定义（如 chat / vector / hybrid）
    denominator 关键指标的分母口径说明（如幻觉率分母 = 判定题，needs_review 不计）
compare 时若 git_rev / models 任一不一致，会显式标注"环境已变，结论需谨慎"。
"""

import os
import platform
import subprocess
from datetime import datetime
from pathlib import Path

# 项目根目录（common -> eval -> scripts -> 项目根，共 4 级 parent）
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]


def _git_rev() -> str:
    """取当前 git short rev（无 git 环境或失败时记 unknown）。"""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=5,
        )
        return result.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _models_hint() -> dict:
    """从在线配置读取本次评测涉及的关键模型名（配置不可用时返回空 dict）。"""
    try:
        from app.config import get_config, load_config  # 延迟导入，避免无 .env 场景失败
        import asyncio

        asyncio.run(load_config())
        cfg = get_config()
        return {
            "answering_model": getattr(cfg, "answering_model", None),
            "retry_eval_model": getattr(getattr(cfg, "retry_loop", None), "eval_model", None),
            "retry_rewrite_model": getattr(getattr(cfg, "retry_loop", None), "rewrite_model", None),
        }
    except Exception:
        return {}


def collect_meta(arms: dict | None = None, denominator: str = "",
                 models: dict | None = None, extra: dict | None = None) -> dict:
    """组装 envelope 的 meta 字段。models 传入时优先，缺省尝试读在线配置。"""
    meta = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "git_rev": _git_rev(),
        "python": platform.python_version(),
        "env": {
            # 记录影响评测口径的环境开关（KB_ 前缀覆盖项），无则空
            "kb_overrides": {k: v for k, v in os.environ.items()
                             if k.startswith("KB_")},
        },
        "arms": arms or {},
        "denominator": denominator,
    }
    meta["models"] = models if models is not None else _models_hint()
    if extra:
        meta.update(extra)
    return meta
