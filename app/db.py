# app/db.py
"""SQLite 持久化存储：对话历史与会话管理。

基于 aiosqlite 实现异步 IO，避免阻塞事件循环。
表设计：
- sessions: 会话元数据
- chat_history: 问答历史记录（按 session_id 分区，支持分页）
  含完整字段：question / answer / step_by_step_analysis / reasoning_summary /
  relevant_pages(JSON) / references(JSON) / elapsed_seconds / created_at
"""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncGenerator, List, Optional

import aiosqlite

# 数据库文件路径：优先读环境变量 KB_DB_PATH，默认放在项目根 data/chat_history.db
_DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "chat_history.db"
DB_PATH = Path(os.getenv("KB_DB_PATH", str(_DEFAULT_DB_PATH)))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

# SQLite 并发写优化：WAL 模式提升读写并发，synchronous=NORMAL 平衡安全与性能
# foreign_keys=ON 启用外键约束，使 ON DELETE CASCADE 生效，保证数据完整性
PRAGMAS = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA temp_store=MEMORY;
PRAGMA mmap_size=30000000000;
PRAGMA foreign_keys=ON;
"""


async def init_db(db_path: Path = DB_PATH) -> None:
    """初始化数据库表结构（幂等，可安全重复调用）。"""
    async with aiosqlite.connect(db_path) as db:
        await db.executescript(PRAGMAS)
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata TEXT DEFAULT '{}'
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                step_by_step_analysis TEXT DEFAULT '',
                reasoning_summary TEXT DEFAULT '',
                relevant_pages TEXT DEFAULT '[]',
                references_json TEXT DEFAULT '[]',
                elapsed_seconds REAL DEFAULT 0.0,
                created_at TEXT NOT NULL,
                retry_metadata_json TEXT DEFAULT '{}',
                confidence_json TEXT DEFAULT '{}',
                forced_exit INTEGER DEFAULT 0,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            )
            """
        )
        await db.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_history_session
            ON chat_history(session_id, created_at DESC)
            """
        )
        # 会话关键事实表：从每轮问答中抽取的原子事实（公司名/文档名/年份/关键数字/结论），
        # 检索时随 L2 摘要一起注入 prompt。
        # status 取值：active（生效中）/ superseded（已被更新取代）/ deleted（已被否定删除）；
        # UPDATE 操作原地更新并保留 prev_text（旧文本），保持 fact_id 稳定可追溯。
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS session_facts (
                fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                fact_text TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                prev_text TEXT DEFAULT '',
                version INTEGER DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            )
            """
        )
        await db.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_facts_session
            ON session_facts(session_id, status)
            """
        )

        # 旧库迁移：CREATE TABLE IF NOT EXISTS 不会为已存在的旧表补列，
        # 这里按现有列名动态补加缺失列（幂等，列已存在时跳过），避免历史库
        # 因缺少 retry_metadata_json / confidence_json / forced_exit 列而写入失败。
        cursor = await db.execute("PRAGMA table_info(chat_history)")
        existing_cols = {row[1] for row in await cursor.fetchall()}
        required_cols = {
            "retry_metadata_json": "TEXT DEFAULT '{}'",
            "confidence_json": "TEXT DEFAULT '{}'",
            "forced_exit": "INTEGER DEFAULT 0",
        }
        for col_name, col_def in required_cols.items():
            if col_name not in existing_cols:
                await db.execute(
                    f"ALTER TABLE chat_history ADD COLUMN {col_name} {col_def}"
                )

        await db.commit()


@asynccontextmanager
async def get_db(db_path: Path = DB_PATH) -> AsyncGenerator[aiosqlite.Connection, None]:
    """异步数据库连接上下文管理器：每次操作打开连接、设置行工厂、执行 PRAGMA。"""
    async with aiosqlite.connect(db_path) as db:
        # 使用 Row 工厂，支持按列名访问
        db.row_factory = aiosqlite.Row
        await db.executescript(PRAGMAS)
        yield db


class SQLiteSessionStorage:
    """基于 SQLite 的持久化会话存储，协程安全。

    实现 app.storage.SessionStorage 协议，可与 InMemorySessionStorage 无缝替换。
    每个方法独立获取连接（连接即用即释），无长期占用连接，天然支持并发。
    """

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path

    async def get_or_create_session(self, session_id: str) -> dict:
        """获取或创建会话：不存在则插入，存在则更新 updated_at。"""
        now = datetime.now(timezone.utc).isoformat()
        async with get_db(self.db_path) as db:
            cursor = await db.execute(
                "SELECT session_id FROM sessions WHERE session_id = ?", (session_id,)
            )
            row = await cursor.fetchone()
            if row is None:
                await db.execute(
                    "INSERT INTO sessions (session_id, created_at, updated_at) VALUES (?, ?, ?)",
                    (session_id, now, now),
                )
                await db.commit()
                return {"session_id": session_id, "history": []}
            await db.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            await db.commit()
            return {"session_id": session_id, "history": []}

    async def get_history(self, session_id: str, limit: int = 100) -> List[dict]:
        """获取指定会话的历史问答记录，按时间正序返回（最新 limit 条）。"""
        async with get_db(self.db_path) as db:
            cursor = await db.execute(
                """
                SELECT question, answer, step_by_step_analysis, reasoning_summary,
                       relevant_pages, references_json, elapsed_seconds, created_at,
                       retry_metadata_json, confidence_json, forced_exit
                FROM chat_history
                WHERE session_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (session_id, limit),
            )
            rows = await cursor.fetchall()
            # 倒序查询后反转为正序，便于前端按时间线展示
            return [
                {
                    "question": r["question"],
                    "answer": r["answer"],
                    "step_by_step_analysis": r["step_by_step_analysis"],
                    "reasoning_summary": r["reasoning_summary"],
                    "relevant_pages": json.loads(r["relevant_pages"]),
                    "references": json.loads(r["references_json"]),
                    "elapsed_seconds": r["elapsed_seconds"],
                    "created_at": r["created_at"],
                    "retry_metadata": json.loads(r["retry_metadata_json"]) if r["retry_metadata_json"] else None,
                    "confidence": json.loads(r["confidence_json"]) if r["confidence_json"] else None,
                    "forced_exit": bool(r["forced_exit"]),
                }
                for r in reversed(rows)
            ]

    async def append_record(
        self,
        session_id: str,
        question: str,
        answer: str,
        step_by_step_analysis: str = "",
        reasoning_summary: str = "",
        relevant_pages: Optional[List[dict]] = None,
        references: Optional[List[dict]] = None,
        elapsed_seconds: float = 0.0,
        confidence: Optional[dict] = None,
        retry_metadata: Optional[dict] = None,
        forced_exit: bool = False,
    ) -> None:
        """追加一条问答记录，并更新对应会话的 updated_at（若会话不存在则创建）。"""
        now = datetime.now(timezone.utc).isoformat()
        async with get_db(self.db_path) as db:
            # 幂等保证会话存在
            cursor = await db.execute(
                "SELECT session_id FROM sessions WHERE session_id = ?", (session_id,)
            )
            if await cursor.fetchone() is None:
                await db.execute(
                    "INSERT INTO sessions (session_id, created_at, updated_at) VALUES (?, ?, ?)",
                    (session_id, now, now),
                )
            await db.execute(
                """
                INSERT INTO chat_history
                (session_id, question, answer, step_by_step_analysis, reasoning_summary,
                 relevant_pages, references_json, elapsed_seconds, created_at,
                 retry_metadata_json, confidence_json, forced_exit)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    question,
                    answer,
                    step_by_step_analysis,
                    reasoning_summary,
                    json.dumps(relevant_pages or [], ensure_ascii=False),
                    json.dumps(references or [], ensure_ascii=False),
                    elapsed_seconds,
                    now,
                    json.dumps(retry_metadata or {}, ensure_ascii=False),
                    json.dumps(confidence or {}, ensure_ascii=False),
                    1 if forced_exit else 0,
                ),
            )
            await db.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            await db.commit()

    async def delete_session(self, session_id: str) -> bool:
        """删除会话及其全部历史记录。

        先显式清理 chat_history，再删除 sessions 行；同时依赖外键
        ON DELETE CASCADE 兜底，双重保证不留孤儿历史记录。
        """
        async with get_db(self.db_path) as db:
            # 显式删除该会话的全部历史记录
            await db.execute(
                "DELETE FROM chat_history WHERE session_id = ?", (session_id,)
            )
            # 显式删除该会话的全部关键事实（外键 CASCADE 兜底，双重保证）
            await db.execute(
                "DELETE FROM session_facts WHERE session_id = ?", (session_id,)
            )
            cursor = await db.execute(
                "DELETE FROM sessions WHERE session_id = ?", (session_id,)
            )
            await db.commit()
            return cursor.rowcount > 0

    async def get_l2_summary(self, session_id: str) -> tuple:
        """读取 L2 LLM 滚动摘要状态：(摘要文本, 已覆盖历史轮数)。

        状态存放在 sessions.metadata JSON 的 l2_summary / l2_summary_covered 键，
        与其他 metadata 键共存互不影响；会话不存在或 JSON 损坏时返回 ("", 0)。
        """
        async with get_db(self.db_path) as db:
            cursor = await db.execute(
                "SELECT metadata FROM sessions WHERE session_id = ?", (session_id,)
            )
            row = await cursor.fetchone()
            if row is None:
                return ("", 0)
            try:
                meta = json.loads(row["metadata"] or "{}")
            except (json.JSONDecodeError, TypeError):
                return ("", 0)
            return (
                str(meta.get("l2_summary", "") or ""),
                int(meta.get("l2_summary_covered", 0) or 0),
            )

    async def set_l2_summary(self, session_id: str, summary: str, covered_rounds: int) -> None:
        """写入 L2 LLM 滚动摘要状态：合并进 sessions.metadata，不覆盖其他键。

        会话不存在时自动创建（与 append_record 的幂等建会话行为一致）。
        """
        now = datetime.now(timezone.utc).isoformat()
        async with get_db(self.db_path) as db:
            cursor = await db.execute(
                "SELECT metadata FROM sessions WHERE session_id = ?", (session_id,)
            )
            row = await cursor.fetchone()
            if row is None:
                # 会话不存在：插入新行，metadata 直接初始化为摘要状态
                await db.execute(
                    "INSERT INTO sessions (session_id, created_at, updated_at, metadata) VALUES (?, ?, ?, ?)",
                    (
                        session_id, now, now,
                        json.dumps(
                            {"l2_summary": summary, "l2_summary_covered": covered_rounds},
                            ensure_ascii=False,
                        ),
                    ),
                )
            else:
                # 合并写：先读出现有 metadata，仅更新 L2 摘要两个键
                try:
                    meta = json.loads(row["metadata"] or "{}")
                except (json.JSONDecodeError, TypeError):
                    meta = {}
                meta["l2_summary"] = summary
                meta["l2_summary_covered"] = covered_rounds
                await db.execute(
                    "UPDATE sessions SET metadata = ?, updated_at = ? WHERE session_id = ?",
                    (json.dumps(meta, ensure_ascii=False), now, session_id),
                )
            await db.commit()

    # ------------------------------------------------------------------ #
    # 会话关键事实（session_facts）CRUD：供 src/session_facts.py 裁决器调用
    # ------------------------------------------------------------------ #

    async def get_active_facts(self, session_id: str) -> List[dict]:
        """读取指定会话的全部生效中（active）关键事实，按 fact_id 升序返回。

        返回字段：fact_id / fact_text / version / created_at / updated_at。
        会话级数据量小（上限几十条），一次性全量读出，候选匹配在内存中完成。
        """
        async with get_db(self.db_path) as db:
            cursor = await db.execute(
                """
                SELECT fact_id, fact_text, version, created_at, updated_at
                FROM session_facts
                WHERE session_id = ? AND status = 'active'
                ORDER BY fact_id ASC
                """,
                (session_id,),
            )
            rows = await cursor.fetchall()
            return [dict(r) for r in rows]

    async def insert_fact(self, session_id: str, fact_text: str) -> int:
        """插入一条新的关键事实（ADD 操作），返回自增 fact_id。

        会话不存在时自动创建（与 append_record 的幂等建会话行为一致）。
        """
        now = datetime.now(timezone.utc).isoformat()
        async with get_db(self.db_path) as db:
            # 幂等保证会话存在，避免外键约束插入失败
            cursor = await db.execute(
                "SELECT session_id FROM sessions WHERE session_id = ?", (session_id,)
            )
            if await cursor.fetchone() is None:
                await db.execute(
                    "INSERT INTO sessions (session_id, created_at, updated_at) VALUES (?, ?, ?)",
                    (session_id, now, now),
                )
            cursor = await db.execute(
                """
                INSERT INTO session_facts (session_id, fact_text, status, created_at, updated_at)
                VALUES (?, ?, 'active', ?, ?)
                """,
                (session_id, fact_text, now, now),
            )
            await db.commit()
            return int(cursor.lastrowid)

    async def update_fact(self, fact_id: int, new_text: str) -> None:
        """原地更新一条事实（UPDATE 操作）：旧文本存入 prev_text，version 自增。

        保持 fact_id 稳定（优于 DELETE+ADD），便于追溯变更历史。
        """
        now = datetime.now(timezone.utc).isoformat()
        async with get_db(self.db_path) as db:
            await db.execute(
                """
                UPDATE session_facts
                SET prev_text = fact_text, fact_text = ?, version = version + 1, updated_at = ?
                WHERE fact_id = ?
                """,
                (new_text, now, fact_id),
            )
            await db.commit()

    async def mark_fact_status(self, fact_id: int, status: str) -> None:
        """标记事实状态（DELETE 操作置 'deleted'），仅更新状态与时间戳。"""
        now = datetime.now(timezone.utc).isoformat()
        async with get_db(self.db_path) as db:
            await db.execute(
                "UPDATE session_facts SET status = ?, updated_at = ? WHERE fact_id = ?",
                (status, now, fact_id),
            )
            await db.commit()

    async def list_sessions(self, limit: int = 100, offset: int = 0) -> List[dict]:
        """列出会话元数据，按最近活跃倒序，支持分页。"""
        async with get_db(self.db_path) as db:
            cursor = await db.execute(
                """
                SELECT s.session_id, s.created_at, s.updated_at, s.metadata,
                       (SELECT COUNT(*) FROM chat_history h WHERE h.session_id = s.session_id) AS message_count
                FROM sessions s
                ORDER BY s.updated_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            )
            rows = await cursor.fetchall()
            return [dict(r) for r in rows]
