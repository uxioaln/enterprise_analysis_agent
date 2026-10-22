# -*- coding: utf-8 -*-
"""
一次性索引重建脚本：从 chunked_reports_v2/ 重建 faiss 向量索引到 vector_dbs_v2/。

背景：阶段 2 已用新版 _table_to_text 重新生成所有表格 chunk 的 text 字段到
chunked_reports_v2/，但向量索引仍是旧 text 的 embedding，必须重建才能让新
行列对齐文本参与检索。

使用：
    /Users/xiaolin/miniforge3/envs/no1/bin/python3 scripts/rebuild_vector_dbs.py

输入：
    data/stock_data/databases/chunked_reports_v2/*.json

输出：
    data/stock_data/databases/vector_dbs_v2/*.faiss

注意：
    - AGICTO text-embedding-v4 单批 ≤10 条、timeout=60s（已在 VectorDBIngestor 内配置）
    - 全程约 30-60 分钟，建议后台运行
    - 不改动原 vector_dbs/ 目录，保留基线
"""
import sys
from pathlib import Path

# 项目根目录加入 path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion import VectorDBIngestor


CHUNKED_V2_DIR = PROJECT_ROOT / "data/stock_data/databases/chunked_reports_v2"
VECTOR_DBS_V2_DIR = PROJECT_ROOT / "data/stock_data/databases/vector_dbs_v2"


def main():
    if not CHUNKED_V2_DIR.exists():
        print(f"[错误] chunked_reports_v2 目录不存在: {CHUNKED_V2_DIR}")
        print("请先运行 scripts/rebuild_chunk_text.py")
        sys.exit(1)

    json_files = list(CHUNKED_V2_DIR.glob("*.json"))
    if not json_files:
        print(f"[错误] chunked_reports_v2 目录为空: {CHUNKED_V2_DIR}")
        sys.exit(1)

    print(f"共发现 {len(json_files)} 份 chunked_report:")
    for p in json_files:
        print(f"  - {p.name}")
    print(f"输出目录: {VECTOR_DBS_V2_DIR}")
    print()

    # 调用现有 VectorDBIngestor 重建索引（embedding 逻辑、批大小、超时均复用）
    ingestor = VectorDBIngestor()
    ingestor.process_reports(CHUNKED_V2_DIR, VECTOR_DBS_V2_DIR)

    print()
    print("=== 索引重建完成 ===")
    faiss_files = list(VECTOR_DBS_V2_DIR.glob("*.faiss"))
    print(f"共生成 {len(faiss_files)} 个 faiss 文件:")
    for p in faiss_files:
        size_mb = p.stat().st_size / 1024 / 1024
        print(f"  - {p.name} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
