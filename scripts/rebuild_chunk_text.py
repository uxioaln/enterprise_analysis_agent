# -*- coding: utf-8 -*-
"""
一次性回填脚本：用新版 _table_to_text（pandas 行列对齐）重新生成所有表格 chunk
的 text 字段，输出到 chunked_reports_v2/，不改动原 chunked_reports/ 目录。

背景：原 _table_to_text 是"剥 HTML 标签后空格拼接"，行列对应关系全丢，导致
财务表格类问题（30 题评测漏答 9 题中 8 题）检索失败。新版改用 pandas.read_html
解析 HTML 表格为 DataFrame，逐行生成 "行名 | 列名: 值" 行式文本。

使用：
    /Users/xiaolin/miniforge3/envs/no1/bin/python3 scripts/rebuild_chunk_text.py

输入：
    data/stock_data/debug_data/03_reports_content_list/*_content_list.json  （MinerU 原始产物）
    data/stock_data/databases/chunked_reports/*.json                        （现有 chunk）

输出：
    data/stock_data/databases/chunked_reports_v2/*.json  （仅 text/length_tokens 被覆写，其他字段不变）

匹配键：(chunk.page, md5(chunk.table_body 全文))
    chunked_reports 中 chunk.page = content_list item.page_idx + 1（1-based）
    chunk.table_body 与 item.table_body 完全一致（原样保留）
    注意：必须用整段 table_body 做 md5，不能用前 N 字符——因为 HTML 表头标签
    （如 <table><tr><td rowspan=1 colspan=1>）在多张表间完全相同，会冲突。
"""
import hashlib
import json
import sys
from pathlib import Path

# 项目根目录加入 path，便于导入 src.text_splitter
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.text_splitter import TextSplitter


CONTENT_LIST_DIR = PROJECT_ROOT / "data/stock_data/debug_data/03_reports_content_list"
CHUNKED_SRC_DIR = PROJECT_ROOT / "data/stock_data/databases/chunked_reports"
CHUNKED_DST_DIR = PROJECT_ROOT / "data/stock_data/databases/chunked_reports_v2"


def make_key(page: int, table_body: str) -> tuple:
    """生成 chunk 匹配键：(page, md5(table_body 全文))。
    必须用整段 table_body 做 md5，不能用前 N 字符——HTML 表头标签在多张表间
    完全相同，会导致 key 冲突。
    """
    fingerprint = hashlib.md5(table_body.encode("utf-8")).hexdigest()
    return (page, fingerprint)


def rebuild_one_report(content_list_path: Path, splitter: TextSplitter) -> dict:
    """处理单份年报：从 content_list 重算所有表格 text，回填到 chunked_report。

    返回统计信息 dict。
    """
    report_name = content_list_path.name.replace("_content_list.json", "")
    chunked_path = CHUNKED_SRC_DIR / f"{report_name}.json"
    if not chunked_path.exists():
        return {"report": report_name, "status": "skipped", "reason": "chunked_report 不存在"}

    # 1. 读 content_list，为每个 table item 生成新 text，并构造匹配键 -> 新 text 映射
    with open(content_list_path, encoding="utf-8") as f:
        items = json.load(f)
    new_text_by_key: dict = {}
    table_item_count = 0
    fallback_count = 0  # 解析失败回退剥标签的表格数
    for item in items:
        if item.get("type") != "table":
            continue
        page_idx = item.get("page_idx")
        if page_idx is None:
            continue
        table_item_count += 1
        page = page_idx + 1  # 0-based -> 1-based，与 text_splitter 逻辑一致
        table_body = item.get("table_body", "")
        new_text = splitter._table_to_text(item)
        # 若新 text 走剥标签兜底（无 "\n" 行式结构），记为 fallback
        if "\n" not in new_text.split("表格内容：", 1)[-1]:
            fallback_count += 1
        key = make_key(page, table_body)
        new_text_by_key[key] = new_text

    # 2. 读 chunked_report，按 key 定位表格 chunk，覆写 text 和 length_tokens
    with open(chunked_path, encoding="utf-8") as f:
        chunked = json.load(f)
    chunks = chunked.get("content", {}).get("chunks", [])
    overwrite_count = 0
    miss_count = 0  # chunked 中找不到对应 content_list item 的表格 chunk 数
    for chunk in chunks:
        if chunk.get("sub_type") != "table":
            continue
        key = make_key(chunk.get("page", -1), chunk.get("table_body", ""))
        new_text = new_text_by_key.get(key)
        if new_text is None:
            miss_count += 1
            continue
        chunk["text"] = new_text
        chunk["length_tokens"] = splitter.count_tokens(new_text)
        overwrite_count += 1

    # 3. 写到 v2 目录（保持目录结构，文件名不变）
    CHUNKED_DST_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CHUNKED_DST_DIR / chunked_path.name
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(chunked, f, ensure_ascii=False, indent=2)

    return {
        "report": report_name,
        "status": "ok",
        "table_items": table_item_count,
        "overwritten": overwrite_count,
        "miss": miss_count,
        "fallback": fallback_count,
        "out": str(out_path),
    }


def main():
    if not CONTENT_LIST_DIR.exists():
        print(f"[错误] content_list 目录不存在: {CONTENT_LIST_DIR}")
        sys.exit(1)
    if not CHUNKED_SRC_DIR.exists():
        print(f"[错误] chunked_reports 目录不存在: {CHUNKED_SRC_DIR}")
        sys.exit(1)

    splitter = TextSplitter()
    cl_paths = sorted(CONTENT_LIST_DIR.glob("*_content_list.json"))
    print(f"共发现 {len(cl_paths)} 份 content_list")

    total_overwrite = 0
    total_miss = 0
    total_fallback = 0
    for cl_path in cl_paths:
        stats = rebuild_one_report(cl_path, splitter)
        if stats["status"] == "ok":
            total_overwrite += stats["overwritten"]
            total_miss += stats["miss"]
            total_fallback += stats["fallback"]
            print(
                f"[完成] {stats['report']}: 表格 item {stats['table_items']} 个，"
                f"覆写 {stats['overwritten']} 个，未匹配 {stats['miss']} 个，"
                f"回退剥标签 {stats['fallback']} 个"
            )
        else:
            print(f"[跳过] {stats['report']}: {stats['reason']}")

    print()
    print(f"=== 汇总 ===")
    print(f"总覆写表格 chunk: {total_overwrite}")
    print(f"总未匹配: {total_miss}")
    print(f"总回退剥标签: {total_fallback}")
    print(f"输出目录: {CHUNKED_DST_DIR}")


if __name__ == "__main__":
    main()
