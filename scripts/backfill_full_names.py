# -*- coding: utf-8 -*-
"""存量回填脚本（一次性，T7，spec R5-1，docs/upload_confirmation_spec.md）。

用途：为已入库的存量 PDF 补全 subset.csv 的 full_name 列（R4-1），
使历史数据获得与新增文档一致的"全称-简称"别名能力。

数据来源：仅采信 PDF 扉页自标注的"公司全称/公司名称"字段
（src.company_extractor.extract_company_details），封面正则与文件名
不作为 full_name 依据（C-3：可信度不足的来源宁可留空）。

用法（在项目根目录执行）：
    # 先演练：只打印回填计划，不写盘（RK-5：先在副本上验证）
    python scripts/backfill_full_names.py --dry-run
    # 正式回填：直接更新 data/stock_data/subset.csv
    python scripts/backfill_full_names.py

失败处理：抽取失败（扫描件/扉页无字段/PDF 缺失）的条目只记日志转人工补录，
不阻塞整体回填（R5-1）；已有 full_name 的条目跳过（幂等，可重复执行）。
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from pyprojroot import here

# 允许以 `python scripts/backfill_full_names.py` 直接运行时找到项目包
sys.path.insert(0, str(here()))

from src.company_extractor import extract_company_details  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("backfill")


def backfill(subset_path: Path, pdf_reports_dir: Path, dry_run: bool = False) -> pd.DataFrame:
    """执行回填：返回处理后的 DataFrame（dry_run 时写盘动作跳过）。"""
    try:
        df = pd.read_csv(subset_path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(subset_path, encoding="gbk")

    if "full_name" not in df.columns:
        df["full_name"] = ""

    filled, skipped, failed = 0, 0, 0
    for idx, row in df.iterrows():
        file_name = str(row.get("file_name", ""))
        if not file_name:
            continue
        # 幂等：已有 full_name 的条目跳过
        if str(row.get("full_name", "") or "").strip():
            skipped += 1
            continue
        pdf_path = pdf_reports_dir / file_name
        if not pdf_path.exists():
            log.warning("[回填失败] PDF 不存在: %s", pdf_path)
            failed += 1
            continue
        try:
            # extract_company_details 内含两级确定性规则来源（扉页字段优先，
            # 封面注册全称正则回退），与上传确认流共用同一实现（C-3）
            details = extract_company_details(pdf_path, file_name)
            full_name = details.get("full_name")
        except Exception as exc:
            log.warning("[回填失败] %s 抽取异常: %s", file_name, exc)
            failed += 1
            continue
        if not full_name:
            # 两级规则均未命中（扫描件/版式特殊）：留空转人工，不用低置信来源顶替（C-8）
            log.warning("[回填失败] %s 未找到公司全称，留空待人工补录", file_name)
            failed += 1
            continue
        df.at[idx, "full_name"] = full_name
        log.info("[回填] %s: full_name <- %s", file_name, full_name)
        filled += 1

    log.info("回填完成：新增 %d 条，已有跳过 %d 条，失败待人工 %d 条", filled, skipped, failed)
    if dry_run:
        log.info("[dry-run] 未写盘。以下为将写入的内容预览：")
        print(df[["file_name", "company_name", "full_name"]].to_string(index=False))
    else:
        df.to_csv(subset_path, index=False, encoding="utf-8")
        log.info("已写盘: %s", subset_path)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="为存量 PDF 回填 subset.csv 的 full_name 列")
    parser.add_argument("--dry-run", action="store_true", help="只打印回填计划，不写盘")
    args = parser.parse_args()

    data_root = here() / "data" / "stock_data"
    subset_path = data_root / "subset.csv"
    pdf_reports_dir = data_root / "pdf_reports"
    if not subset_path.exists():
        log.error("未找到 subset.csv: %s", subset_path)
        sys.exit(1)
    backfill(subset_path, pdf_reports_dir, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
