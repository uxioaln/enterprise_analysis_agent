# -*- coding: utf-8 -*-
"""表格确定性查询工具（T1 table_query）的纯函数模块。

对 chunked_reports 分块库中的表格块（sub_type=='table'）做确定性扫描：
按表名关键词匹配 table_caption 入围整表，可选行关键词在解析后的行单元格中
做包含过滤，返回带页码的命中表格行文本。无 LLM 调用、无网络依赖。

设计约束（对应 SPEC_T1_T2.md T1 节）：
- 不改 embedding 文本（_table_to_text 有 22.2% 误拒答的回滚教训），仅在查询侧工作；
- HTML 解析用 stdlib html.parser（镜像内无 lxml/html5lib，pd.read_html 不可用，
  经 TK-5 全量摸底验证：1431/1431 张表可解析，3.6% 列数不齐不影响行级包含匹配）；
- 空结果返回空 list 而不抛异常——"表格中确实没有"是合法结论，
  由 generate 自然产出"未披露"，与检索通道的 ValueError 语义有意区分；
- 单表超 MAX_ROWS 行截断并标注完整表页码，防止 token 膨胀。
"""

import json
import re
from html.parser import HTMLParser
from pathlib import Path

MAX_ROWS = 30  # 单表返回的最大行数（不含表头），超出截断并标注
MAX_FALLBACK_TABLES = 5  # 第二遍降级通道的命中表数上限，防止常见行词命中大量无关表


class _TableHTMLParser(HTMLParser):
    """解析 MinerU 产出的 table HTML 为行列网格，rowspan/colspan 展开为重复值。

    逐表独立实例使用；不规则 HTML（缺 </td>、嵌套表）由 HTMLParser 容错，
    解析结果列数不齐时不抛错（行级包含匹配不依赖列对齐）。
    """

    def __init__(self):
        super().__init__()
        self._grid: list[list] = []   # 展开网格，None 为占位
        self._r = -1                  # 当前行索引（遇 <tr> 递增）
        self._c = 0                   # 当前列游标
        self._in_cell = False
        self._buf: list[str] = []
        self._attrs: dict = {}

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._r += 1
            self._c = 0
            while len(self._grid) <= self._r:
                self._grid.append([])
        elif tag in ("td", "th"):
            self._in_cell = True
            self._buf = []
            self._attrs = dict(attrs)

    def handle_data(self, data):
        if self._in_cell:
            self._buf.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._in_cell:
            text = " ".join("".join(self._buf).split())
            try:
                rowspan = max(1, int(self._attrs.get("rowspan", 1) or 1))
                colspan = max(1, int(self._attrs.get("colspan", 1) or 1))
            except ValueError:
                rowspan = colspan = 1
            row = self._grid[self._r]
            # 跳过被上行 rowspan 占位的列
            while self._c < len(row) and row[self._c] is not None:
                self._c += 1
            # 合并单元格展开：跨度内每个位置填入同一文本
            for dr in range(rowspan):
                r = self._r + dr
                while len(self._grid) <= r:
                    self._grid.append([])
                while len(self._grid[r]) < self._c + colspan:
                    self._grid[r].append(None)
                for dc in range(colspan):
                    self._grid[r][self._c + dc] = text
            self._c += colspan
            self._in_cell = False

    def result(self) -> list[list[str]]:
        return [[("" if c is None else c) for c in row] for row in self._grid]


def parse_table_html(body: str) -> list[list[str]]:
    """table_body HTML -> 行列网格（含表头行）。解析失败抛 ValueError。"""
    if not body or not body.strip():
        raise ValueError("table_body 为空")
    parser = _TableHTMLParser()
    parser.feed(body)
    parser.close()
    grid = parser.result()
    if not grid:
        raise ValueError("table_body 中未解析出任何行")
    return grid


def _join_lines(value) -> str:
    # table_caption / table_footnote 在分块库中为 list，归一为换行拼接的字符串
    if isinstance(value, list):
        return "\n".join(str(v) for v in value if v).strip()
    return str(value or "").strip()


def _iter_table_chunks(documents_dir: Path, company_name: str):
    """按 metainfo.company_name 扫描分块库，产出 (chunk, file_name) 表格块迭代器。

    缺 company_name 的旧数据文件跳过（复用既有跳过保护语义，不因脏数据抛错）。
    """
    documents_dir = Path(documents_dir)
    for path in sorted(documents_dir.glob("*.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                doc = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        metainfo = doc.get("metainfo", {}) if isinstance(doc, dict) else {}
        if not metainfo.get("company_name"):
            continue
        if metainfo["company_name"] != company_name:
            continue
        chunks = doc.get("content", {}).get("chunks", [])
        for chunk in chunks:
            if isinstance(chunk, dict) and chunk.get("sub_type") == "table":
                yield chunk, metainfo.get("file_name", "")


def _render_table(caption: str, footnote: str, page, header: list[str],
                  rows: list[list[str]], total_rows: int, note: str = "") -> str:
    """渲染命中表为可读文本：表名 + 单位/脚注 + 表头行 + 命中行 + 截断标注。"""
    lines = [f"表格：{caption or '(无表名)'}（第 {page} 页）"]
    if footnote:
        lines.append(f"表注：{footnote}")
    if note:
        lines.append(note)
    if header:
        lines.append("表头：" + " | ".join(header))
    for row in rows:
        lines.append(" | ".join(row))
    if total_rows > len(rows):
        lines.append(f"（表格过大，仅返回前 {len(rows)} 行，完整表见第 {page} 页）")
    return "\n".join(lines)


def _normalize_caption(caption: str) -> str:
    # 跨页续表归一化：去掉"（续）"/"(续)"/"续表"等标记（容忍右括号缺失的
    # 截断形态如"...主要特征(续"，以及带序号的"续表1/续表2"尾随数字），
    # 使同一逻辑表被拆成的多个块归为一组
    return re.sub(r"[（(]\s*续[^)）]*[)）]?|续表\d*", "", caption).strip()


def _row_no_digits(row: list[str]) -> bool:
    # 该行所有单元格均不含数字（表头行的典型特征，数据行一般含金额/年份数字）
    return not any(ch.isdigit() for cell in row for ch in cell)


def _split_header(grid: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    """切分表头与数据行：首行恒为表头。

    两行复合表头启发式：表至少 3 行且前两行均不含数字时，视为两行表头，
    按列拼接为"首行 / 次行"（列宽不齐时补空对齐），数据行从第三行起；
    其余情况仅取首行为表头。最多吸收两行，不会吞掉含数字的数据行。
    """
    if len(grid) >= 3 and _row_no_digits(grid[0]) and _row_no_digits(grid[1]):
        width = max(len(grid[0]), len(grid[1]))
        top = grid[0] + [""] * (width - len(grid[0]))
        sub = grid[1] + [""] * (width - len(grid[1]))
        header = [f"{a} / {b}".strip(" /") for a, b in zip(top, sub)]
        return header, grid[2:]
    return grid[0], grid[1:]


def _eval_block(chunk: dict, row_key: str | None):
    """评估单个表格块：解析 body 并做行过滤。

    返回 (grid, header, data_rows, matched_rows)；grid 为 None 表示
    无 body 或解析失败（走拍平文本降级）。row_key 为 None 时 matched_rows
    即全部数据行。
    """
    body = (chunk.get("table_body") or "").strip()
    if not body:
        return None, [], [], []
    try:
        grid = parse_table_html(body)
    except ValueError:
        return None, [], [], []  # 单表解析失败降级，不阻塞整次查询
    header, data_rows = _split_header(grid)
    if row_key:
        matched = [r for r in data_rows if any(row_key in cell for cell in r)]
    else:
        matched = data_rows
    return grid, header, data_rows, matched


def query_tables(documents_dir, company_name: str, table_keyword: str,
                 row_filter: str | None = None, max_rows: int = MAX_ROWS) -> list[dict]:
    """表格确定性查询主入口。

    table_keyword 匹配 table_caption 入围整表（caption 为空时退而用拍平 text 匹配，
    覆盖无表名的表格块）；row_filter 在入围表的行单元格中做包含匹配，
    命中行连同表头一起返回；无 row_filter 时返回整表（超 max_rows 截断）。
    跨页续表按归一化 caption 归组：组内任一块命中即整组返回，未命中行过滤的
    组内块以表头+说明的形式携带，避免续表割裂丢上下文。
    单表解析失败降级为拍平 text 包含匹配，不阻塞整次查询；无命中返回空 list。
    公司名归一化兜底：按原公司名精确扫描零命中时，经三层匹配修正公司名后重扫。
    """
    if not table_keyword or not table_keyword.strip():
        raise ValueError("table_keyword 不能为空")
    documents_dir = Path(documents_dir)
    keyword = table_keyword.strip()
    row_key = row_filter.strip() if row_filter else None

    def _collect(company: str) -> tuple[dict, list, list]:
        """按指定公司名扫描表格块并入围归组（第一遍逻辑，兜底重扫复用）。

        返回 (groups, singles, all_chunks)，归组逻辑与原实现完全一致：
        keyword 入围 + 按归一化 caption 归组，空 caption 各自成组。
        """
        groups_: dict = {}
        singles_: list = []
        all_chunks_: list = []   # 缓存全公司表格块，供第二遍降级用
        for chunk, file_name in _iter_table_chunks(documents_dir, company):
            all_chunks_.append((chunk, file_name))
            caption = _join_lines(chunk.get("table_caption"))
            flat_text = chunk.get("text") or ""
            if keyword in caption or (not caption and keyword in flat_text):
                entry = (chunk, file_name)
                norm = _normalize_caption(caption)
                if norm:
                    groups_.setdefault(norm, []).append(entry)
                else:
                    singles_.append([entry])
        return groups_, singles_, all_chunks_

    # 第一遍：keyword 入围 + 按归一化 caption 归组（空 caption 各自成组，避免全库合并）
    groups, singles, all_chunks = _collect(company_name)

    # 公司名归一化兜底（纵深防御层）：按原公司名精确扫描零命中时
    # （LLM 抽参输出注册全称/简称变体/错别字等场景），经三层匹配修正后重扫一遍；
    # _iter_table_chunks 内部逻辑保持不变，修正名与分块库 metainfo 同源必然可命中
    if not all_chunks:
        # 延迟导入，保持本模块"无 LLM 调用、无网络依赖"的轻量加载特性
        from src.company_matcher import match_company
        matched = match_company(documents_dir, company_name)
        if matched is not None and matched.name != company_name:
            groups, singles, all_chunks = _collect(matched.name)

    # 第二遍降级：整库 keyword → caption 零命中但 row_key 存在时，
    # 退而用 row_key 在拍平 text 里做包含匹配（行级关键词直接对数据，比
    # caption 匹配更可靠；MinerU caption 与 LLM 抽参语义提炼的 table_keyword
    # 可能完全不重叠，如"营业收入分地区构成" vs "主营业务分行业情况"）。
    # 命中表数受 MAX_FALLBACK_TABLES 上限约束：row_key 为常见词（如"国外"）
    # 时可能命中全库大量无关表，防止 token 膨胀侵蚀生成预算。
    if not groups and not singles and row_key:
        fallback_hits = 0
        for chunk, file_name in all_chunks:
            if fallback_hits >= MAX_FALLBACK_TABLES:
                break  # 达到降级通道命中表数上限，优先保住生成预算
            flat_text = chunk.get("text") or ""
            if row_key in flat_text:
                caption = _join_lines(chunk.get("table_caption"))
                entry = (chunk, file_name)
                norm = _normalize_caption(caption)
                if norm:
                    groups.setdefault(norm, []).append(entry)
                else:
                    singles.append([entry])
                fallback_hits += 1

    results: list[dict] = []
    for group in list(groups.values()) + singles:
        # 组内块按页码排序，保证续表按原文顺序拼接
        group.sort(key=lambda e: (e[0].get("page") is None, e[0].get("page") or 0))
        evaluated = []
        for chunk, file_name in group:
            grid, header, _rows, matched = _eval_block(chunk, row_key)
            evaluated.append((chunk, file_name, grid, header, matched))
        # 组级命中判定：行过滤时任一块命中即整组返回；无行过滤时整组返回
        if row_key:
            group_hit = any(
                matched or (grid is None and row_key in (c.get("text") or ""))
                for c, _f, grid, _h, matched in evaluated)
            if not group_hit:
                continue
        for chunk, file_name, grid, header, matched in evaluated:
            caption = _join_lines(chunk.get("table_caption"))
            footnote = _join_lines(chunk.get("table_footnote"))
            page = chunk.get("page")
            flat_text = chunk.get("text") or ""
            body = (chunk.get("table_body") or "").strip()
            if grid is None:
                # 降级通道：无 body（图片型表格）或解析失败
                if row_key and row_key not in flat_text and not any(
                        m for _c, _f, _g, _h, m in evaluated):
                    continue
                note = ("（该表为图片格式，仅提供表名与页码）" if not body
                        else "（该表未能解析为结构化行列，仅提供拍平文本）")
                text = (f"表格：{caption or '(无表名)'}（第 {page} 页）\n"
                        + (f"表注：{footnote}\n" if footnote else "")
                        + note + ("\n" + flat_text if body else ""))
                results.append({"page": page, "text": text,
                                "table_caption": caption, "file_name": file_name})
                continue
            if row_key and not matched:
                # 同一逻辑表的未命中部分：仅携带表头，保持续表上下文完整
                text = (f"表格：{caption or '(无表名)'}（第 {page} 页）\n"
                        + (f"表注：{footnote}\n" if footnote else "")
                        + "（该部分未命中行过滤条件，属同一逻辑表的组成部分）\n"
                        + ("表头：" + " | ".join(header) if header else ""))
                results.append({"page": page, "text": text,
                                "table_caption": caption, "file_name": file_name})
                continue
            shown = matched[:max_rows]
            text = _render_table(caption, footnote, page, header, shown, len(matched))
            results.append({"page": page, "text": text,
                            "table_caption": caption, "file_name": file_name})
    return results
