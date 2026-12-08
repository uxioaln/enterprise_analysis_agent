# -*- coding: utf-8 -*-
"""公司名抽取引擎（上传侧反显确认方案 T1/T2，spec 见 docs/upload_confirmation_spec.md）。

解决的问题：POST /upload 的公司名原为前端自由文本输入，错别字/不规范名称一旦
写入 subset.csv 将永久挂在错误 key 下（垃圾进，垃圾出）。本模块从 PDF 文档自身
内容（封面、扉页）自动抽取公司名候选，反显给用户确认后才落库。

设计原则（spec C-3）：
  规则优先、LLM 仅兜底。规则具有确定性与可回归性；LLM 输出不确定，
  兜底结果同样必须经用户确认，绝不直接落库（C-4）。

规则管道（按优先级短路，多来源命中同一实体时评分叠加）：
  1. 扉页字段抽取：首页~第 3 页匹配 "公司简称/公司全称/证券代码" 成对字段，
     等同文档自己标注了"全称-简称"别名对，命中即最高置信；
  2. 封面全称正则：公司后缀模式取最长命中，剔除"年度报告/摘要"等噪声词；
  3. 文件名模式：【财报】X：前缀、公司名+年份+报告模式（扫描件降级时唯一来源）。

扫描件处理（R1-5）：首页无文本层时降级为仅用文件名规则；仍零候选时由
前端提示用户手动输入，不做 MinerU 解析后二次确认（C-5）。

LLM 兜底（R1-4）：规则零候选 / 多候选分差低于阈值时调用一次 AGICTO chat
（复用 src/api_requests.chat_completion 出口），输出 JSON 候选；解析失败
视为零候选走手输（RK-7 缓解）。

性能约束（NFR-1）：只读前 3 页，同步调用，典型年报 < 1 秒；单次上传至多
一次 LLM 调用（NFR-3）。
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Optional

_log = logging.getLogger(__name__)

# 读取 PDF 的最大页数（封面与扉页通常在前 3 页内，NFR-1 延迟约束）
_MAX_SCAN_PAGES = 3
# 返回候选的最大数量（top-3，R1-1）
_MAX_CANDIDATES = 3

# 各抽取来源的基础分（多来源命中同一实体时叠加，R1-3）
_SCORE_FIELD_FULL = 3.0    # 扉页"公司全称"字段（文档自标注，最高置信）
_SCORE_FIELD_SHORT = 3.0   # 扉页"公司简称"字段
_SCORE_FIELD_CODE = 0.5    # 扉页"证券代码"字段（辅助证据，仅加分）
_SCORE_COVER_REGEX = 2.0   # 封面后缀正则命中
_SCORE_FILENAME = 1.0      # 文件名模式命中
_SCORE_LLM_FALLBACK = 1.5  # LLM 兜底（低于规则字段/正则，高于文件名）

# LLM 兜底触发阈值（R1-4）：规则零候选，或 top1 与 top2 分差小于此值视为低置信
_LLM_FALLBACK_SCORE_GAP = 1.0
# LLM 兜底调用超时（秒）：chat_completion 内部含限流重试，不设上限会把上传接口
# 拖到远超 NFR-1 的延迟，超时即放弃兜底走手输（R1-4 / P-2）
_LLM_FALLBACK_TIMEOUT = 5.0

# head_text 参数哨兵：区分"调用方未提供（需自行读取 PDF）"与"扫描件无文本层（None）"
_HEAD_TEXT_UNSET = object()

# ---------- 正则模式定义 ----------

# 扉页成对字段：年报第二页几乎必有 "公司简称：xxx / 公司全称(名称)：xxx / 证券代码：xxx"
_FIELD_FULL_RE = re.compile(r"(?:公司全称|公司名称|公司的中文名称|中文全称)[：:\s]*([^\s，,。;；、]{2,40})")
_FIELD_SHORT_RE = re.compile(r"(?:公司简称|证券简称)[：:\s]*([^\s，,。;；、]{2,20})")
_FIELD_CODE_RE = re.compile(r"(?:证券代码|股票代码)[：:\s]*([0-9]{4,8})")

# 封面全称正则：公司后缀模式（中英文/全半角括号、字母数字混合均允许）
_COVER_SUFFIXES = ("股份有限公司", "有限责任公司", "集团有限公司", "有限公司")
_COVER_FULL_RE = re.compile(
    r"([\u4e00-\u9fa5A-Za-z0-9（）()]{2,30}?(?:股份有限公司|有限责任公司|集团有限公司|有限公司))"
)
# 封面正则噪声词：命中的候选含这些词则剔除（防"XX证券股份有限公司"审计机构、
# "XX年度报告"等误抽，RK-2 缓解）
_COVER_NOISE_WORDS = (
    "年度报告", "年报", "摘要", "会计师事务所", "证券事务所",
    "证券代码", "股票代码", "审计", "承销", "保荐", "上市", "交易所",
)

# 文件名模式：如 "【财报】中芯国际：xxx.pdf"、"中芯国际2025年报.pdf"、"比亚迪_2024年度报告.pdf"
_FILENAME_BRACKET_RE = re.compile(r"【[^】]*】\s*([^：:]{2,20})\s*[：:]")
_FILENAME_YEAR_RE = re.compile(r"^([\u4e00-\u9fa5A-Za-z0-9（）()]{2,20}?)(?=\s*(?:19|20)\d{2}|_|－|-|年)")


def _read_pdf_head_text(pdf_path: Path, max_pages: int = _MAX_SCAN_PAGES) -> Optional[str]:
    """读取 PDF 前 max_pages 页文本，返回拼接文本；无文本层（扫描件）返回 None。

    使用 pypdfium2（requirements.txt 已声明，src/pdf_mineru.py 同源依赖）。
    任何读取异常都视为无文本层，由上层降级到文件名规则（R1-5），
    不向上抛异常保证上传接口不被抽取器拖垮（Q-2）。
    """
    try:
        import pypdfium2 as pdfium
    except ImportError:
        _log.warning("未安装 pypdfium2，无法读取 PDF 文本层，降级为文件名规则抽取")
        return None
    try:
        pdf = pdfium.PdfDocument(str(pdf_path))
        try:
            texts = []
            total = min(len(pdf), max_pages)
            for i in range(total):
                page = pdf[i]
                text_page = page.get_textpage()
                # get_text_bounded 为整页文本读取接口（get_text_range 默认参数已被弃用）
                texts.append(text_page.get_text_bounded())
                text_page.close()
                page.close()
            merged = "\n".join(texts)
            # 空白文本视为扫描件（无文本层）
            return merged if merged and merged.strip() else None
        finally:
            pdf.close()
    except Exception as exc:
        _log.warning("读取 PDF 前几页文本失败(%s)，降级为文件名规则抽取: %s", pdf_path.name, exc)
        return None


def _strip_noise_candidates(names: list[str]) -> list[str]:
    """剔除含噪声词或过短的封面正则候选（RK-2 缓解）。"""
    cleaned = []
    for name in names:
        if len(name) < 4:
            continue
        if any(word in name for word in _COVER_NOISE_WORDS):
            continue
        cleaned.append(name)
    return cleaned


def is_company_full_name(name: str) -> bool:
    """判断字符串是否为规范的公司注册全称（以标准公司后缀结尾）。

    供确认接口校验客户端手输的 full_name：仅长度校验无法阻止任意字符串写入
    subset.csv（该列会被检索侧当作公司别名使用），要求必须以标准后缀结尾。
    """
    return any(name.endswith(suf) for suf in _COVER_SUFFIXES)


def _extract_from_filename(file_name: str) -> list[tuple[str, float, str]]:
    """文件名模式抽取：返回 [(公司名候选, 分数, 来源)]。

    置信度低于文档内容抽取，但扫描件降级时是唯一来源（R1-5）。
    """
    stem = Path(file_name).stem
    results: list[tuple[str, float, str]] = []
    # 模式一：【财报】中芯国际：xxx（项目约定前缀）
    m = _FILENAME_BRACKET_RE.search(stem)
    if m:
        name = m.group(1).strip()
        if len(name) >= 2:
            results.append((name, _SCORE_FILENAME, "filename"))
    # 模式二：中芯国际2025年报 / 比亚迪_2024年度报告（取年份/分隔符前的名字段）
    if not results:
        m = _FILENAME_YEAR_RE.match(stem)
        if m:
            name = m.group(1).strip()
            if len(name) >= 2:
                results.append((name, _SCORE_FILENAME, "filename"))
    return results


def _merge_candidates(raw: list[tuple[str, float, str]]) -> list[dict]:
    """合并同实体候选（full_name 相同或互为包含视为同实体），评分叠加，返回 top-N。

    raw 元素：(公司名, 分数, 来源)。合并键用规范化小写串；互为包含的
    候选（如"中芯国际"与"中芯国际集成电路制造有限公司"）合并到更长的一方。
    """
    # 先按精确归一化合并
    merged: dict[str, dict] = {}
    order: list[str] = []
    for name, score, source in raw:
        if not name or len(name) < 2:
            continue
        key = re.sub(r"\s+", "", name).lower()
        if key not in merged:
            merged[key] = {"name": name, "score": 0.0, "sources": []}
            order.append(key)
        merged[key]["score"] += score
        merged[key]["sources"].append(source)
    # 再按包含关系合并（短名并入长名，分数叠加）
    # 合并约束（防子公司吞简称）：仅当短名是长名的**前缀**、长名去掉短名后的
    # 剩余部分不以括号开头（排除"招商银行（欧洲）有限公司"这类地区修饰子公司）、
    # 且长名以标准公司后缀结尾时才合并；否则短名保留为独立候选
    keys = list(order)
    for short_key in keys:
        for long_key in keys:
            if short_key == long_key:
                continue
            if not (short_key in merged and long_key in merged):
                continue
            if not long_key.startswith(short_key) or len(short_key) < 2:
                continue
            remainder = long_key[len(short_key):]
            if remainder.startswith("(") or remainder.startswith("（"):
                continue
            if not any(long_key.endswith(suf) for suf in _COVER_SUFFIXES):
                continue
            merged[long_key]["score"] += merged[short_key]["score"]
            merged[long_key]["sources"].extend(merged[short_key]["sources"])
            # 长名覆盖显示名（保留更完整的注册名）
            if len(merged[long_key]["name"]) < len(merged[short_key]["name"]):
                merged[long_key]["name"] = merged[short_key]["name"]
            del merged[short_key]
            break
    candidates = [
        {"company_name": v["name"], "score": round(v["score"], 2), "source": "+".join(dict.fromkeys(v["sources"]))}
        for v in merged.values()
    ]
    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates[:_MAX_CANDIDATES]


def extract_company_candidates(pdf_path, file_name: str, enable_llm_fallback: bool = True,
                               head_text=_HEAD_TEXT_UNSET) -> list[dict]:
    """主入口：从 PDF 抽取公司名候选，返回 [{company_name, score, source}] 按分数降序。

    参数：
        pdf_path: 已保存的 PDF 文件路径（Path 或 str）；
        file_name: 原始文件名（文件名模式与候选回显用）；
        enable_llm_fallback: 是否允许 LLM 兜底（离线回填等场景可关闭以省调用）；
        head_text: 已读取的 PDF 前几页文本；不传时自行读取（_HEAD_TEXT_UNSET），
            传 None 表示扫描件（无文本层），由 extract_company_info 传入复用。
    返回：候选列表（可能为空，为空时前端提示手动输入，R7-3）。
    候选 company_name 为展示与确认主名；full_name / stock_code 经
    extract_company_details 附加（见下）。
    """
    pdf_path = Path(pdf_path)
    raw: list[tuple[str, float, str]] = []

    # ---- 第 1 层：文档文本（扉页字段 -> 封面正则） ----
    head_text = _read_pdf_head_text(pdf_path) if head_text is _HEAD_TEXT_UNSET else head_text
    if head_text:
        # 扉页成对字段：最高置信，命中即同时拿到简称/全称/证券代码
        m_full = _FIELD_FULL_RE.search(head_text)
        m_short = _FIELD_SHORT_RE.search(head_text)
        m_code = _FIELD_CODE_RE.search(head_text)
        if m_full:
            raw.append((m_full.group(1).strip(), _SCORE_FIELD_FULL, "field_full"))
        if m_short:
            raw.append((m_short.group(1).strip(), _SCORE_FIELD_SHORT, "field_short"))
        # 证券代码不作为候选，仅在扉页字段命中时作为辅助证据对全称/简称各加小分
        if m_code and (m_full or m_short):
            if m_full:
                raw.append((m_full.group(1).strip(), _SCORE_FIELD_CODE, "field_code"))
            if m_short:
                raw.append((m_short.group(1).strip(), _SCORE_FIELD_CODE, "field_code"))
        # 扉页字段已命中"全称"则短路（不再跑封面正则，避免审计机构等噪声进入候选）；
        # 仅命中"简称"时仍跑封面正则补注册全称（如"中芯国际"需配封面全称形成别名对）
        if not m_full:
            cover_hits = _strip_noise_candidates([m.group(1).strip() for m in _COVER_FULL_RE.finditer(head_text)])
            for name in cover_hits:
                raw.append((name, _SCORE_COVER_REGEX, "cover_regex"))
    else:
        _log.info("[公司名抽取] %s 无文本层（扫描件），降级为文件名规则", file_name)

    # ---- 第 2 层：文件名模式（文本层候选为空时兜底，扫描件唯一来源） ----
    if not raw:
        raw.extend(_extract_from_filename(file_name))

    candidates = _merge_candidates(raw)

    # ---- 第 3 层：LLM 兜底（R1-4） ----
    if enable_llm_fallback and _need_llm_fallback(candidates, head_text):
        llm_candidates = _llm_fallback_extract(head_text, file_name)
        # LLM 候选与规则候选合并（不同实体时保留两者供用户选择）
        combined = [
            (c["company_name"], c["score"], c["source"]) for c in candidates
        ] + [
            (c, _SCORE_LLM_FALLBACK, "llm_fallback") for c in llm_candidates
        ]
        candidates = _merge_candidates(combined)

    _log.info("[公司名抽取] %s -> %s", file_name, [c["company_name"] for c in candidates])
    return candidates


def _need_llm_fallback(candidates: list[dict], head_text: Optional[str]) -> bool:
    """LLM 兜底触发条件（R1-4）：规则零候选 / top1-top2 分差不足 / 有文本但零命中。"""
    if not candidates:
        # 有文本层却零候选 -> 文档版式特殊，值得 LLM 看一眼；无文本层（扫描件）LLM 无输入，不触发
        return head_text is not None
    if len(candidates) >= 2 and (candidates[0]["score"] - candidates[1]["score"]) < _LLM_FALLBACK_SCORE_GAP:
        return True
    return False


def _llm_fallback_extract(head_text: Optional[str], file_name: str) -> list[str]:
    """LLM 兜底抽取：调用 AGICTO chat（复用 api_requests.chat_completion 出口）。

    输出要求 JSON，经 json_repair 宽松解析；任何失败（限流/超时/坏 JSON）
    均返回空列表走手输兜底，不影响上传主流程（RK-7 缓解）。

    调用受 _LLM_FALLBACK_TIMEOUT 约束：chat_completion 内含限流检查与重试，
    不设上限时单次兜底可能远超 NFR-1/P-2 的延迟预算，超时即放弃兜底走手输。
    """
    if not head_text:
        return []
    try:
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
        from src.api_requests import chat_completion
        prompt = (
            "以下是一份 PDF 文档前几页的文本。请识别该文档所属的公司主体，"
            "以 JSON 数组格式返回 1-3 个候选公司名（按可能性从高到低），"
            '格式如：["公司全称", "公司简称"]。只输出 JSON 数组，不要输出其他内容。\n\n'
            f"文件名：{file_name}\n文档前几页文本：\n{head_text[:2000]}"
        )
        executor = ThreadPoolExecutor(max_workers=1)
        try:
            future = executor.submit(
                chat_completion,
                system_content="你是企业文档信息抽取助手，只输出 JSON。",
                human_content=prompt,
            )
            content = future.result(timeout=_LLM_FALLBACK_TIMEOUT)
        except FuturesTimeoutError:
            _log.warning(
                "[公司名抽取] LLM 兜底超时(%s 秒)，视为零候选走手输: %s",
                _LLM_FALLBACK_TIMEOUT, file_name,
            )
            return []
        finally:
            # 不等待仍在执行的调用线程，避免超时后继续阻塞上传请求
            executor.shutdown(wait=False)
        # json_repair 为项目既有依赖（requirements.txt），可容忍 markdown 代码块包裹
        from json_repair import repair_json
        parsed = json.loads(repair_json(content))
        if isinstance(parsed, str):
            parsed = [parsed]
        if not isinstance(parsed, list):
            return []
        names = [str(n).strip() for n in parsed if isinstance(n, (str, int)) and len(str(n).strip()) >= 2]
        return names[:_MAX_CANDIDATES]
    except Exception as exc:
        _log.warning("[公司名抽取] LLM 兜底失败，视为零候选走手输: %s", exc)
        return []


def extract_company_details(pdf_path, file_name: str, head_text=_HEAD_TEXT_UNSET) -> dict:
    """抽取公司详情（供 subset.csv 的 full_name 列与前端反显使用）。

    返回 {"full_name": str|None, "short_name": str|None, "stock_code": str|None}。
    full_name 两级规则来源（与存量回填脚本一致，C-3 确定性原则）：
      1. 扉页自标注"公司全称/公司名称"字段（文档自标注，最高可信）；
      2. 封面注册全称正则的最长后缀命中（A股年报扉页常只有"公司简称"，
         如"公司简称：贵州茅台"，此时封面全称是唯一确定来源）。
    两级均未命中（扫描件/版式特殊）时返回 None，由上层提示用户手输。

    head_text：已读取的 PDF 前几页文本；不传时自行读取（_HEAD_TEXT_UNSET），
    传 None 表示扫描件（无文本层），由 extract_company_info 传入复用。
    """
    pdf_path = Path(pdf_path)
    head_text = _read_pdf_head_text(pdf_path) if head_text is _HEAD_TEXT_UNSET else head_text
    details = {"full_name": None, "short_name": None, "stock_code": None}
    if not head_text:
        return details
    m_full = _FIELD_FULL_RE.search(head_text)
    m_short = _FIELD_SHORT_RE.search(head_text)
    m_code = _FIELD_CODE_RE.search(head_text)
    if m_full:
        details["full_name"] = m_full.group(1).strip()
    if m_short:
        details["short_name"] = m_short.group(1).strip()
    if m_code:
        details["stock_code"] = m_code.group(1).strip()
    # 回退：扉页无全称字段时取封面注册全称。选择策略：
    # 1) 若扉页有简称（主体强信号），优先选包含该简称的封面全称（排除封面
    #    出现的子公司/关联公司名，如"招银网络科技（深圳）有限公司"之于"招商银行"）；
    # 2) 否则取第一个封面命中——年报封面顶部出现的第一个全称即主体，
    #    子公司/关联公司（招银理财、招商基金等）只在后续正文页出现
    if not details["full_name"]:
        cover_hits = _strip_noise_candidates(
            [m.group(1).strip() for m in _COVER_FULL_RE.finditer(head_text)]
        )
        if cover_hits:
            short = details.get("short_name")
            containing = [h for h in cover_hits if short and short in h]
            details["full_name"] = (max(containing, key=len) if containing
                                    else cover_hits[0])
    return details


def extract_company_info(pdf_path, file_name: str,
                        enable_llm_fallback: bool = True) -> tuple[list[dict], dict]:
    """一次解析 PDF 前几页文本，同时返回 (候选列表, 扉页详情)。

    等价于依次调用 extract_company_candidates + extract_company_details，但只解析
    一次 PDF 前几页：上传接口需要两者结果，重复解析会把同一文件的 IO 与文本抽取
    耗时叠加两次（NFR-1）。
    """
    pdf_path = Path(pdf_path)
    head_text = _read_pdf_head_text(pdf_path)
    candidates = extract_company_candidates(
        pdf_path, file_name, enable_llm_fallback=enable_llm_fallback, head_text=head_text
    )
    details = extract_company_details(pdf_path, file_name, head_text=head_text)
    return candidates, details
