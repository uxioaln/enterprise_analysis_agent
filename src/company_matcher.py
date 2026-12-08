# -*- coding: utf-8 -*-
"""公司名归一化匹配模块（单一职责，供 Agent 抽参层与检索层复用）。

解决的问题：LLM 抽参可能把用户所说的简称扩写为注册全称（如"中芯国际" ->
"中芯国际集成电路制造有限公司"），或附加多余企业后缀、含错别字，而下游检索
按 metainfo.company_name 精确匹配，导致整条链路报 "No report found"。

三层匹配策略（顺序短路，命中即返回，宁缺勿错）：
  L0-exact       精确匹配：hash 集合 O(1)，与改造前行为完全一致；
  L1-normalized  规范化匹配：全半角统一、去空白、去括号别名、剥离保守企业后缀
                 后做双向包含判断，要求唯一命中，歧义则交给 L2 仲裁；
  L2-similarity  相似度兜底：difflib.SequenceMatcher 打分，要求唯一最高分
                 且与次高分有分差，否则放弃匹配（防止错配到别的公司）。

候选集来源：documents_dir 分块库各 JSON 的 metainfo.company_name（与检索层
实际匹配字段同源，保证修正后的名字必然能被检索命中）。候选集为几十量级的
封闭小集合，进程内缓存 + 指纹失效重建。

【演进位（R6）】当前候选召回为"全量扫描 + hash"，候选 < 5000 家时延迟为
微秒~毫秒级；候选集增长到 5000 家以上时，_CompanyIndex 内部升级为 n-gram
倒排索引（2-gram 倒排到公司名列表，查询只对共享 gram 的候选算相似度），
百万级开放集再升级为 embedding + FAISS ANN 召回。对外接口 match_company
不变，调用方无感。
"""
from __future__ import annotations

import difflib
import json
import logging
import re
import threading
import unicodedata
from pathlib import Path
from typing import Iterable, NamedTuple

_log = logging.getLogger(__name__)

# L2 相似度阈值：低于此分数不视为匹配（宁缺勿错，防止错配到别的公司）
_SIMILARITY_THRESHOLD = 0.7
# L2 唯一性分差：最高分与次高分差距不足此值视为歧义，放弃匹配
_SIMILARITY_GAP = 0.05
# 名称最小有效长度：规范化后剩余长度不足此值不再参与匹配（过短不足以标识公司）
_MIN_NAME_LENGTH = 2
# L1 包含匹配的短侧最小长度：包含关系中较短一方不足 3 字时不再按包含命中，
# 防止"国际"这类 2 字弱标识被唯一包含而误配（如 "国际" ⊂ "中芯国际"）；
# 2 字输入仍可走 L0 精确与 L2 相似度通道，且归一化相等不受影响
_CONTAINMENT_MIN = 3

# 企业后缀白名单（保守，避免误剥"半导体/时代"等核心词）：按长度降序尝试从尾部剥离。
# "华虹半导体"中的"半导体"不在白名单内，天然不受影响。
_SUFFIXES = (
    "股份有限公司", "有限责任公司", "责任公司", "有限公司",
    "集团公司", "控股集团", "集团", "控股", "公司", "股份",
)

# 括号别名段：如 "XX有限公司（XX）" 中的 "（XX）" 整段剔除（全半角括号均可）
_PAREN_RE = re.compile(r"[（(][^（）()]*[)）]")


class CompanyMatch(NamedTuple):
    """匹配结果：name=知识库中的规范公司名，method=命中的匹配层级，score=得分。"""
    name: str
    method: str
    score: float


def normalize_company_name(name: str) -> str:
    """归一化公司名：NFKC 全半角统一、去空白、转小写、去括号别名、剥离保守企业后缀。

    幂等性保证：normalize(normalize(x)) == normalize(x)。
    后缀剥离带双保护：仅当剩余核心长度 >= _MIN_NAME_LENGTH 且该次剥离的后缀
    不超过当前串的一半时才执行（防止把短名剥成空串或残名）。
    """
    if not name:
        return ""
    # NFKC：全角字母/数字/括号 -> 半角（"（"->"("，全角空格 -> 半角）
    text = unicodedata.normalize("NFKC", str(name))
    text = re.sub(r"\s+", "", text).lower()
    # 括号段可能嵌套残留（如 "a（（x））b" 一轮剔除后剩 "a（）b"），迭代至稳定
    while True:
        stripped = _PAREN_RE.sub("", text)
        if stripped == text:
            break
        text = stripped
    # 迭代从尾部剥离企业后缀：每轮取第一个命中的白名单后缀，双保护通过才剥
    while True:
        for suffix in _SUFFIXES:
            if (text.endswith(suffix)
                    and len(suffix) * 2 <= len(text)
                    and len(text) - len(suffix) >= _MIN_NAME_LENGTH):
                text = text[: -len(suffix)]
                break
        else:
            break  # 本轮没有任何后缀可剥，结束
    return text


class _CompanyIndex:
    """单目录公司名索引：承载三层匹配的候选数据，进程内由缓存层持有。

    R6 演进位：候选召回策略集中在 _normalized 遍历处，升级为倒排索引/ANN 时
    仅需改造本类的构建与 L1/L2 的候选获取逻辑，match_company 接口不变。
    """

    def __init__(self, names: Iterable[str], file_map: dict[str, Path] | None = None):
        # 去重后的规范公司名列表（保持文件序，结果可复现）
        self.names: list[str] = list(names)
        self.exact: frozenset[str] = frozenset(self.names)
        # 公司名 -> 持有该 metainfo 的首个分块文件路径（排序遍历取首个，
        # 与检索层"命中即停"语义一致），供调用方直接定位文档、避免全量重读
        self.file_map: dict[str, Path] = file_map or {}
        # 预计算每个候选的归一化形式，匹配时避免重复归一化
        self._normalized: list[tuple[str, str]] = [
            (n, normalize_company_name(n)) for n in self.names
        ]

    def match(self, company_name: str) -> CompanyMatch | None:
        """三层匹配主入口：返回 CompanyMatch 或 None（失配/歧义）。"""
        # L0 精确匹配：hash 命中直接返回，零额外开销（与改造前行为一致）
        if company_name in self.exact:
            return CompanyMatch(company_name, "L0-exact", 1.0)
        if not self.names:
            return None
        norm = normalize_company_name(company_name)
        if len(norm) < _MIN_NAME_LENGTH:
            return None
        # L1 规范化匹配：归一化相等或双向包含；包含要求较短一方 >= _CONTAINMENT_MIN
        # 字（防 2 字弱标识误配）；要求唯一命中，多候选歧义
        # （如"平安"同时包含于"中国平安"与"平安银行"）时交给 L2 仲裁
        l1_hits = [
            n for n, nc in self._normalized
            if nc == norm or (min(len(nc), len(norm)) >= _CONTAINMENT_MIN
                              and (nc in norm or norm in nc))
        ]
        if len(l1_hits) == 1:
            return CompanyMatch(l1_hits[0], "L1-normalized", 1.0)
        # L2 相似度兜底：对所有候选（含 L1 歧义候选）算编辑相似度，
        # 唯一最高分且分差达标才命中；库中仅一家时只需过阈值
        scored = sorted(
            ((difflib.SequenceMatcher(None, norm, nc).ratio(), n)
             for n, nc in self._normalized),
            reverse=True,
        )
        top_score, top_name = scored[0]
        runner_score = scored[1][0] if len(scored) > 1 else 0.0
        if top_score >= _SIMILARITY_THRESHOLD and top_score - runner_score >= _SIMILARITY_GAP:
            return CompanyMatch(top_name, "L2-similarity", round(top_score, 4))
        return None


# 空索引：documents_dir 不存在或无分块文件时使用，任何输入都失配
_EMPTY_INDEX = _CompanyIndex([])

# 模块级缓存：documents_dir -> (指纹, 索引)。FastAPI 多线程共享，重建加锁。
# 指纹 = json 文件数 + 最新 mtime + 总大小：上传/删除分块文件后自动失效重建，
# 新上传的公司名无需重启即可被匹配到。
_INDEX_CACHE: dict[Path, tuple[tuple, _CompanyIndex]] = {}
_CACHE_LOCK = threading.Lock()


def _dir_fingerprint(documents_dir: Path) -> tuple:
    """轻量指纹：只 stat 不读文件内容，微秒级，用于判断缓存是否失效。"""
    mtimes: list[int] = []
    total_size = 0
    count = 0
    for path in documents_dir.glob("*.json"):
        try:
            stat = path.stat()
        except OSError:
            continue  # glob 与 stat 之间文件被删除的竞态，跳过即可
        mtimes.append(stat.st_mtime_ns)
        total_size += stat.st_size
        count += 1
    return (count, max(mtimes) if mtimes else 0, total_size)


def _build_index(documents_dir: Path) -> _CompanyIndex:
    """全量扫描分块库 JSON，抽取去重后的 metainfo.company_name 列表构建索引。

    与检索层实际匹配字段同源（D3）：match 返回的规范名必然存在于某个
    分块文件的 metainfo.company_name，检索必然可命中。
    """
    names: list[str] = []
    seen: set[str] = set()
    file_map: dict[str, Path] = {}
    for path in sorted(documents_dir.glob("*.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                doc = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            _log.warning("构建公司名索引时跳过无法读取的分块文件: %s (%s)", path.name, e)
            continue
        metainfo = doc.get("metainfo", {}) if isinstance(doc, dict) else {}
        name = metainfo.get("company_name")
        if name and name not in seen:
            name = str(name)
            seen.add(name)
            names.append(name)
            file_map[name] = path
    return _CompanyIndex(names, file_map)


def _get_index(documents_dir) -> _CompanyIndex:
    """取目录索引：命中缓存直接返回，指纹变化时加锁重建（C7）。"""
    documents_dir = Path(documents_dir)
    if not documents_dir.is_dir():
        return _EMPTY_INDEX
    fingerprint = _dir_fingerprint(documents_dir)
    cached = _INDEX_CACHE.get(documents_dir)
    if cached is not None and cached[0] == fingerprint:
        return cached[1]
    with _CACHE_LOCK:
        # 双重检查：等锁期间可能已被其他线程重建，锁内重算指纹再比较，
        # 避免用锁外旧指纹误判失效而重复全量构建
        fingerprint = _dir_fingerprint(documents_dir)
        cached = _INDEX_CACHE.get(documents_dir)
        if cached is not None and cached[0] == fingerprint:
            return cached[1]
        index = _build_index(documents_dir)
        _INDEX_CACHE[documents_dir] = (fingerprint, index)
        return index


def match_company(documents_dir, company_name: str) -> CompanyMatch | None:
    """对外唯一入口：把任意形态的公司名匹配为知识库中的规范公司名。

    参数：
        documents_dir: 分块库目录（Path 或 str），候选集来源；
        company_name: 待匹配的公司名（简称/全称/带后缀/错别字均可）。

    返回：
        CompanyMatch(name, method, score)：name 为知识库 metainfo.company_name
        中的规范名，method 为命中层级（L0-exact/L1-normalized/L2-similarity）；
        None：失配或歧义，由调用方按各自语义处理（友好报错/跳过/部分回答）。

    L1/L2 命中时打 warning 日志留痕（可观测性）：线上若出现错配，
    可从日志回溯"输入名 -> 修正名"的完整轨迹。
    """
    if not company_name or not str(company_name).strip():
        return None
    company_name = str(company_name).strip()
    index = _get_index(documents_dir)
    result = index.match(company_name)
    if result is not None and result.method != "L0-exact":
        _log.warning("[公司名归一化] '%s' -> '%s' (%s, score=%s)",
                     company_name, result.name, result.method, result.score)
    return result


def find_company_document(documents_dir, canonical_name: str) -> Path | None:
    """返回持有该规范公司名 metainfo 的分块文件路径（复用索引缓存，不重复读文件）。

    仅对 match_company 返回的规范名调用（索引与 metainfo 同源，必然有记录）；
    供检索层兜底直接定位文档，避免二次全量 json.load。
    """
    index = _get_index(documents_dir)
    return index.file_map.get(canonical_name)
