# -*- coding: utf-8 -*-
"""工具按需加载 Agent（基于 LangGraph StateGraph 实现，置信度校验与重试内置于图内，接 checkpointer）。

代码模式参考 deer-flow 的 Skills 渐进式披露机制，用 LangGraph 的 StateGraph
替代手写 if-else 编排，使流程成为一张可被 LangGraph 运行时驱动的图。

对应关系：
  RagToolSpec            <- deerflow.skills.types.Skill（frontmatter 元数据 -> RAG 工具定义）
  ToolCatalog.search     <- deerflow.skills.catalog.SkillCatalog.search（select:/+前缀/自由文本，MAX_RESULTS=5）
  build_describe_tool    <- deerflow.skills.describe.build_describe_skill_tool（闭包，按需返回完整定义）
  <tool_index> 系统提示   <- deerflow.skills.describe.get_skill_index_prompt_section（仅注入菜单，不注入Schema）
  _loaded_schemas 清理    <- deerflow.agents.middlewares.skill_context（调用后剔除正文，仅留摘要）
  StateGraph 节点/边      <- LangGraph 图驱动，替代手写线性编排

三步走流程（图节点）：
  select_tool  (Step1 意图识别)：模型仅根据工具菜单选择工具，不加载详细参数；
  load_schema  (Step2 动态加载)：确认工具后从目录加载完整Schema（参数+返回值）并抽取调用参数；
  execute_tool (Step2 执行 + Step3 清理)：执行检索，结束后立即剔除完整Schema，仅保留结果摘要；
  generate     (生成)：上下文中已无完整Schema，仅凭检索结果生成最终答案。

置信度校验与自动重试（条件边回环，retry_loop.enable 开关控制，默认关闭）：
  evaluate     (三维置信度评估)：对 (query, contexts, answer) 打分并记录每轮元数据，
               全程保留 overall 最高的一轮为最佳答案；
  human_gate   (人机 interrupt，retry_loop.human_review 开关，默认关闭)：低置信度且
               重试次数未用尽时 interrupt 等待人工裁决，accept=采纳当前答案结束，
               retry=继续改写重试；
  rewrite_query(查询改写)：基于评估反思改写查询，清空工具调用状态后回到 select_tool
               重新走"选工具->抽参->检索->生成"；
  finalize     (收尾)：把历史最佳答案写回 answer_dict，附 confidence 与 retry_metadata，
               达到最大重试次数仍未达标时标记 forced_exit。

断点续跑与人机中断：图编译时挂共享 SqliteSaver checkpointer（落盘 data/checkpoints.sqlite），
  每个超步自动落 checkpoint；thread_id 取会话 session_id，interrupt 后可用
  Command(resume=...) 从断点继续，进程重启后断点仍可恢复。serde 启用 pickle_fallback
  以支持 state 中的 RagToolSpec（含函数句柄）。CHECKPOINTER_BACKEND=memory 可回退进程内
  InMemorySaver（单元测试/调试用）。
"""
from __future__ import annotations

import json
import re
import secrets
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TypedDict

from json_repair import repair_json
from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt

MAX_RESULTS = 5  # 单次搜索最多返回的候选数，与 deer-flow SkillCatalog 保持一致


# ── State：图的共享状态（线性主链 + 置信度重试回环）──


class AgentState(TypedDict, total=False):
    """LangGraph 图状态。各节点读取/写入此结构，驱动主链与重试回环流转。"""
    question: str            # 当前轮问题（重试回环中会被改写，首轮即原始问题）
    kind: str                # 答案类型：string/number/boolean/names
    history: list | None      # 前序多轮问答记录，generate 节点拼入多轮上下文
    tool_name: str | None    # Step1 选定的工具名
    spec: RagToolSpec | None  # Step2 加载的工具定义（含完整Schema）
    args: dict | None         # Step2 抽取的调用参数
    results: list | None      # Step2 执行的检索结果
    answer_dict: dict | None  # generate 节点产出的最终答案
    tool_trace: list[str]    # 清理后保留的"调用结果摘要"（不含Schema）
    error: str | None         # 节点异常时写入，供下游感知
    # ── 置信度校验与重试回环字段（enable_retry=False 时不参与流转）──
    original_question: str        # 首轮原始问题，改写循环中保持不变
    enable_retry: bool            # 是否启用置信度重试回环（False 时 generate 直出 END）
    max_retries: int              # 最大重试次数（不含首轮，默认 2 即最多 3 轮）
    confidence_threshold: float   # 综合置信度阈值，overall 高于此值即停止
    retry_eval_model: str         # 置信度评估模型
    retry_rewrite_model: str      # 查询改写模型
    human_review: bool            # 低置信度时是否 interrupt 等待人工裁决
    human_accepted: bool          # 人工裁决结果：True=采纳当前答案结束
    attempt: int                  # 已完成的"检索+生成"轮数（从 0 计，evaluate 递增）
    confidence: dict | None       # 最近一轮置信度评估结果（ConfidenceScore.to_dict()）
    retry_metadata: list[dict]    # 每轮元数据：attempt/query/confidence/critique/strategy/rationale
    best_answer_dict: dict | None # 历史 overall 最高轮的答案
    best_confidence: dict | None  # 历史 overall 最高轮的置信度
    best_overall: float           # 历史最高 overall 分
    forced_exit: bool             # 达到最大重试次数仍未达标，强制退出标记


# ── RAG 工具定义：dataclass 保持 frozen，handler 为检索处理函数 ──


@dataclass(frozen=True)
class RagToolSpec:
    """RAG 工具定义：name/brief 相当于 Markdown Skills 的 frontmatter（name/description），
    schema_json 为完整 JSON Schema（parameters=入参，returns=返回值），仅在 Step2 动态加载。"""
    name: str
    brief: str
    schema_json: dict
    handler: object  # 检索处理函数，签名为 (processor, args) -> retrieval_results


# 使 RagToolSpec 在 AgentState 类型注解中可用（前向引用兜底）
AgentState.__annotations__["spec"] = RagToolSpec | None  # type: ignore[typeddict-item]


# ── 工具处理函数：全部复用 QuestionsProcessor 既有检索链路（MinerU 分块库，AGICTO 不受影响）──


def _tool_search_knowledge_base(processor, args: dict) -> list:
    # 知识库检索：按公司名与查询做向量检索（如启用 llm_reranking 则走混合检索）
    return processor._retrieve_for_company(args["company_name"], args["query"])


def _tool_get_financial_data(processor, args: dict) -> list:
    # 财务指标：将指标+年份拼成检索查询，并让数字密集的段落优先参与回答
    query = f"{args['year']}年 {args['metric']}" if args.get("year") else args["metric"]
    results = processor._retrieve_for_company(args["company_name"], query)
    return sorted(results, key=lambda r: any(ch.isdigit() for ch in r["text"]), reverse=True)


def _tool_compare_companies(processor, args: dict) -> list:
    # 多公司比较：逐公司检索后聚合上下文
    aggregated: list = []
    for company in args["companies"]:
        aggregated.extend(processor._retrieve_for_company(company, args["metric"]))
    if not aggregated:
        raise ValueError("compare_companies 未检索到任何上下文")
    return aggregated


def _tool_calculator(processor, args: dict) -> list:
    # 确定性计算：对问题文本中已给出的数字做单位换算/同比/比率，无 LLM 心算。
    # 返回结果 page 为 None（派生数字天然不在任何页面上），但 page 键必须存在——
    # 下游 _validate_page_references 用 result['page'] 直接取键，缺键会 KeyError。
    # text 含完整 formula，为派生数字提供可人工复核的替代性溯源通道。
    # 延迟导入，避免 app -> src 的加载期依赖
    from src.calculator import calculate
    result = calculate(args["op"], args["operands"], args.get("target_unit"))
    text = (f"计算类型：{args['op']}\n"
            f"计算过程：{result['formula']}\n"
            f"计算结果：{result['value']} {result['unit']}")
    return [{"page": None, "text": text, "source": "calculator"}]


def _tool_table_query(processor, args: dict) -> list:
    # 表格确定性查询：按公司扫描分块库表格块（sub_type=='table'），
    # 表名关键词入围 + 可选行关键词过滤。不走向量检索，避免表格拍平文本
    # 被关键词稀释导致的检索失配（实测失效模式：分项数据误判"未披露"）。
    # 空结果返回 [] 不抛错——"表格中确实没有"是证据而非错误，由 generate
    # 自然产出"未披露"，与检索通道的 ValueError 语义有意区分。
    # 延迟导入，避免 app -> src 的加载期依赖
    from src.table_query import query_tables
    return query_tables(
        processor.documents_dir,
        args["company_name"],
        args["table_keyword"],
        args.get("row_filter"),
    )


# ── 工具注册表：Markdown Skills 定义格式映射为 RAG 工具（保持 JSON Schema 结构，内容为 RAG 工具）──

TOOL_REGISTRY = {
    "search_knowledge_base": RagToolSpec(
        name="search_knowledge_base",
        brief="在年报知识库中按公司名与查询做向量检索，返回最相关段落及页码",
        schema_json={
            "name": "search_knowledge_base",
            "parameters": {
                "type": "object",
                "properties": {
                    "company_name": {"type": "string",
                                     "description": "公司名称，原样取自用户问题（简称或全称均可），"
                                                    "不要自行扩写为注册全称，系统会自动归一化匹配"},
                    "query": {"type": "string", "description": "检索查询语句"},
                },
                "required": ["company_name", "query"],
            },
            "returns": {"type": "array", "items": {"type": "object",
                        "properties": {"page": {"type": "integer"}, "text": {"type": "string"}},
                        "description": "检索到的段落（含页码）"}},
        },
        handler=_tool_search_knowledge_base,
    ),
    "get_financial_data": RagToolSpec(
        name="get_financial_data",
        brief="定位公司年报中的精确财务指标数值（营收/利润/资产/负债等），数字密集段落优先；"
              "同一公司内部不同业务/渠道/指标/年份之间的对比题（如'哪个渠道同比增长率更高'）"
              "也使用本工具",
        schema_json={
            "name": "get_financial_data",
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string", "description": "财务指标名称，如 营业收入、总资产"},
                    "company_name": {"type": "string",
                                     "description": "公司名称，原样取自用户问题（简称或全称均可），"
                                                    "不要自行扩写为注册全称，系统会自动归一化匹配"},
                    "year": {"type": "integer", "description": "会计年度，如 2022"},
                },
                "required": ["metric", "company_name"],
            },
            "returns": {"type": "array", "items": {"type": "object",
                        "properties": {"page": {"type": "integer"}, "text": {"type": "string"}},
                        "description": "含目标指标数值的年报段落"}},
        },
        handler=_tool_get_financial_data,
    ),
    "compare_companies": RagToolSpec(
        name="compare_companies",
        brief="对多家公司的同一指标分别检索并聚合上下文，仅限两家及以上不同公司之间的跨公司比较；"
              "问题中只出现一家公司时绝不使用本工具，同一公司内部两个口径/业务/渠道/指标的对比"
              "应使用 get_financial_data",
        schema_json={
            "name": "compare_companies",
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string", "description": "待比较的指标"},
                    "companies": {"type": "array", "items": {"type": "string"},
                                  "description": "待比较的公司名称列表，原样取自用户问题"
                                                 "（简称或全称均可），不要自行扩写为注册全称，"
                                                 "系统会自动归一化匹配"},
                },
                "required": ["metric", "companies"],
            },
            "returns": {"type": "array", "items": {"type": "object",
                        "properties": {"page": {"type": "integer"}, "text": {"type": "string"}},
                        "description": "各公司相关段落聚合结果"}},
        },
        handler=_tool_compare_companies,
    ),
    "calculator": RagToolSpec(
        name="calculator",
        brief="对问题文本中已明确给出的数字做确定性计算（元/万元/亿元单位换算、同比、比率），"
              "返回带完整计算过程的结果；仅当操作数已在问题中给出时使用，"
              "需要先从年报中查找数字的题不适用本工具",
        schema_json={
            "name": "calculator",
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["convert_unit", "yoy", "ratio"],
                           "description": "计算类型：convert_unit=单位换算；yoy=同比；ratio=比率"},
                    "operands": {"type": "array", "items": {"type": "string"},
                                 "description": "字符串数字列表，保留原文单位，如 [\"615.22亿\", \"580.10亿\"]；"
                                                "convert_unit 需 1 个；yoy 需 2 个 [本期, 基期]；"
                                                "ratio 需 2 个 [分子, 分母]"},
                    "target_unit": {"type": "string",
                                    "description": "目标单位，仅 convert_unit 必填：元/万元/亿元"},
                },
                "required": ["op", "operands"],
            },
            "returns": {"type": "array", "items": {"type": "object",
                        "properties": {"page": {"type": "null"}, "text": {"type": "string"}},
                        "description": "计算结果（无页码，text 含完整计算过程）"}},
        },
        handler=_tool_calculator,
    ),
    "table_query": RagToolSpec(
        name="table_query",
        brief="查询指定公司年报中的表格分项明细（按表名关键词定位表格，可选行关键词过滤行），"
              "适用于'营业收入的分地区/分产品构成''前五大客户销售额明细'等直接要表格原始行数据的题；"
              "单一指标的数值查询、含'同比/变化率/占比变化'等需要对比或计算的题、"
              "应使用 get_financial_data；calculator 仅处理操作数已在问题文本里的纯计算题",
        schema_json={
            "name": "table_query",
            "parameters": {
                "type": "object",
                "properties": {
                    "company_name": {"type": "string",
                                     "description": "公司名称，原样取自用户问题（简称或全称均可），"
                                                    "不要自行扩写为注册全称，系统会自动归一化匹配"},
                    "table_keyword": {"type": "string",
                                      "description": "表名关键词，匹配表格标题，如 营业收入、客户"},
                    "row_filter": {"type": "string",
                                   "description": "可选，行关键词，只返回含该词的行，如 国外、直销"},
                },
                "required": ["company_name", "table_keyword"],
            },
            "returns": {"type": "array", "items": {"type": "object",
                        "properties": {"page": {"type": "integer"}, "text": {"type": "string"}},
                        "description": "命中的表格行（含表头与单位信息）"}},
        },
        handler=_tool_table_query,
    ),
}


# ── 工具目录：纯搜索，镜像 deer-flow SkillCatalog.search 的三种查询语法 ──


class ToolCatalog:
    """不可变工具目录，纯搜索无变更（镜像 deer-flow SkillCatalog.search 的三种查询语法）。"""

    def __init__(self, registry: dict[str, RagToolSpec]):
        self.tools = tuple(registry.values())

    @property
    def names(self) -> frozenset[str]:
        # 全部工具名
        return frozenset(t.name for t in self.tools)

    def search(self, query: str) -> list[RagToolSpec]:
        """查询语法（与 deer-flow 一致）：
        "select:a,b" 精确按名选择；"+fin" 要求名称含 fin；"财务 指标" 自由文本匹配名称+简介。
        """
        query = query.strip()
        if not query:
            return []
        if query.startswith("select:"):
            wanted = {n.strip() for n in query[7:].split(",")}
            return [t for t in self.tools if t.name in wanted]
        if query.startswith("+"):
            required = query[1:].split(None, 1)[0].lower()
            return [t for t in self.tools if required in t.name.lower()][:MAX_RESULTS]
        scored = []
        for t in self.tools:
            searchable = f"{t.name} {t.brief}"
            if re.search(query, searchable, re.IGNORECASE):
                # 名称命中得2分，仅简介命中得1分
                scored.append((2 if re.search(query, t.name, re.IGNORECASE) else 1, t))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [t for _, t in scored][:MAX_RESULTS]


def build_describe_tool(catalog: ToolCatalog):
    """镜像 build_describe_skill_tool：闭包持有目录，是 Step2 动态加载的入口，
    被调用时才返回该工具的完整Schema（参数+返回值）。"""
    def describe_tool(name: str) -> RagToolSpec:
        matched = catalog.search(name if name.startswith(("select:", "+")) else f"select:{name}")
        if not matched:
            raise ValueError(f"工具目录中未匹配到: {name}")
        return matched[0]
    return describe_tool


def get_tool_index_prompt_section(catalog: ToolCatalog) -> str:
    """生成仅含工具菜单（名称+简要描述）的系统提示段，镜像 deer-flow <skill_index>。
    此阶段不注入任何工具的详细参数/返回值Schema。
    菜单行由 ToolDefinitionLayer（工具定义层）渲染，保持分层上下文结构。"""
    # 延迟导入，避免 app -> src 的加载期依赖
    from src.context_layers import ToolDefinitionLayer
    # 工具目录映射为工具定义层的输入：{工具名: {description, schema}}
    tool_layer = ToolDefinitionLayer({
        t.name: {"description": t.brief, "schema": t.schema_json} for t in catalog.tools
    })
    menu = tool_layer.render_menu()
    return f"""<tool_system>
你是一个RAG工具路由Agent。以下是可用工具菜单（仅名称与简要描述，不包含详细参数定义）。

**工具发现：**
1. 从 <tool_index> 中选择与用户任务最匹配的一个工具
2. 完整Schema（参数+返回值）将在确认后动态加载，当前无需了解
3. 只输出JSON：{{"tool": "<工具名>"}}
<tool_index>
{menu}
</tool_index>
</tool_system>"""


# ── 图节点：每个节点是一个普通函数，读取/写入 AgentState ──
# 节点内部继续调 processor.openai_processor.send_message（AGICTO 通道），
# 不依赖 BaseChatModel，与既有 MinerU/AGICTO 调用保持兼容。


def _make_nodes(processor, model: str):
    """工厂：绑定 processor 与 model，返回四个节点函数与目录/清理状态容器。

    _loaded_schemas 作为闭包容器承载"已加载完整Schema"，
    execute 节点执行后立即 pop 清理（镜像 skill_context 中间件的剔除语义）。
    """
    catalog = ToolCatalog(TOOL_REGISTRY)
    describe_tool = build_describe_tool(catalog)
    llm = processor.openai_processor
    _loaded_schemas: dict[str, str] = {}
    tool_trace: list[str] = []

    def _chat_json(system_content: str, human_content: str) -> dict:
        # qwen-plus 仅支持 json_object，采用 prompt 约束 + json_repair 解析
        text = llm.send_message(
            model=model, system_content=system_content, human_content=human_content)
        if isinstance(text, dict):
            return text
        return json.loads(repair_json(text, return_objects=True))

    def select_tool(state: AgentState) -> dict:
        """Step1 意图识别：仅根据工具菜单（名称+简要描述）选择工具，不加载详细参数。"""
        question = state["question"]
        system = get_tool_index_prompt_section(catalog)
        data = _chat_json(system, f'用户问题："{question}"')
        return {"tool_name": data.get("tool"), "tool_trace": tool_trace}

    def load_schema(state: AgentState) -> dict:
        """Step2 动态加载：确认工具后，从目录加载该工具的完整Schema（参数+返回值），并抽取调用参数。"""
        tool_name = state.get("tool_name")
        if not tool_name:
            raise ValueError("Step1 未选定工具")
        spec = describe_tool(tool_name)
        _loaded_schemas[spec.name] = json.dumps(spec.schema_json, ensure_ascii=False)
        # 基于完整Schema抽取调用参数（参数约束+返回值说明均来自Schema）
        system = (
            "你是RAG工具参数抽取器。只能基于用户问题抽取参数，不要编造。\n"
            "你的回答必须是JSON，并严格遵循如下Schema（只输出parameters对象）：\n"
            f"```\n{_loaded_schemas[spec.name]}\n```"
        )
        data = _chat_json(system, f'用户问题："{state["question"]}"')
        params = spec.schema_json["parameters"]
        # 兼容 LLM 偶发返回完整工具调用信封的情况（如 {"name": ..., "parameters": {...}}）：
        # 提示词要求"只输出parameters对象"，但部分模型（qwen-plus）有时仍嵌套一层
        # parameters，导致顶层没有任何参数键、必填参数被误判缺失而抛 ValueError（HTTP 500）；
        # 检测到嵌套 parameters 字典时解包取内层，正常平铺格式的原有解析逻辑保持不变
        if isinstance(data, dict) and isinstance(data.get("parameters"), dict):
            data = data["parameters"]
        args = {k: v for k, v in data.items() if k in params["properties"] and v is not None}
        for k, p in params["properties"].items():
            if k not in args and "default" in p:
                args[k] = p["default"]
        missing = [k for k in params.get("required", []) if k not in args]
        if missing:
            raise ValueError(f"工具 {spec.name} 缺少必填参数: {missing}")
        # ── 公司名归一化（并入 load_schema 末尾，不拆独立节点）──
        # LLM 抽参可能把用户所说的简称扩写为注册全称、附加多余后缀或含错别字，
        # 与分块库 metainfo.company_name 做三层匹配（L0 精确/L1 规范化/L2 相似度），
        # 命中则回写修正名并在 tool_trace 记录修正轨迹（可观测）；
        # 单公司失配快速失败（沿用本节点既有的 ValueError 语义，与缺参分支一致），
        # 多公司（compare_companies）采用部分失败语义：跳过失配公司、保留已匹配的。
        # 延迟导入，避免 app -> src 的加载期依赖
        from src.company_matcher import match_company
        if isinstance(args.get("company_name"), str) and args["company_name"].strip():
            matched = match_company(processor.documents_dir, args["company_name"])
            if matched is None:
                raise ValueError(
                    f"未在知识库中找到公司「{args['company_name']}」的年报，请确认公司名称后重试")
            if matched.name != args["company_name"]:
                tool_trace.append(
                    f"company_name 归一化: '{args['company_name']}' -> "
                    f"'{matched.name}' ({matched.method})")
                args["company_name"] = matched.name
        if isinstance(args.get("companies"), list) and args["companies"]:
            matched_names: list[str] = []
            missing_companies: list[str] = []
            for company in args["companies"]:
                if not isinstance(company, str) or not company.strip():
                    continue
                matched = match_company(processor.documents_dir, company)
                if matched is None:
                    missing_companies.append(company)
                elif matched.name not in matched_names:
                    # 去重：归一化后同一家公司的不同写法只保留一个规范名
                    if matched.name != company:
                        tool_trace.append(
                            f"companies 归一化: '{company}' -> "
                            f"'{matched.name}' ({matched.method})")
                    matched_names.append(matched.name)
            if missing_companies:
                # 部分失败语义（D4）：未匹配的公司跳过，已匹配的继续回答；
                # 跳过清单存入私有参数，由 execute_tool 注入合成上下文，
                # 让生成层显式感知"该公司无数据"，避免误导性对比答案
                tool_trace.append(
                    f"compare_companies 部分公司未匹配已跳过: {missing_companies}")
                args["_skipped_companies"] = missing_companies
            if not matched_names:
                raise ValueError(
                    f"未在知识库中找到公司 {missing_companies} 的年报，请确认公司名称后重试")
            args["companies"] = matched_names
        return {"spec": spec, "args": args}

    def execute_tool(state: AgentState) -> dict:
        """Step2 执行 + Step3 上下文清理：执行检索后立即从 _loaded_schemas 剔除完整Schema，
        仅保留"调用结果摘要"进入 tool_trace。"""
        spec = state["spec"]
        args = state["args"]
        results = spec.handler(processor, args)
        # compare_companies 部分失败（D4）：把被跳过的公司注入一条合成上下文，
        # 让生成层显式感知"该公司无数据"，避免产出误导性的"双方对比"答案
        skipped = args.get("_skipped_companies")
        if skipped:
            results = list(results) + [{
                # page 为 None：合成说明不在任何页面上，但 page 键必须存在
                # （下游 _validate_page_references 用 result['page'] 直接取键，缺键会 KeyError）
                "page": None,
                "text": (f"注意：以下公司未在知识库中找到，无数据可供对比："
                         f"{'、'.join(skipped)}。请仅基于已有公司的数据回答，"
                         f"并明确说明该公司数据缺失。"),
                "source": "company_matcher",
            }]
        _loaded_schemas.pop(spec.name, None)  # Step3：从上下文剔除完整Schema
        pages = [r.get("page") for r in results[:10]]
        tool_trace.append(f"{spec.name} args={args} -> {len(results)} 条段落, 页码 {pages}")
        return {"results": results}

    def generate(state: AgentState) -> dict:
        """生成：上下文中已无完整Schema，仅携带工具调用结果（检索段落）生成最终答案。
        history 不为空时透传给 generate_answer_from_contexts，拼入多轮上下文。
        """
        results = state.get("results") or []
        contexts = [r["text"] for r in results]
        args = state.get("args") or {}
        answer_dict = processor.generate_answer_from_contexts(
            state["question"], contexts, state.get("kind", "string"),
            company_name=args.get("company_name"),
            retrieval_results=results,
            history=state.get("history"),
        )
        answer_dict["tool_trace"] = list(tool_trace)  # 仅摘要，不含Schema
        return {"answer_dict": answer_dict}

    def evaluate_answer(state: AgentState) -> dict:
        """三维置信度评估：对 (当前查询, 检索上下文, 答案) 打分。

        每轮记录元数据（attempt/query/confidence/critique/strategy/rationale），
        并维护历史 overall 最高的一轮为最佳答案，供 finalize 收尾采纳。
        评估器内部已对 LLM 失败做启发式降级，不抛异常阻塞主链路。
        """
        # 延迟导入，避免 app -> src 的加载期依赖
        from src.retrieval_evaluator import evaluate as evaluate_confidence
        # 共享重试策略模块：最优保留与元数据结构与库级链路同一份代码
        from src.retry_policy import beats_best_overall, build_round_metadata

        results = state.get("results") or []
        contexts = [r["text"] for r in results]
        answer_dict = state.get("answer_dict") or {}
        eval_model = state.get("retry_eval_model") or "qwen-plus"
        conf = evaluate_confidence(state["question"], contexts, answer_dict, model=eval_model)

        attempt = int(state.get("attempt", 0)) + 1
        print(f"[重试循环] 第 {attempt} 轮置信度: overall={conf.overall:.2f}, "
              f"retrieval={conf.retrieval_confidence:.2f}, "
              f"faithfulness={conf.faithfulness:.2f}, "
              f"completeness={conf.completeness:.2f}")

        rounds = [dict(r) for r in (state.get("retry_metadata") or [])]
        # 单轮元数据结构走共享策略模块（与库级链路 retry_metadata 字段一致），
        # 附带本轮答案的 answer_digest（关键数字集合）供 fidelity 断言比对
        rounds.append(build_round_metadata(attempt, state["question"],
                                           conf.to_dict(), conf.critique,
                                           answer_dict.get("final_answer", "")))
        updates: dict = {
            "attempt": attempt,
            "confidence": conf.to_dict(),
            "retry_metadata": rounds,
        }
        # 保留历史最优答案（overall 最高的一轮），规则走共享策略模块
        if beats_best_overall(conf.overall, state.get("best_overall", -1.0)):
            updates["best_answer_dict"] = dict(answer_dict)
            updates["best_confidence"] = conf.to_dict()
            updates["best_overall"] = conf.overall
        return updates

    def human_gate(state: AgentState) -> dict:
        """人机 interrupt 闸门：低置信度且重试次数未用尽时挂起，等待人工裁决。

        interrupt 会让 invoke 立即返回（state 中带 __interrupt__），图状态已落
        checkpoint；调用方后续用同一 thread_id + Command(resume=...) 恢复执行，
        本节点从头重跑、interrupt 返回裁决值。裁决语义：
          "accept" -> human_accepted=True，路由到 finalize 采纳当前最佳答案结束；
          其他（如 "retry"）-> 路由到 rewrite_query 继续改写重试。

        裁决信息透明化（反盲采纳）：payload 除挂起轮信息外，补充 accept 实际
        采纳对象的同步快照——best_answer（历史最优轮答案文本，截断展示）、
        best_confidence（被采纳轮置信度，与挂起轮 confidence 可能不同）、
        original_question（原始问题，多轮改写后 query 已偏离，供人工对照）。
        evaluate_answer 先于本节点执行且首轮必回填 best_*，故取值有保底。
        """
        # 采纳对象快照：accept 时 finalize 取的正是 best_answer_dict（历史最优轮）；
        # 兜底当前轮 answer_dict 以防 best 未回填的边界情况
        best = state.get("best_answer_dict") or state.get("answer_dict") or {}
        decision = interrupt({
            "type": "low_confidence",
            "attempt": state.get("attempt", 0),
            "query": state["question"],
            "confidence": state.get("confidence") or {},
            "critique": (state.get("confidence") or {}).get("critique", ""),
            # 反盲采纳三字段：采纳对象答案文本（截断）、被采纳轮置信度、原始问题
            "best_answer": (best.get("final_answer", "") or "")[:500],
            "best_confidence": state.get("best_confidence") or {},
            "original_question": state.get("original_question") or "",
            "options": ["accept", "retry"],
        })
        return {"human_accepted": str(decision).strip().lower() == "accept"}

    def rewrite_query_node(state: AgentState) -> dict:
        """查询改写：基于评估反思（critique）改写查询，清空工具调用状态后回到
        select_tool 重新走"选工具 -> 抽参 -> 检索 -> 生成"。

        改写器内部已做相似度防死循环与异常降级（追加限定词），不抛异常。
        """
        # 延迟导入，避免 app -> src 的加载期依赖
        from src.query_rewriter import rewrite_query
        # 共享重试策略模块：改写回填与库级链路同一份代码
        from src.retry_policy import apply_rewrite_to_round

        results = state.get("results") or []
        contexts = [r["text"] for r in results]
        docs_summary = "\n".join(contexts[:3])[:1000] if contexts else ""
        rewrite_model = state.get("retry_rewrite_model") or "qwen-plus"
        rewritten = rewrite_query(
            original_query=state.get("original_question") or state["question"],
            current_query=state["question"],
            critique=(state.get("confidence") or {}).get("critique", ""),
            prev_docs_summary=docs_summary,
            model=rewrite_model,
        )
        print(f"[重试循环] 改写结果: {rewritten.rewritten_query} (策略: {rewritten.rewrite_strategy})")

        # 把改写信息回填到最近一轮元数据（与库级链路 retry_metadata 结构一致）
        rounds = [dict(r) for r in (state.get("retry_metadata") or [])]
        if rounds:
            apply_rewrite_to_round(rounds[-1], rewritten.rewrite_strategy, rewritten.rationale)
        return {
            "question": rewritten.rewritten_query,
            # 清空工具调用状态，强制重新选工具/抽参
            "tool_name": None,
            "spec": None,
            "args": None,
            "results": None,
            "retry_metadata": rounds,
            # 进入新一轮后重置人工裁决标记，保证下一轮 human_gate 仍可挂起
            "human_accepted": False,
        }

    def finalize(state: AgentState) -> dict:
        """收尾：把历史 overall 最高轮的答案写回 answer_dict，附 confidence 与
        retry_metadata（结构与库级链路 _answer_with_retry_loop 输出一致，
        使 SSE retry_* 事件与非流式响应字段无需改动）。

        forced_exit 判定：未达阈值且轮数已用尽、且非人工采纳结束。
        """
        # 延迟导入，避免 app -> src 的加载期依赖
        # 共享重试策略模块：判定规则与输出信封与库级链路同一份代码
        from src.retry_policy import (
            DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_MAX_RETRIES,
            build_retry_metadata_envelope, is_confidence_passed,
            is_forced_exit, is_retry_exhausted,
        )
        answer = dict(state.get("best_answer_dict") or state.get("answer_dict") or {})
        rounds = state.get("retry_metadata") or []
        conf = state.get("confidence") or {}
        passed = is_confidence_passed(
            conf.get("overall", 0.0),
            state.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD))
        exhausted = is_retry_exhausted(
            state.get("attempt", 1), state.get("max_retries", DEFAULT_MAX_RETRIES))
        forced_exit = is_forced_exit(passed, exhausted, state.get("human_accepted", False))
        final_conf = state.get("best_confidence") or conf
        answer["confidence"] = final_conf
        answer["retry_metadata"] = build_retry_metadata_envelope(rounds, forced_exit, final_conf)
        if forced_exit:
            print(f"[重试循环] 已达最大重试次数 {state.get('max_retries', 2)}，采纳历史最优答案")
        return {"answer_dict": answer, "forced_exit": forced_exit}

    return (select_tool, load_schema, execute_tool, generate,
            evaluate_answer, human_gate, rewrite_query_node, finalize)


# ── 条件边路由：线性主链之外的回环决策 ──


def _route_after_generate(state: AgentState) -> str:
    """generate 之后：启用重试回环则进入 evaluate，否则直出 END（行为同四节点线性图）。"""
    return "evaluate" if state.get("enable_retry") else END


def _route_after_evaluate(state: AgentState) -> str:
    """evaluate 之后：达标或轮数用尽 -> finalize；开启人工裁决 -> human_gate；
    否则 -> rewrite_query 改写后回到 select_tool 重试。

    判定规则走共享重试策略模块（src/retry_policy），与库级链路同一份代码。
    """
    # 延迟导入，避免 app -> src 的加载期依赖
    from src.retry_policy import (
        DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_MAX_RETRIES,
        is_confidence_passed, is_retry_exhausted,
    )
    conf = state.get("confidence") or {}
    passed = is_confidence_passed(
        conf.get("overall", 0.0),
        state.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD))
    exhausted = is_retry_exhausted(
        state.get("attempt", 1), state.get("max_retries", DEFAULT_MAX_RETRIES))
    if passed:
        print(f"[重试循环] 置信度 {conf.get('overall', 0.0):.2f} > 阈值 "
              f"{state.get('confidence_threshold', 0.8)}，停止重试")
        return "finalize"
    if exhausted:
        return "finalize"
    if state.get("human_review"):
        return "human_gate"
    return "rewrite_query"


def _route_after_human_gate(state: AgentState) -> str:
    """human_gate 之后：人工采纳 -> finalize；否则 -> rewrite_query 继续重试。"""
    return "finalize" if state.get("human_accepted") else "rewrite_query"


# ── 共享 checkpointer：断点续跑与人机 interrupt 的状态底座 ──
# ToolAgent 每次请求重新构建图，但 checkpointer 为模块级单例，
# checkpoint 按 thread_id（会话 session_id）索引，跨请求/跨图实例存活。
# 默认 SqliteSaver 落盘 data/checkpoints.sqlite，进程重启后断点仍可恢复；
# 通过环境变量 CHECKPOINTER_BACKEND=memory 可回退到进程内 InMemorySaver（单元测试用）。
_SHARED_CHECKPOINTER = None


def get_shared_checkpointer():
    """懒构造模块级共享 checkpointer（默认 SqliteSaver 持久化）。

    serde 启用 pickle_fallback：AgentState 中的 RagToolSpec 是 dataclass 且持有
    函数句柄（handler），默认 msgpack serde 无法序列化，pickle 兜底可完整往返。
    SqliteSaver 把 checkpoint 落盘到 data/checkpoints.sqlite，进程重启后
    human_gate 挂起的会话仍可用 resume_decision 断点续跑；单 api 实例足够，
    多实例部署时升级 PostgresSaver 只需替换此处构造。
    """
    global _SHARED_CHECKPOINTER
    if _SHARED_CHECKPOINTER is None:
        import os
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        backend = os.getenv("CHECKPOINTER_BACKEND", "sqlite")
        if backend == "memory":
            # 进程内 saver：不落盘，单元测试/调试用
            from langgraph.checkpoint.memory import MemorySaver
            _SHARED_CHECKPOINTER = MemorySaver(
                serde=JsonPlusSerializer(pickle_fallback=True))
        else:
            # SQLite 持久化 saver：check_same_thread=False 允许多线程共享连接
            # （FastAPI 工作线程与图执行线程不同），WAL 由 SqliteSaver 内部处理
            import sqlite3
            from pathlib import Path
            from langgraph.checkpoint.sqlite import SqliteSaver

            db_path = Path(__file__).resolve().parent.parent / "data" / "checkpoints.sqlite"
            db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(db_path), check_same_thread=False)
            _SHARED_CHECKPOINTER = SqliteSaver(
                conn, serde=JsonPlusSerializer(pickle_fallback=True))
    return _SHARED_CHECKPOINTER


# ── 人机中断状态防护：专用异常与会话级互斥 ──

class InterruptStateError(Exception):
    """人机中断状态防护错误（挂起/裁决状态不匹配）。

    与业务参数校验的 ValueError 区分开：api 层据此返回 409，
    SSE 层据此透传原文提示，不套“推理失败:”前缀。
    """

class ResumeTokenError(Exception):
    """人机中断裁决 token 校验失败（缺失/不匹配/已被消费）。

    归属校验防护：防止仅凭 session_id 越权裁决他人会话的挂起；
    api 层据此返回 403。
    """

_SESSION_LOCKS: dict[str, threading.Lock] = {}
_SESSION_LOCKS_GUARD = threading.Lock()

# 人机中断一次性裁决 token：session_id -> 挂起时下发的 token。
# 挂起时生成并随 payload 下发；裁决恢复时校验并消费（一次性）。
# 进程内字典（单实例部署，与 sqlite checkpointer 定位一致；多实例部署
# 需迁移到共享存储，同 PostgresSaver 升级路径）。
_RESUME_TOKENS: dict[str, str] = {}
_RESUME_TOKENS_GUARD = threading.Lock()


def _set_resume_token(session_id: str, token: str) -> None:
    """记录会话当前挂起对应的裁决 token。"""
    with _RESUME_TOKENS_GUARD:
        _RESUME_TOKENS[session_id] = token


def _clear_resume_token(session_id: str) -> None:
    """清除会话的裁决 token（裁决完成/挂起放弃时调用）。"""
    with _RESUME_TOKENS_GUARD:
        _RESUME_TOKENS.pop(session_id, None)


def consume_resume_token(session_id: str, token: str | None) -> bool:
    """一次性消费人机中断裁决 token：匹配即删除并返回 True。

    采用 secrets.compare_digest 常量时间比较防时序侧信道；不匹配时
    保留原 token（不因失败尝试误删真 token，合法持有者仍可继续）。
    """
    with _RESUME_TOKENS_GUARD:
        expected = _RESUME_TOKENS.get(session_id)
        if expected and token and secrets.compare_digest(expected, token):
            _RESUME_TOKENS.pop(session_id, None)
            return True
        return False


def _get_session_lock(session_id: str) -> threading.Lock:
    """按 session_id 获取互斥锁：串行化同一会话的图调用（状态检查与 invoke），
    消除 get_state 检查与 graph.invoke 之间被并发请求穿透的竞态窗口。"""
    with _SESSION_LOCKS_GUARD:
        lock = _SESSION_LOCKS.get(session_id)
        if lock is None:
            lock = threading.Lock()
            _SESSION_LOCKS[session_id] = lock
        return lock


def _is_interrupt_stale(snapshot, timeout_seconds: float) -> bool:
    """判断 interrupt 挂起是否已超时（挂起孤儿兜底判定）。

    snapshot.created_at 为 ISO 字符串（UTC 带 +00:00 偏移）；解析失败、缺失
    或 timeout<=0 时一律返回 False（保守策略：时钟异常时不误放活挂起）。
    """
    created_at = getattr(snapshot, "created_at", None)
    if not created_at or timeout_seconds <= 0:
        return False
    try:
        created = datetime.fromisoformat(str(created_at))
        if created.tzinfo is None:
            # naive 时间戳按 UTC 补齐，避免与 aware now 混算抛异常
            created = created.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - created).total_seconds() > timeout_seconds
    except (ValueError, TypeError):
        return False


def build_agent_graph(processor, model: str = "qwen-plus",
                      checkpointer=None) -> CompiledStateGraph:
    """构建 LangGraph StateGraph。

    主链（线性）：select_tool -> load_schema -> execute_tool -> generate。
    重试回环（条件边，enable_retry 时激活）：
        generate -> evaluate -> (达标/轮数用尽) -> finalize -> END
                             -> (human_review)  -> human_gate -> (accept) -> finalize
                                                              -> (retry)  -> rewrite_query
                             -> rewrite_query -> select_tool（改写后重试）
    checkpointer 非 None 时编译进图，每个超步自动落 checkpoint，支持
    interrupt 挂起与 Command(resume=...) 断点续跑。
    """
    (select_tool, load_schema, execute_tool, generate,
     evaluate_answer, human_gate, rewrite_query_node, finalize) = _make_nodes(processor, model)

    graph = StateGraph(AgentState)
    graph.add_node("select_tool", select_tool)
    graph.add_node("load_schema", load_schema)
    graph.add_node("execute_tool", execute_tool)
    graph.add_node("generate", generate)
    graph.add_node("evaluate", evaluate_answer)
    graph.add_node("human_gate", human_gate)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("finalize", finalize)

    # 线性边：意图识别 -> 动态加载 -> 执行+清理 -> 生成
    graph.set_entry_point("select_tool")
    graph.add_edge("select_tool", "load_schema")
    graph.add_edge("load_schema", "execute_tool")
    graph.add_edge("execute_tool", "generate")

    # 条件边：置信度校验与重试回环收进图内（enable_retry=False 时 generate 直出 END）
    graph.add_conditional_edges("generate", _route_after_generate,
                                {"evaluate": "evaluate", END: END})
    graph.add_conditional_edges("evaluate", _route_after_evaluate,
                                {"finalize": "finalize", "human_gate": "human_gate",
                                 "rewrite_query": "rewrite_query"})
    graph.add_conditional_edges("human_gate", _route_after_human_gate,
                                {"finalize": "finalize", "rewrite_query": "rewrite_query"})
    graph.add_edge("rewrite_query", "select_tool")
    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=checkpointer)


# ── 对外入口：保持与 pipeline.answer_with_tools 的调用契约一致 ──


class ToolAgent:
    """按需加载工具的 Agent：封装 LangGraph 图的构建与调用。

    用法（与 pipeline.answer_with_tools 保持兼容）：
        agent = ToolAgent(processor=processor, model="qwen-plus")
        answer_dict, contexts = agent.answer(question, kind)
    """

    def __init__(self, processor, model: str = "qwen-plus", checkpointer=None):
        self.processor = processor
        self.model = model
        # 默认挂模块级共享 checkpointer：支持断点续跑与人机 interrupt；
        # 图实例虽随请求重建，checkpoint 按 thread_id 跨实例存活
        self.checkpointer = checkpointer if checkpointer is not None else get_shared_checkpointer()
        self.graph = build_agent_graph(processor, model=model, checkpointer=self.checkpointer)

    def answer(self, question: str, kind: str = "string",
               history: list[dict] | None = None,
               session_id: str | None = None,
               resume: str | None = None,
               retry_config: dict | None = None) -> tuple[dict, list[str]]:
        """主流程（由 LangGraph 图驱动）：意图识别 -> 动态加载并执行 -> 清理后生成答案，
        启用重试回环时经 evaluate/rewrite 条件边循环，finalize 收尾输出最佳答案。

        history 为前序多轮问答记录，不为空时在 generate 节点拼入多轮上下文，
        使本轮能感知上一轮交互。返回 (answer_dict, contexts)，与原签名一致。

        session_id：作为 checkpointer 的 thread_id，同一会话的 checkpoint 按此索引；
        resume：人机 interrupt 后的人工裁决（"accept"/"retry"），非 None 时忽略
        question，以 Command(resume=...) 从断点恢复执行；
        retry_config：重试回环配置（enable/max_retries/threshold/eval_model/
        rewrite_model/human_review），由调用方从在线配置读取后注入。
        """
        config = {"configurable": {"thread_id": session_id or "default"}}

        # 人机中断状态防护：进入图之前先核对 thread 的挂起状态，堵住两类静默失败：
        #   1) 挂起未裁决时又收到普通请求 -> 图会整链重跑并覆盖旧挂起（裁决上下文丢失）；
        #   2) 无挂起时收到 resume -> 裁决值被静默吞掉并返回旧答案，造成无声失败。
        # 判定依据：真实 interrupt 挂起的快照 interrupts 非空。注意不能用 next 判定——
        # 节点异常半程停摆的 thread 同样 next 非空，普通请求应保留整图重跑自愈行为。
        # 会话级互斥锁串行化"检查 + invoke"，避免并发请求在检查与执行之间穿透防护。
        # 挂起孤儿超时兜底：超过 human_review_timeout_seconds 未裁决的挂起视为放弃
        # ——普通请求放行整图重跑自愈，resume 拒绝提示重新提问。
        retry_cfg = retry_config or {}
        timeout_seconds = float(retry_cfg.get("human_review_timeout_seconds", 1800))
        with _get_session_lock(session_id or "default"):
            snapshot = self.graph.get_state(config)
            pending = bool(snapshot.interrupts) if snapshot is not None else False
            if pending and _is_interrupt_stale(snapshot, timeout_seconds):
                pending = False
                # 挂起已放弃：同步清除裁决 token，防止旧 token 残留误用
                _clear_resume_token(session_id or "default")
                if resume is not None:
                    raise InterruptStateError(
                        "人工裁决挂起已超时自动放弃，原裁决窗口失效，"
                        "请正常提问重新发起"
                    )
            if pending and resume is None:
                raise InterruptStateError(
                    "当前会话存在待人工裁决的挂起，请先携带 resume_decision"
                    "（accept/retry）完成裁决后再继续提问"
                )
            if not pending and resume is not None:
                raise InterruptStateError(
                    "当前会话不存在待裁决的挂起，请勿携带 resume_decision"
                    "（裁决已完成或该会话从未发起）"
                )

            if resume is not None:
                # 断点续跑：从 checkpoint 恢复，human_gate 节点的 interrupt 返回裁决值
                final_state = self.graph.invoke(Command(resume=resume), config=config)
                # 锁内立即清除当前裁决 token：锁的串行化保证此清除发生在任何
                # 并发请求（如恢复后同 session 的新挂起）写入新 token 之前，
                # 避免锁外延迟清除误删并发新挂起刚下发的 token
                _clear_resume_token(session_id or "default")
            else:
                initial_state: AgentState = {
                    "question": question,
                    "kind": kind,
                    "history": history,
                    "tool_name": None,
                    "spec": None,
                    "args": None,
                    "results": None,
                    "answer_dict": None,
                    "tool_trace": [],
                    "error": None,
                    # 重试回环初始状态
                    "original_question": question,
                    "enable_retry": bool(retry_cfg.get("enable", False)),
                    "max_retries": int(retry_cfg.get("max_retries", 2)),
                    "confidence_threshold": float(retry_cfg.get("threshold", 0.8)),
                    "retry_eval_model": retry_cfg.get("eval_model", "qwen-plus"),
                    "retry_rewrite_model": retry_cfg.get("rewrite_model", "qwen-plus"),
                    "human_review": bool(retry_cfg.get("human_review", False)),
                    "human_accepted": False,
                    "attempt": 0,
                    "confidence": None,
                    "retry_metadata": [],
                    "best_answer_dict": None,
                    "best_confidence": None,
                    "best_overall": -1.0,
                    "forced_exit": False,
                }
                final_state = self.graph.invoke(initial_state, config=config)

        # 人机 interrupt 挂起：invoke 提前返回且带 __interrupt__，
        # 上游据此向客户端推送 interrupt 事件，等待携带裁决的 resume 请求。
        # 挂起即生成一次性裁决 token 随 payload 下发（归属校验用，见
        # consume_resume_token）；resume 重试后再次挂起同样走此路径换新 token。
        # resume 的 token 清除已在锁内 invoke 之后完成（见上方锁块）
        interruptions = final_state.get("__interrupt__")
        if interruptions:
            payload = interruptions[0].value
            if not isinstance(payload, dict):
                payload = {"value": payload}
            token = secrets.token_urlsafe(16)
            _set_resume_token(session_id or "default", token)
            payload["resume_token"] = token
            return {
                "interrupted": True,
                "interrupt": payload,
                "final_answer": "",
            }, []

        answer_dict = final_state.get("answer_dict") or {}
        results = final_state.get("results") or []
        contexts = [r["text"] for r in results]
        return answer_dict, contexts
