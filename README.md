# enterprise_rag

**面向上市公司年报（PDF）的深度问答 Agent**：用 LangGraph StateGraph 编排"检索 → 重排 → 生成 → 置信度校验 → 重试"全链路，重点解决上百页年报下的 Token 爆炸与多轮对话退化，答案可溯源到 PDF 页码。

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-开发中-orange)]()

---

## 动机

为什么不直接用现成 RAG 框架硬套：

1. **长文档**：一份年报动辄上百页，全量塞上下文既不现实也不经济，解析、分块、检索每一环都需要针对年报（表格、页码、多公司对比）定制，通用框架的默认管线控制粒度不够。
2. **多轮退化**：朴素 RAG 把全部历史和工具结果原样拼接，30+ 轮长程对话后 Token 爆炸、早期关键信息被稀释，答案质量随轮数下降。
3. **可追溯引用**：财务场景的答案必须能落到"哪份文档、哪一页"，这在工程上要求页码贯穿解析到生成的全链路，而不是事后补引用。
4. **公司名脏数据**：上传时公司名由前端自由文本输入，错别字或"简称/全称"混用一旦写进 `subset.csv` 就永久挂在错误 key 下，检索侧精确匹配直接失配。质量控制必须推到写入时，而不是在查询侧做容错。

## 架构

```mermaid
flowchart TD
    subgraph UP["上传侧：公司名反显确认流（确认前不写 subset、不启动解析、不可被检索）"]
        U0["POST /upload（skip_confirm=false）"] --> U1["company_extractor 抽取候选<br/>规则优先：扉页字段 / 封面全称正则 / 文件名<br/>LLM 仅兜底；只读前 3 页"]
        U1 --> U2["pending_uploads/{upload_id}<br/>PDF + meta.json（候选 / full_name / stock_code）"]
        U2 --> U3["前端候选卡片<br/>用户选定候选或手输修正"]
        U3 --> U4["POST /upload/confirm<br/>company_matcher 歧义校验<br/>与已有公司相似 → 409 + conflict_with → force 关联"]
        U4 --> U5["写 subset.csv（含 full_name）<br/>提交 Celery 任务"]
    end

    subgraph OFF["离线：解析与入库（Celery worker 异步）"]
        A["MinerU 多模态解析<br/>Markdown + content_list，保留页码与表格"] --> C["表格感知分块<br/>表格块 sub_type=table"]
        C --> D["FAISS 向量索引 + BM25 关键词索引"]
    end

    U5 --> A
    BEAT["Celery beat：每小时清理超期 pending（默认 24h）<br/>未部署 beat 时由 /upload 与 /upload/confirm 惰性清理兜底"] -.-> U2

    CHAT["POST /chat<br/>读取会话历史，L2 LLM 增量摘要 + 会话事实（开关）"]

    subgraph LG["在线：LangGraph StateGraph（/chat 服务链路，置信度校验与重试内置于条件边）"]
        F["select_tool<br/>意图识别：仅见工具菜单"] --> G["load_schema<br/>按需加载命中工具完整 Schema<br/>公司名三层归一化：L0 精确 / L1 规范化 / L2 相似度"]
        G --> H["execute_tool<br/>search_knowledge_base / get_financial_data<br/>compare_companies / calculator / table_query"]
        H --> I["generate<br/>L1 工具结果裁剪（开关）<br/>结构化生成 + 页码校验"]
        I -- "retry_loop.enable=false（默认）" --> OUT
        I -- "retry_loop.enable=true" --> J["evaluate<br/>三维置信度：retrieval / faithfulness / completeness<br/>加权 overall，保留历史最优"]
        J -- "overall 大于阈值 0.8" --> L["finalize<br/>采纳历史最优答案<br/>附 confidence + retry_metadata"]
        J -- "未达标且轮数未用尽" --> K["rewrite_query<br/>按 critique 改写查询<br/>expand / refine / decompose / rephrase"]
        J -- "未达标且开启 human_review" --> M{"human_gate<br/>interrupt 挂起等人工裁决"}
        M -- "accept" --> L
        M -- "retry" --> K
        J -- "轮数用尽（forced_exit）" --> L
        K --> F
        L --> OUT
    end

    CP[("共享 SqliteSaver checkpointer<br/>thread_id = session_id，每超步落 checkpoint（data/checkpoints.sqlite）<br/>interrupt 挂起后携带 resume_decision 断点续跑，进程重启后断点仍可恢复<br/>CHECKPOINTER_BACKEND=memory 可回退 InMemorySaver（调试用）")] -.-> LG

    CHAT --> F
    OUT["输出：结构化答案 + 页码引用（重试开启时附 confidence + retry_metadata）"]
    D -. "索引共享（volume 挂载）" .-> H

    subgraph LIB["库级链路：Pipeline._answer_with_retry_loop（与图内回环共享 src/retry_policy）"]
        R0["retrieve 检索"] --> R1["generate 生成"]
        R1 --> R2{"evaluate：三维置信度评估"}
        R2 -- "overall 大于阈值 0.8" --> R3["输出：采纳历史最优答案"]
        R2 -- "未达标且轮数未用尽" --> R4["rewrite_query：改写查询重试"]
        R4 --> R0
        R2 -- "轮数用尽（forced_exit）" --> R3
    end

    EV["评测体系 scripts/eval<br/>suite：L1 工具 / L2 轨迹 / L3 端到端 / L4 线上<br/>common：数据集 / 判分器 / runner / envelope 报告"] -. "component_parity 用确定性桩断言两链路等价" .-> LIB
    EV -. "L3/L4 走真实 /chat 服务链路" .-> CHAT
```

图中 StateGraph 的节点与 [app/agent.py](app/agent.py) 一一对应：主链 `select_tool → load_schema → execute_tool → generate` 线性流转；`load_schema` 末尾并入公司名三层归一化（命中即回写规范名并在 `tool_trace` 记录修正轨迹，单公司失配快速失败、`compare_companies` 走部分失败语义并把缺失公司注入合成上下文）。置信度校验与自动重试用条件边收进图内——`retry_loop.enable` 开启时，`generate` 后进入 `evaluate` 做三维置信度评估，`overall` 超过阈值 0.8 即停止；未达标则经 `rewrite_query` 基于评估反思（critique）改写查询并回到 `select_tool` 重跑，全程保留置信度最高的一轮，由 `finalize` 收尾输出；超过最大重试次数（默认 2）强制退出并标记 `forced_exit`。`retry_loop.human_review` 开启时，低置信度且轮数未用尽会先经 `human_gate` 节点 `interrupt` 挂起，等待人工裁决（`accept` 采纳当前最优答案 / `retry` 继续改写重试）。图编译挂共享 SqliteSaver checkpointer（落盘 `data/checkpoints.sqlite`）：每个超步自动落 checkpoint，`thread_id` 取 `session_id`，挂起后客户端携带 `resume_decision` 重新请求 `/chat` 即可断点续跑，进程重启后断点仍可恢复；环境变量 `CHECKPOINTER_BACKEND=memory` 可回退进程内 InMemorySaver（调试用）。

库级链路 `Pipeline._answer_with_retry_loop` 不再承担服务流量，只用于评测：与图内回环共享 [src/retry_policy.py](src/retry_policy.py) 的达标判定、轮数用尽判定、最优保留、单轮元数据与输出信封结构，"两链路行为统一"由代码保证而非人工同步约定；[scripts/eval/component_parity.py](scripts/eval/component_parity.py) 用确定性桩对两通道做等价断言。历史批量评测脚本已归档到 `scripts/eval/legacy/`（只读保留）。

离线链路由 Celery + Redis 异步执行：确认入库后立即返回 `task_id`，解析与入库进度可查询。Redis 同时承担 embedding 缓存、API 限流和 Celery broker 三个角色。

## 快速开始

前置要求：Docker 与 Docker Compose。

```bash
# 1. 克隆并配置密钥（env 为模板文件）
git clone https://github.com/uxioaln/enterprise_rag.git
cd enterprise_rag
cp env .env

# 2. 编辑 .env，填入 AGICTO_API_KEY（唯一必填项），然后一键启动
docker compose up -d --build
```

`.env` 关键内容：

```dotenv
# 必填：AGICTO 平台（OpenAI 兼容接口 https://api.agicto.cn/v1）API Key
# embedding（text-embedding-v4）/ LLM（qwen3.8-max）/ LLM 重排均走此平台
AGICTO_API_KEY=sk-your-key-here

# 可选：CORS 允许来源，逗号分隔；默认放行 localhost:3000/5173/8080
# ALLOWED_ORIGINS=https://your-frontend.example.com

# 可选：会话存储后端，sqlite（默认，持久化）/ memory（开发测试）
# STORAGE_BACKEND=sqlite
```

注意：api 容器启动时需加载 FAISS 索引，健康检查宽限期为 120s，首次启动请耐心等待 `docker compose ps` 变为 healthy。启动后直接打开 <http://localhost:8000> 即可使用前端页面（上传确认卡片 + 问答 + 会话管理）。

```bash
# 3. 上传年报 PDF（确认流：返回候选公司名，暂不入库）
curl -X POST http://localhost:8000/upload \
  -F "file=@./兴业银行2024年报.pdf" \
  -F "skip_confirm=false"
# → {"upload_id":"...","file_name":"...","status":"pending_confirmation",
#    "candidates":[{"company_name":"兴业银行","score":0.9,"source":"cover_regex"}],
#    "full_name":"兴业银行股份有限公司","short_name":"兴业银行","stock_code":"601166"}

# 4. 确认公司名后入库（立即返回 task_id）
curl -X POST http://localhost:8000/upload/confirm \
  -H "Content-Type: application/json" \
  -d '{"upload_id":"...","company_name":"兴业银行"}'
# → {"task_id":"...","status":"pending","company_name":"兴业银行","file_name":"...","sha1":"..."}
# 手输名与已有公司相似时返回 409 并携带 detail.conflict_with，确认关联后带 "force": true 重发

# 5. 查询入库进度
curl http://localhost:8000/tasks/<task_id>
# → {"task_id":"...","status":"success","detail":{...}}

# 6. 问答（stream=false 返回标准 JSON，默认为 SSE 流式）
curl -X POST "http://localhost:8000/chat?stream=false" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "demo-001",
    "question": "\"兴业银行\" 2024 年的不良贷款率是多少？"
  }'
```

兼容旧调用：`POST /upload` 默认 `skip_confirm=true`，此时 `company_name` 必填，行为与改造前完全一致（受理即登记 `subset.csv` 并提交 Celery 任务）。

响应节选（完整字段见 `/docs` Swagger）：

```json
{
  "answer": "……",
  "step_by_step_analysis": "……",
  "relevant_pages": [57],
  "references": ["……可溯源至 PDF 页码……"],
  "confidence": {"overall": 0.86, "retrieval_confidence": 0.90, "faithfulness": 0.85, "completeness": 0.80},
  "elapsed_seconds": 12.4
}
```

## 核心设计

### 1. 渐进式披露（工具 Schema 按需加载）

- **问题**：多个检索工具的完整 Schema 常驻 system prompt，Token 开销随工具数线性增长。
- **做法**：LangGraph 图先做意图识别（`select_tool`），只加载命中工具的 Schema，执行完毕即从上下文清除，再进入生成节点。当前工具集为 `search_knowledge_base` / `get_financial_data` / `compare_companies` / `calculator` / `table_query`。
- **收益**：上下文中同一时刻最多只有一套工具定义，工具数量不再侵蚀生成预算。

### 2. 两级上下文压缩

- **问题**：30+ 轮长程对话下，工具结果全文与全部历史拼接导致 Token 爆炸、信息稀释。
- **做法**：L1 按问题关键词对检索片段逐句打分（命中关键词每词 +1 分、年份每年 +2 分、数字句 +1 分、含公司名句强制入选），保留命中句及上下文窗口（上限 800 字，纯规则实现、不调 LLM），完整原文落盘备审计；L2 默认启用 LLM 增量摘要——每轮把「已持久化滚动摘要 + 新增轮次」交给 LLM 融合为更新后摘要，状态（summary + covered_rounds）持久化在 `sessions.metadata`，稳态每轮最多 1 次短调用，LLM 失败自动降级到规则版 `L2HistoryCompressor` 或沿用旧摘要，超过 `l2_max_rounds`（默认 4）后早期轮次折叠为一条摘要、仅保留最近 N 轮原文；配套 Mem0 式会话事实表（`session_facts`：ADD/UPDATE/DELETE/NOOP 四操作、版本化更新、异步抽取），跨越早期对话的关键数字通过 facts 注入而非历史全量保留，防止长程数字漂移。
- **收益**：30 轮长程对话 + 10 次数字一致性探针验证（产物 `data/eval/session_facts_stability_l2_30r.md`）：L2 摘要第 6 轮首次触发并滚动增长覆盖 1 → 35 轮（第 12 轮达 600 字上限后稳定滚动，LLM 增量更新而非重算），会话事实从 3 条累积至 46 条且多次 UPDATE（第 5/22/35/40 轮共改 17 条），数字探针 10/10 全部命中（关键数字 61522204989.35 跨越 37 轮零漂移），Token 累计节省 8.58%（24320 / 283366）、末轮节省 6.59%（612 / 9292），40 次 HTTP 调用 0 失败、平均 69.2 秒/轮。

### 3. 三维置信度验证 + 自动重试

- **问题**：检索质量差时强行生成，幻觉风险高，用户也无法判断答案可信度。
- **做法**：评估、改写、裁决均为 StateGraph 图内节点与条件边。每轮生成后由评估模型从检索质量、忠实度、完整度三个维度打分并加权为 overall，低于阈值自动改写查询重试，全程保留历史最优答案；`retry_loop.human_review` 开启时低置信度先 `interrupt` 挂起等人工裁决（SSE 推送 `interrupt` 事件，客户端携带 `resume_decision=accept/retry` 重新请求即断点续跑），图状态由共享 checkpointer 按 `session_id` 持久化。判定规则与元数据结构收敛在 [src/retry_policy.py](src/retry_policy.py)，服务链路与库级链路共用同一份代码。
- **收益**：每个答案自带可解释的置信度字段与逐轮重试轨迹；服务链路 44 题实测幻觉率 0%（口径见"评测结果"）。
- **证据（两链路行为等价）**：图内评估通道与库级评估通道用确定性桩做组件等价断言（评估/改写调用序列、逐轮元数据、输出信封、双通道 best-answer fidelity 共 23 项）100% 通过（脚本 [scripts/eval/component_parity.py](scripts/eval/component_parity.py)）。
- **证据（服务链路端到端 44 题）**：`/chat` 臂（真实 StateGraph 链路）实测：幻觉率 0%（规则初判 4 例经人工复核改判，均为单位换算 / PDF 表格数字空格分隔等溯源字面盲区，非编造）、误拒答 4 题 ≤ 库级臂 4 题、best-answer fidelity 100%（最终答案关键数字集合与最优轮 answer_digest 全量一致）、旧误拒答 badcase 题 42 转为正常作答、calculator 派生数字 5 题复算一致（产物 `data/eval/agent_e2e_report.json` 与复核明细 `data/eval/agent_e2e_review.md`）。

### 4. 上传侧公司名反显确认

- **问题**：公司名由前端自由文本输入，错别字或简称/全称混用写入 `subset.csv` 后永久污染 key，查询侧再怎么做容错都是事后补救。
- **做法**：`POST /upload` 增加 `skip_confirm` 开关（默认 `true` 保持旧行为）。确认流下先落 `data/stock_data/pending_uploads/{upload_id}/`（PDF + `meta.json`，文件系统即状态机），同步调用 [src/company_extractor.py](src/company_extractor.py) 抽取候选——规则优先（扉页"公司简称/公司全称/证券代码"成对字段 → 封面全称正则 → 文件名模式），LLM 仅在规则零候选或多候选分差过低时兜底一次，只读前 3 页；扫描件（首页无文本层）降级为文件名规则，零候选时由前端提示手输。`POST /upload/confirm` 用 [src/company_matcher.py](src/company_matcher.py) 做歧义校验：手输名与已有公司相似时返回 409 并携带 `conflict_with`，用户确认后带 `force=true` 关联已有规范名，防止同一公司分裂为两个 key；`full_name` 以服务端抽取的扉页全称为准，客户端传值仅在服务端抽取为空且符合规范全称后缀时才采信。确认前不写 `subset.csv`、不启动解析、不可被检索；入库失败会回滚 `subset.csv` 新增行并把 PDF 移回 pending。超期未确认上传（默认 24h）由 Celery beat 每小时清理，未部署 beat 时由两个接口惰性清理兜底。
- **收益**：脏公司名在写入前被拦截，同一公司不再因写法不同被登记成多个 key；存量数据用 [scripts/backfill_full_names.py](scripts/backfill_full_names.py) 回填 `full_name` 列（支持 dry-run，失败转人工）。

### 5. 公司名三层归一化匹配

- **问题**：LLM 抽参会把用户说的简称扩写成注册全称或附加多余后缀，检索层按 `metainfo.company_name` 精确匹配直接报 "No report found"。
- **做法**：[src/company_matcher.py](src/company_matcher.py) 提供单一职责的匹配模块，Agent 抽参层（`load_schema` 末尾）与检索层（精确匹配失配后的兜底）复用同一份规则：L0 精确（hash O(1)，行为与改造前一致）→ L1 规范化（全半角统一、去空白、去括号别名、剥离保守企业后缀后双向包含，要求唯一命中）→ L2 相似度（`difflib` 打分，要求唯一最高分且与次高分有分差，否则放弃匹配）。候选集来自分块库 `metainfo.company_name`，与检索层实际匹配字段同源，进程内缓存 + 指纹失效重建。
- **收益**：简称/全称/错别字都能落到同一个规范名；歧义时宁缺勿错，不会错配到别的公司。

### 6. 确定性工具：calculator / table_query

- **问题**：单位换算、同比、比率这类题让 LLM 心算容易出错且无法复核；表格分项数据（如"营业收入的分地区构成"）在向量化后被拍平，关键词被稀释，检索常误判"未披露"。
- **做法**：`calculator`（[src/calculator.py](src/calculator.py)）对问题文本中已给出的数字做确定性计算（`convert_unit` / `yoy` / `ratio`），无 LLM、无 IO，返回带完整 `formula` 的结果供人工复核；`table_query`（[src/table_query.py](src/table_query.py)）直接扫描分块库表格块（`sub_type == "table"`），按表名关键词入围整表、可选行关键词过滤，返回带页码的原始表格行，不走向量检索、不改 embedding 文本。空结果返回空列表而非抛错——"表格中确实没有"是合法结论，由生成层自然产出"未披露"。
- **收益**：派生数字可复算（评测集中 5 题与 `src.calculator` 独立复算一致），表格分项题不再因检索失配而误拒答。

## 评测结果

| 指标 | 口径 | 基线 | 本方案 |
|---|---|---|---|
| 累计 Token | 30 轮长程对话，服务端 `prompt_tokens` | 283366 | 259046（-8.58%） |
| Top-5 召回率 | 27 题金标准页码 | 单路向量 44.4% | 向量候选 + LLM 重排 74.1% |
| 幻觉率 | 库级链路 30 题，规则判定 | 重试关 0% | 重试开 0% |
| 幻觉率 | 服务链路 44 题，判定分母 22 题 | — | 0% |
| 误拒答数 | 服务链路 44 题 | 库级 on 臂 4 题 | chat 臂 4 题（≤ 基线） |

**服务链路端到端验证（产物 `data/eval/agent_e2e_report.json` 与复核明细 `data/eval/agent_e2e_review.md`）**：44 题评测集全量走 `/chat` 真实服务链路（真实 LLM + 真实检索 + StateGraph 图编排，重试回环开启）：

| 门禁 | 结果 | 说明 |
|---|---|---|
| 幻觉率 | 0%（判定分母 22 题） | 规则初判 4 例经人工复核改判为有据（单位换算 / PDF 表格数字空格分隔等溯源字面盲区，非编造），改判记录见 `data/eval/hallucination_overrides.json` |
| 误拒答数 | 4 题 ≤ 库级臂 4 题 | chat [4,15,24,36] vs 库级 on 臂 [3,7,18,28] |
| best-answer fidelity | 100% | 最终答案关键数字集合 == 最优轮 answer_digest 全量一致 |
| 旧误拒答 badcase（题 42） | 转为正常作答 | 数字可溯源 |
| calculator 派生数字（题 37-41） | 5 题复算一致 | 与 `src.calculator` 独立复算比对 |

方向性归因（vs 库级 on 臂 30 题可比基线）：一致 23 / 更优 4 / 更差 3（检索随机性差异）/ 无基线 14（题 31-44 尾段库级未覆盖）。配套 human_gate 断点续跑确定性评测 P1/P2 全绿（产物 `data/eval/human_gate_report.json`）。

**四层 suite 最近一次全量运行（run_id `20261207T1206_resume`，产物 `data/eval/reports_v2/latest/dashboard.md`）**：l3_recall（hybrid hit@5 = 20/27）与 l3_stability（探针 4/4 一致）通过；已知红项如下，均为待改进项而非结论性指标：

- `l3_e2e` 硬门禁未过：题 42 仍误拒答、题 37-41 calculator 复算不一致（该 run 早于 calculator 工具接入，与上表 agent_e2e 报告口径不同）；关键题 pass^k 不稳定（题 4: 2/5、题 15: 0/5、题 24: 3/5）。
- `l2_trajectory` 软门禁未过：forced_exit 率 30.4%（17/56 题重试用尽仍未达置信度阈值），重复检索率 0%。
- `l4_online` 硬门禁未过：44 题中 5 题 HTTP 层失败（网络/服务异常，非质量口径）；成功题 P50 延迟 59.1s、P95 114.5s、平均每题 input 5115.7 token / completion 599.8 token / 3 次 LLM 调用。

**RAGAS 回归（产物 `data/eval/benchmark_report.json`）**：L1/L2 压缩关闭（baseline）vs 开启（optimized），30 题、每题独立会话、双臂逐题交错执行、判官 gpt-4o-mini（temperature=0，每指标 3 轮取均值）：

| 指标 | baseline（L1/L2 关） | optimized（L1/L2 开） | 变化（optimized - baseline） | 配对差值95%CI | 统计显著 |
|---|---|---|---|---|---|
| faithfulness | 0.6331 | 0.6663 | +0.0332 | [-0.061, +0.123] | 否 |
| answer_relevancy | 0.7448 | 0.7463 | +0.0015 | [-0.034, +0.039] | 否 |
| context_precision | 0.8355 | 0.8214 | -0.0141 | [-0.031, +0.025] | 否 |
| context_recall | 0.78 | 0.8194 | +0.0394 | [-0.009, +0.046] | 否 |
| 平均每题 input_tokens（服务端） | 4914.6 | 4400.5 | -10.5% | — | — |
| 平均每题 final_prompt_tokens（本地估算） | 3613.4 | 3288.0 | -9.0% | — | — |

注意：30 题、3 轮均值场景下 L1/L2 压缩的四项 RAGAS 指标变化均不显著（95% CI 含 0），faithfulness 与 context_recall 反而小幅上升；主表 -8.58% 的 Token 节省率来自 30 轮长程对话累计口径（基线 = 历史全量 + 当前问题，本方案 = L2 摘要替代早期历史 + facts 注入），与 RAGAS 回归的"每题独立会话、单次请求"口径不同，不可直接比较。异常数据（低分题、指标退化题、误拒答题）明细见报告的"异常数据明细"章节，供逐题分析用。

**30 轮长程对话验证（产物 `data/eval/session_facts_stability_l2_30r.md`）**：同一真实会话连续提问 30 轮 + 10 次数字一致性探针（每隔 3 轮重述早期问题，核对答案关键数字是否漂移），L2 LLM 增量摘要与会话事实（session_facts）均开启，40 次 HTTP 调用全部成功、0 超时：

- **L2 增量摘要真实触发并滚动增长**：第 6 轮首次落摘要，随对话推进覆盖轮数 1 → 35 轮，摘要长度 53 → 600 字（在第 12 轮达到 600 字上限后稳定滚动，LLM 增量更新而非重算），验证了"早期历史合并为摘要、仅保留最近原文"的设计在真实服务链路生效。
- **会话事实持续累积与演变**：active 事实从第 1 轮的 3 条增长至末轮 46 条，且多次观测到 UPDATE 操作（如第 5 轮 改 2 条、第 22 轮 改 3 条、第 35 轮 改 7 条、第 40 轮 改 5 条），即用户追问引发事实修正时走版本化更新而非重复新增。
- **数字一致性探针 10/10 全部命中**：第 3 轮答案中的关键数字（现金流量净额 61522204989.35）在第 4/8/12/16/20/24/28/32/36/40 轮被重述提问时仍原样答出，跨越 37 轮长程对话后关键数字零漂移——这是 facts 注入防止长程数字漂移的直接证据。
- **Token 节省（长程场景核心收益）**：基线 = 固定基础开销（system + 检索 + 推理框架，5066 token）+ 历史全量 token + 当前问题 token（不做 L2 压缩、不注入 facts 的朴素 RAG 口径）；真实 = 服务端 done 事件返回的 `prompt_tokens`（含 L2 摘要替代早期历史 + facts 注入）。30 数据轮 + 10 探针轮共 40 次调用：
  - 累计节省 **24320 token / 283366 基线**（节省率 **8.58%**）
  - 末轮节省 **612 token / 9292 基线**（节省率 6.59%）
  - 节省率随轮数增长趋势：早期 5-10%（L2 摘要尚未落库前），中后期稳定 6-8%（L2 滚动后摘要长度抵消部分历史全量收益，但持续正向）。
- **稳定性**：本轮 40 次调用 0 失败、平均 69.2 秒/轮（min 50.6 / max 82.3）、总耗时 46.1 分钟。注：前期在模型供应商波动时段的试跑曾出现 24/40 超时，重跑后 0 超时，上游稳定性对本类长程验证影响显著。

**口径说明**：

- **Token**：基线为不做任何压缩的朴素 RAG，场景为 30+ 轮长程对话，服务端 `prompt_tokens` 口径。
- **召回率**：`data/eval/gold_pages.json` 标注金标准页码的 27 题，Top-10 候选内命中即算；对比对象为单路向量检索与"向量候选 + LLM 重排"（产物 `data/eval/recall_report.json`、`data/eval/reports_v2/latest/l3_recall.json`）。默认配置为单路向量（`use_bm25_db=false`、`llm_reranking=false`），混合检索与重排需在 `config.json` 开启。
- **幻觉率**：确定性规则判定（答案关键数字能否在检索上下文/金标准中溯源，含单位倍率），规则初判有争议的题经人工复核改判并写入 `data/eval/hallucination_overrides.json`；拒答（漏答）不计幻觉，`needs_review` 不计入分母。
- **评测集**：`data/eval/eval_dataset.json` 共 44 题，覆盖比亚迪 / 贵州茅台 / 宁德时代 / 中芯国际 / 招商银行 2025 年报，每题含 `validator` / `risk_level` / `must_mention` / `scenario` / `repeat_k` 标注。

## 评测使用指南（新手入口）

评测体系按"四层指标分层"组织，一键入口是 [scripts/eval/suite/run_suite.py](scripts/eval/suite/run_suite.py)：

| 层 | suite | 测什么 | 怎么测 |
|---|---|---|---|
| L1 工具层 | `l1_tool` | `select_tool` 意图识别的工具选择准确率 | 只给工具菜单，LLM 选工具，多数票判定 |
| L2 轨迹层 | `l2_trajectory` | 平均重试轮次 / forced_exit 率 / 重复检索率 | 消费 L3 的 `retry_metadata.rounds`，零 LLM 成本 |
| L3 端到端 | `l3_e2e` / `l3_recall` / `l3_stability` | 幻觉率 / 误拒答 / fidelity / pass^k；Top-k 召回；长程数字一致性 | 真实链路 + 确定性判分器（数字溯源含单位倍率） |
| L4 线上 | `l4_online` | 延迟 P50/P95、每题 token 成本 | 拉起本地服务逐题调 `/chat`，解析服务日志 token |

### 一键跑

```bash
# 前置：已按"快速开始"建库；安装依赖时注意 faiss-cpu 1.9.x 需要 numpy<2（numpy 2.x 会报 _ARRAY_API not found）
pip install "numpy<2"

# 冒烟（各 suite 小样本快跑，先确认链路全绿）
python scripts/eval/suite/run_suite.py --smoke

# 全量（44 题，含题 4/15/24 各重跑 5 次的 pass^k；会产生真实 API 费用）
python scripts/eval/suite/run_suite.py

# 只跑某一层 / 限量采样 / 打标签
python scripts/eval/suite/run_suite.py --layer L3
python scripts/eval/suite/run_suite.py --limit 10 --label regression

# 对比两次 run（改代码前后各跑一次，看指标 diff 与门禁红绿变化）
python scripts/eval/suite/run_suite.py --compare 20261206T1000_full 20261207T1400_full
```

单个 suite 也可独立跑（如只测端到端）：`python scripts/eval/suite/l3_e2e.py`（支持 `--limit` / `--ids` / `--force-repeat` 等参数，详见各脚本头部说明）。L3 端到端默认用 `KB_RETRY_LOOP__ENABLE=true` 覆盖配置打开重试回环。

### 报告在哪、怎么看

```text
data/eval/reports_v2/
├── runs/<run_id>/          # 每次运行一个目录：各 suite 的 envelope JSON + dashboard.md
├── latest/                 # 最新一次 run 的拷贝（稳定查看路径，直接打开这里就行）
└── compares/               # --compare 产出的跨版本对比（compare.md / compare.json）
```

- **人读路径**：先看 `latest/dashboard.md`（本次总览：各 suite 门禁红绿 + 关键指标），改代码后跑 `--compare` 看 `compares/compare.md`（指标 diff、绿→红门禁退化高亮、按 scenario 切片定位"哪类任务退化"）。
- **AI 读路径**：envelope 与 compare 均为结构化 JSON（schema v2.0，含 meta 记录 git_rev / 模型 / 分母口径，跨版本环境不一致会显式告警）；对话中直接说"看最新一次评测"或"对比 run X 和 Y"即可由 AI 读 JSON 完成分析。
- **门禁语义**：硬门禁（gates 中 `hard=true`）任一失败即该 suite 失败，退出码非 0；`passed=null` 表示"不适用"（如冒烟样本不足挂起），不算失败。

### 评测集与判分器

- 数据集 `data/eval/eval_dataset.json`：44 题，每题含 `validator`（判分器名）/ `risk_level` / `must_mention`（必需要点）/ `scenario`（切片字段）/ `repeat_k`（pass^k 重跑次数）标注。
- 判分器注册表在 [scripts/eval/common/judges.py](scripts/eval/common/judges.py)：确定性检查优先（数字溯源 / 复算 / 误拒答正则 / 必需要点），LLM 判官与人工改判作为链尾可插拔层。
- 人工改判：规则初判有争议的题写进 `data/eval/hallucination_overrides.json`（`{"id", "arm", "verdict", "note"}` 格式，`arm` 填 `chat`），下次评测自动生效，优先级高于规则初判。
- pass^k：题 4/15/24 标注 `repeat_k: 5`，同题重跑 5 次出 `pass_rate`，用于区分"稳定退化"与"随机波动"（冒烟用 `--force-repeat 2` 快速验证该路径）。

## 目录结构

```text
enterprise_rag/
├── app/                          # FastAPI 服务层
│   ├── agent.py                  # LangGraph StateGraph：select→load→execute→generate 主链
│   │                             #   + evaluate/rewrite_query/finalize 重试回环（条件边）
│   │                             #   + human_gate 人机 interrupt，挂共享 checkpointer
│   │                             #   + 工具注册表（5 个工具）与公司名归一化
│   ├── api.py                    # /upload /upload/confirm /chat /history /tasks /health
│   ├── upload_confirmation.py    # 待确认上传的状态机（pending 目录 + meta.json + TTL 清理）
│   ├── tasks.py                  # Celery 任务：MinerU 解析与向量化入库、pending 清理
│   ├── services.py               # Pipeline 生命周期管理 + subset.csv 登记/回滚
│   ├── storage.py / db.py        # 会话存储（SQLite / 内存）
│   ├── cache.py / rate_limiter.py  # Redis embedding 缓存与 API 限流
│   ├── config.py                 # 配置热重载
│   └── main.py / schemas.py / middleware.py / celery_app.py
├── src/                          # RAG 核心链路
│   ├── pipeline.py               # 问答主链路 + 库级置信度重试循环（评测用）
│   ├── retry_policy.py           # 共享重试策略：达标/轮数/最优保留/元数据与输出信封
│   ├── retrieval.py              # FAISS + BM25 混合检索 + 公司名归一化兜底
│   ├── reranking.py              # LLM 重排
│   ├── context_compression.py    # L1 工具结果裁剪 + L2 历史压缩
│   ├── retrieval_evaluator.py    # 三维置信度评估
│   ├── query_rewriter.py         # 低置信度时的查询改写
│   ├── company_extractor.py      # 上传侧公司名抽取（规则优先，LLM 兜底）
│   ├── company_matcher.py        # 公司名三层归一化匹配（Agent 抽参层与检索层复用）
│   ├── calculator.py             # 确定性计算：单位换算 / 同比 / 比率
│   ├── table_query.py            # 表格块确定性查询（表名入围 + 行过滤）
│   ├── pdf_mineru.py / pdf_parsing.py / ingestion.py  # 解析与入库
│   └── prompts.py / text_splitter.py / ...
├── static/index.html             # 前端页面：上传确认卡片 + 问答 + 会话管理
├── scripts/
│   ├── backfill_full_names.py    # 存量 subset.csv 补 full_name（支持 dry-run）
│   └── eval/                     # 评测体系（四层全套）
│       ├── suite/                # 一键编排 run_suite.py + L1/L2/L3/L4 各 suite
│       ├── common/               # 公共层：数据集加载 / 判分器注册表 / runner / envelope 报告
│       ├── legacy/               # 历史实验脚本归档（batch_eval_* / ab_compare 等，只读保留）
│       └── *.py                  # 既有已验收脚本（agent_e2e_eval / component_parity / human_gate_eval 等）
├── data/                         # 索引、解析产物、评测数据（运行时生成；评测报告在 data/eval/reports_v2/）
├── docker-compose.yml            # api + worker + beat + redis 四服务编排
├── env                           # 环境变量模板（cp env .env）
└── Dockerfile / requirements.txt
```

## 局限与 TODO

1. **评测集规模小**：自建评测集 44 题（其中 27 题标注金标准页码），统计意义有限（配对差值 95% CI 较宽），未覆盖全部年报类型与问法分布。
2. **短答案 faithfulness 偏低**：纯数字/人名类短答案（如"王传福""21.6%"）在 RAGAS faithfulness 中被判 0 分（claim 无法从上下文逐字验证），属评测口径限制而非真实幻觉；待通过 prompt 层引导 LLM 输出引用型陈述句改善。
3. **重试用尽比例偏高**：最近一次 suite 全量运行 forced_exit 率 30.4%，即约三成题在最大重试次数内未达置信度阈值；需结合阈值、评估模型与改写策略调优。
4. **关键题稳定性不足**：pass^k 显示题 4/15/24 在 5 次重跑中通过率分别为 2/5、0/5、3/5，检索随机性与改写路径差异仍会引发结果波动。
5. **L2 压缩未在 RAGAS 回归中触发**：RAGAS 回归每题独立会话（1 轮），L2 历史压缩（`l2_max_rounds=4`）从不激活；该评测仅覆盖 L1 工具结果裁剪的效果。L2 增量摘要与会话事实已由 30 轮长程验证脚本单独覆盖（见上文"30 轮长程对话验证"），但该验证仅单会话、单一问题序列，统计代表性有限，且长程场景对上游模型稳定性敏感。
6. **未做线上流量验证**：全部指标来自离线评测，真实并发下的表现（吞吐、延迟分布）未测量；L4 仅单机逐题串行调用。
7. **仅支持 PDF 输入**：Word / HTML 等其他格式未适配；扫描件（无文本层）只能依赖文件名规则抽取公司名，零候选时需手动输入。
8. **单一模型供应商**：embedding / LLM / 重排均依赖 AGICTO 平台，未做多 provider 故障切换。
9. **checkpointer 仅单实例持久化**：图状态用共享 SqliteSaver 落盘 `data/checkpoints.sqlite`，进程重启后断点可恢复（human_gate 断点续跑实证：确定性场景 P1 挂起→resume accept、P2 挂起→resume retry 全绿，挂起时 payload 含 query/confidence/attempt/critique/options 且无半截脏答案，产物 `data/eval/human_gate_report.json`），但单 SQLite 文件无法跨进程/跨机共享；多实例部署需替换 PostgresSaver 获得跨进程断点续跑。
10. **pending 状态机基于文件系统**：待确认上传用目录存在与否表达状态，多 worker 共享同一 volume 时依赖原子移动与并发确认防护（第二请求返回 409），未引入独立存储表；`company_matcher` 候选集为全量扫描 + hash，候选公司超过 5000 家后需升级为 n-gram 倒排或向量召回。

## 许可与引用

本项目基于 [MIT License](LICENSE) 开源。

```bibtex
@misc{enterprise_rag_2025,
  author = {IlyaRice},
  title = {enterprise_rag: 面向上市公司年报的深度问答 Agent},
  year = {2025},
  url = {https://github.com/uxioaln/enterprise_rag}
}
```
