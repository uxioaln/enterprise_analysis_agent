# 表格感知分块增强 + top-K 自适应

## Context

README 局限第 3 条：30 题评测 9 题漏答（误拒答率 30%），其中 **8 题是财务表格类**。本次改动消灭该局限，跑出"误拒答率 30% → Y%"的新指标，与召回率（44.4%→74.1%）、幻觉率（40%→20.3%）并列。

## 根因（已确认）

表格 chunk 的 embedding 输入（`text` 字段）是 HTML 剥标签后的**单元格空格拼接**，行列对应关系全丢。

- 样本（宁德释义表）：`table_body` 是 4121 字符 HTML，但 `text` 是 `表格内容：释义项 指 释义内容 本公司、公司、宁德时代 指 宁德时代新能源科技股份...`
- 财务问题（"经营现金流净额"）需要"行名×列名→值"精确对应，embedding 文本里这种关系完全模糊
- 生成位置：[_table_to_text L306-L324](file:///Users/xiaolin/Desktop/enterprise_rag_new/src/text_splitter.py#L306-L324)，当前实现就是 `re.sub(r'<[^>]+>', ' ', body)` 剥标签
- 召回规模：宁德年报 713 chunk 中 375 个表格（52.6%），影响面大
- 次要原因：[_answer_with_retry_loop L490](file:///Users/xiaolin/Desktop/enterprise_rag_new/src/pipeline.py#L490) 每次重试只改查询，top-K 固定（候选 30 / 截断 10）

## 改动（两个）

### 改动 1：重写表格 `text` 字段（pandas 解析 HTML → 行式文本）

**文件**：[src/text_splitter.py](file:///Users/xiaolin/Desktop/enterprise_rag_new/src/text_splitter.py)

把 `_table_to_text` 的"剥标签拼接"换成"pandas.read_html 解析为 DataFrame，逐行生成 `行名 | 列名: 值`"，失败时保留原逻辑兜底（不影响已有功能）：

```python
def _table_to_text(self, table_item: Dict) -> str:
    parts = []
    caption = table_item.get('table_caption') or []
    if isinstance(caption, list) and caption:
        parts.append("表格说明：" + " ".join([str(c) for c in caption if c]))
    body = table_item.get('table_body') or ''
    if body:
        row_lines = self._html_table_to_row_lines(body)  # 新增
        if row_lines:
            parts.append("表格内容：\n" + "\n".join(row_lines))
        else:
            # 解析失败回退：保留原剥标签逻辑
            import re
            plain = re.sub(r'<[^>]+>', ' ', body)
            parts.append("表格内容：" + re.sub(r'\s+', ' ', plain).strip())
    footnote = table_item.get('table_footnote') or []
    if isinstance(footnote, list) and footnote:
        parts.append("表格脚注：" + " ".join([str(f) for f in footnote if f]))
    if not parts:
        parts.append("表格")
    return "\n".join(parts)

def _html_table_to_row_lines(self, html_body: str) -> list[str]:
    """pandas.read_html 解析 HTML 表格为 DataFrame，逐行生成"行名 | 列名: 值"。失败返回 []。"""
    import io
    import pandas as pd
    try:
        dfs = pd.read_html(io.StringIO(html_body))
        if not dfs:
            return []
        df = dfs[0]
        if df.empty or df.shape[1] < 2:
            return []
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = ['-'.join([str(x) for x in c if str(x) not in ('nan', 'Unnamed')]) for c in df.columns]
        row_lines = []
        for _, row in df.iterrows():
            row_name = str(row.iloc[0]).strip()
            cells = [f"{col}: {row[col]}" for col in df.columns[1:]
                     if pd.notna(row[col]) and str(row[col]).strip()]
            if row_name and cells:
                row_lines.append(f"{row_name} | " + " | ".join(cells))
        return row_lines
    except Exception:
        return []
```

效果：`经营活动现金流净额 | 2024: 58,234 | 2023: 47,108`（行列绑定）

pandas 已在 requirements.txt（2.2.3），无需新装依赖。

### 改动 2：重试时 top-K 阶梯扩大

**文件**：[src/pipeline.py](file:///Users/xiaolin/Desktop/enterprise_rag_new/src/pipeline.py)

**2a. RunConfig 新增字段**（L62-L97 区域）：

```python
# 重试时 top-K 阶梯：第 N 次重试使用的 (llm_reranking_sample_size, top_n_retrieval)
# None 表示不启用（向下兼容）
adaptive_topk_ladder: list[tuple[int, int]] | None = None
```

**2b. max_config 启用**（L641-L650 区域）：

```python
adaptive_topk_ladder=[(30, 10), (50, 15), (80, 20)]
```

**2c. `_answer_with_retry_loop` 循环头注入**（L490 `for attempt in ...` 之后、L495 `_retrieve_contexts` 之前）：

```python
# top-K 自适应：按重试轮次取阶梯参数，超出封顶
ladder = self.run_config.adaptive_topk_ladder
if ladder:
    from dataclasses import replace as _dc_replace
    sample_size, top_n = ladder[min(attempt, len(ladder) - 1)]
    _orig_config = self.run_config
    self.run_config = _dc_replace(_orig_config,
        llm_reranking_sample_size=sample_size,
        top_n_retrieval=top_n)
    print(f"[top-K 自适应] 第 {attempt+1} 轮：sample_size={sample_size}, top_n={top_n}")

contexts, _pages = self._retrieve_contexts(current_query)  # 原有

if ladder:
    self.run_config = _orig_config  # 检索后立即还原，避免跨问题污染
```

不修改 `_retrieve_contexts` / `VectorRetriever` 签名，用 `dataclasses.replace` 临时构造。不会重 embed chunk（建库时已写入 FAISS），只对改写后的 query 调一次 embedding。

## 数据回填与索引重建

### 一次性回填脚本 `scripts/rebuild_chunk_text.py`（新增）

避免重跑 MinerU，直接用原始 content_list 回填：

1. 遍历 `data/stock_data/debug_data/03_reports_content_list/*_content_list.json`（5 家年报）
2. 对每个 `item_type == 'table'` 的 item 调用新版 `_table_to_text`
3. 用 `(page, md5(table_body[:32]))` 作 key，定位到 `data/stock_data/databases/chunked_reports/*.json` 对应 chunk
4. **仅覆写 `text` 和 `length_tokens`**，其他字段保留
5. 输出到 `data/stock_data/databases/chunked_reports_v2/`，不动原目录

### 重建向量索引到 `vector_dbs_v2/`

`text` 字段变了必须重建。5 份年报约 3000 chunk，AGICTO `text-embedding-v4` 单批 ≤10、timeout=60s，约 30-60 分钟。需要确认索引输出目录的可配置点，避免覆盖 `vector_dbs/`。

## 评测

- **Before（基线）**：复用已有幻觉评测 off 臂数据（9 题漏答清单已在 [hallucination_review.md](file:///Users/xiaolin/Desktop/enterprise_rag_new/data/eval/hallucination_review.md)）
- **After（新跑）**：用 `chunked_reports_v2/` + `vector_dbs_v2/` + `adaptive_topk_ladder` 跑 30 题
- **判定口径**：沿用 [eval_hallucination.py](file:///Users/xiaolin/Desktop/enterprise_rag_new/scripts/eval/eval_hallucination.py) 的"答案拒答（漏答，不计幻觉）"标签，**不新写判定器**
- **回归检查**：已正确题目若 After 臂转为拒答记为回归，必须归零
- **预算**：After 臂 30 题 × 平均 4 次 LLM 调用 ≈ 120 次，qwen-plus 并发 4，约 8-12 分钟

## 实施顺序

| 阶段 | 任务 | 产出 |
|---|---|---|
| 1 | 改 `_table_to_text` + `_html_table_to_row_lines` | 新分块逻辑 |
| 2 | 写 `scripts/rebuild_chunk_text.py` + 跑回填 | `chunked_reports_v2/` |
| 3 | 重建 faiss 到 `vector_dbs_v2/` + 抽样验证新 text 形态 | 新索引 |
| 4 | RunConfig 加字段 + 改 `_answer_with_retry_loop` + max_config 启用 | 阶梯生效 |
| 5 | 跑 After 臂评测 + 与 Before 对比 + 误差分析 | 误拒答率 30% → Y% |
| 6 | 更新 README 局限第 3 条 + 新增误拒答率章节 | 文档 |

**成功标准**：误拒答率 30% → ≤10%（救回 ≥6 题），无回归。若救回 < 4 题，再考虑追加"表格 chunk 召回加成"或"LLM 序列化"作为后续迭代（本 plan 不覆盖）。

## 验证

1. **单元**：改动 1 完成后，用宁德释义表的 `table_body` 调 `_table_to_text`，肉眼确认输出是"行名 | 列名: 值"格式
2. **抽样**：改动 3 完成后，从 `chunked_reports_v2/宁德时代2025年报.json` 抽 3 个财务表格 chunk，确认 `text` 字段新形态
3. **端到端**：改动 5 跑 30 题，与已有 9 题漏答清单逐题对比，统计救回数与回归数

## 关键文件

修改：
- [src/text_splitter.py](file:///Users/xiaolin/Desktop/enterprise_rag_new/src/text_splitter.py)
- [src/pipeline.py](file:///Users/xiaolin/Desktop/enterprise_rag_new/src/pipeline.py)

新增：
- `scripts/rebuild_chunk_text.py`

需确认可配置点：
- 向量索引输出目录（[src/ingestion.py](file:///Users/xiaolin/Desktop/enterprise_rag_new/src/ingestion.py)）
- 评测脚本的数据目录参数（[scripts/eval/run_benchmark.py](file:///Users/xiaolin/Desktop/enterprise_rag_new/scripts/eval/run_benchmark.py)）

## 回滚

- 代码：`git revert`
- 数据：删 `chunked_reports_v2/` 和 `vector_dbs_v2/`
- 配置：`adaptive_topk_ladder=None` 即恢复原行为
