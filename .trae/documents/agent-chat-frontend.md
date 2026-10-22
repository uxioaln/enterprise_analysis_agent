# Agent 问答前端页面实施方案

## Context（背景）

项目当前根路径 `/` 在 [app/api.py#L45-L47](file:///Users/xiaolin/Desktop/enterprise_rag_new/app/api.py#L45-L47) 被重定向到 FastAPI 自动生成的 Swagger 文档 `/docs`，所以启动服务后用户看到的是接口文档页而不是聊天界面。后端已经具备完整的 agent 问答链路（`/upload` → `/tasks/{task_id}` → `/chat` SSE 流式 → `/history/{session_id}`），但缺少一个真正面向使用者的前端入口。

用户希望补一个「上传文件按钮 + 聊天对话框」的 agent 问答前端，直接对接已有接口。基于用户偏好（无第三方依赖）与项目规则（不引入第三方包、注释用中文 UTF-8、不加 emoji、不考虑 fallback），方案选定为**单页 HTML（内联 CSS + 原生 JS）+ FastAPI 静态挂载**，并把根路径指向前端页面、关闭 Swagger。

## 关键事实（来自代码勘察）

- **根路径重定向**：`app/api.py` 第 45-47 行 `root()` 返回 `RedirectResponse(url="/docs")`。
- **Swagger 启用**：`app/main.py` 第 139-144 行 `create_app()` 未设置 `docs_url/redoc_url/openapi_url`，故 `/docs`、`/redoc`、`/openapi.json` 默认开放。
- **CORS 已配置**：`app/main.py` `_add_cors_middleware` 允许 `localhost:3000/5173/8080` 与 `ALLOWED_ORIGINS` 环境变量。前端走同源（同 8000 端口）无需 CORS 调整。
- **ChatRequest 校验**（[app/schemas.py#L13-L41](file:///Users/xiaolin/Desktop/enterprise_rag_new/app/schemas.py#L13-L41)）：
  - `session_id`：长度 3-64，仅 `a-zA-Z0-9_-`
  - `question`：长度 10-500，**必须包含被英文双引号包裹的公司名**（正则 `"[^"]{2,50}"`）
  - `resume_decision`：仅 `accept` / `retry` 或 null
- **SSE 事件流**（[app/services.py#L324-L619](file:///Users/xiaolin/Desktop/enterprise_rag_new/app/services.py#L324-L619)）：
  - `start` → `{session_id, question}`
  - `reasoning` → `{step_by_step_analysis, reasoning_summary}`
  - `delta` → `{content}`（多次推送，增量拼接最终答案）
  - `retry_start` / `retry_reasoning` / `retry_success`（仅重试时）
  - `interrupt` → `{session_id, payload}`（低置信度人机裁决，需 `resume_decision` 续跑）
  - `done` → `{session_id, question, answer, relevant_pages, references, tool_trace, elapsed_seconds, confidence, retry_metadata, forced_exit}`
  - `error` → `{type: timeout|rate_limit|business|internal, message}`
- **上传接口**：`POST /upload` 表单字段 `file` + `company_name`（2-50 字），返回 `{task_id, status:"pending"}`；`GET /tasks/{task_id}` 返回 `{task_id, status: pending|success|failure, detail}`。
- **历史接口**：`GET /history/{session_id}` 返回 `{session_id, total, records:[...]}`。

## 实施步骤

### 步骤 1：新增 `static/index.html`（单页前端）

位置：`/Users/xiaolin/Desktop/enterprise_rag_new/static/index.html`

**页面结构**：
- 顶栏：标题 + 当前 `session_id` 展示 + 「重置会话」「加载历史」按钮
- 左侧面板（PDF 上传）：
  - 公司名输入框（必填，2-50 字，placeholder 如「兴业银行」）
  - 文件选择按钮（`accept=".pdf"`）+ 文件名预览
  - 「上传并入库」按钮
  - 上传后展示 `task_id` 与轮询状态（pending/success/failure），成功后高亮提示可对该公司提问
- 右侧主区域（聊天对话框）：
  - 消息列表：用户消息（右）、助手消息（左），助手消息内含：
    - 流式正文（`delta` 增量追加）
    - 可折叠的「分步推理」区块（来自 `reasoning` 事件）
    - 元数据栏：置信度（overall/faithfulness/completeness）、耗时、引用页码、引用片段、工具轨迹（来自 `done` 事件）
    - 重试信息块（来自 `retry_*` 事件，仅在触发时显示）
  - `interrupt` 事件到达时，在助手消息下方弹出「采纳当前答案 / 继续改写重试」按钮，用户点击后以 `resume_decision` 重发请求
  - 底部：公司名输入框（与上传区共用一份）+ 问题输入框 + 发送按钮（Enter 发送，Shift+Enter 换行）

**SSE 解析**：用 `fetch(url, {method:'POST', body:..., signal})` + `ReadableStream` 逐行读取，按 SSE 协议解析 `event:` 与 `data:` 字段（不使用 `EventSource`，因其不支持 POST）。手动按 `\n\n` 分割事件帧，每帧内首行 `event: xxx`、第二行 `data: {json}`。

**请求构造**：
- `session_id`：首次加载生成 `web-${Date.now()}-${Math.random().toString(36).slice(2,8)}`，存入 `localStorage`，重置按钮重新生成
- `question`：拼装为 `"${company_name}" ${user_question}`，自动用英文双引号包裹公司名以满足后端校验
- 长度校验在前端先做一遍：公司名 2-50、问题长度使拼装后 ≥10 且 ≤500

**错误处理**：
- `fetch` 非 2xx：展示状态码与响应文本
- SSE `error` 事件：按 `type` 给出对应文案（timeout → 「模型响应超时，请重试」；rate_limit → 「请求过频，稍后再试」；business → 直接展示 message；internal → 「系统内部错误」）
- 网络断开 / `AbortError`：标注「已取消」

**样式**：内联 CSS，简洁卡片式布局，无第三方框架；深色按钮 + 浅灰气泡；中文优先字体栈（`-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif`）。

### 步骤 2：修改 `app/main.py`

在 `create_app()` 中：
- 给 `FastAPI(...)` 构造参数追加 `docs_url=None, redoc_url=None, openapi_url=None`（关闭 Swagger 三条路径，对应用户选项「禁用 /docs」）
- 顶部 `from fastapi.staticfiles import StaticFiles`
- 在 `application.include_router(router)` 之后追加：
  ```python
  application.mount("/static", StaticFiles(directory=Path(__file__).resolve().parent.parent / "static"), name="static")
  ```
  `static` 目录与 `app/` 同级，位于项目根（与 `data/` 同层）。

### 步骤 3：修改 `app/api.py`

- 顶部 `from fastapi.responses import RedirectResponse` 改为 `from fastapi.responses import FileResponse, RedirectResponse`（保留 RedirectResponse 避免破坏其他引用，若未在其他处使用可一并替换为 FileResponse）
- 把 `root()` 实现从：
  ```python
  return RedirectResponse(url="/docs")
  ```
  改为返回 `index.html`：
  ```python
  index_path = Path(__file__).resolve().parent.parent / "static" / "index.html"
  return FileResponse(index_path)
  ```
- 注释保持中文 UTF-8，与项目其他路由注释风格一致

## 验证方式

1. 重启服务（`uvicorn app.main:app --reload` 或 `python -m app.main`），无报错且 lifespan 完成初始化
2. 浏览器访问 `http://localhost:8000/` → 应直接看到聊天界面，不再是 Swagger
3. 访问 `http://localhost:8000/docs` → 应返回 404（已禁用）
4. 上传一个 PDF + 公司名 → 看到 `task_id` 与状态从 pending 变为 success
5. 在聊天框输入公司名 + 问题 → 看到流式回答逐字出现、最终下方显示置信度/引用/耗时等元数据
6. 刷新页面后点击「加载历史」→ 能看到本会话之前的问答记录
7. 触发一次低置信度 interrupt（若配置开启）→ 看到「采纳 / 重试」按钮，点击后续跑成功

## 不在本次范围

- 不修改后端 `services.py` / `agent.py` / `pipeline.py` 等业务链路代码
- 不动 `app/schemas.py` 的字段校验规则
- 不动 `app/main.py` 的 lifespan、CORS、其他中间件配置（仅追加 `docs_url=None` 等三参数与 StaticFiles 挂载）
- 不写测试脚本与项目说明 md（遵循用户规则 6）
