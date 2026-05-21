# Datalk (SmartDataQuery) — 项目交接文档

> 版本 1.0 | 2026-05-15

---

## 目录

1. [项目概述](#1-项目概述)
2. [技术架构](#2-技术架构)
3. [目录结构](#3-目录结构)
4. [后端详解](#4-后端详解)
5. [前端详解](#5-前端详解)
6. [数据库设计](#6-数据库设计)
7. [API 接口文档](#7-api-接口文档)
8. [环境配置](#8-环境配置)
9. [启动与部署](#9-启动与部署)
10. [开发指南](#10-开发指南)
11. [常见问题](#11-常见问题)

---

## 1. 项目概述

Datalk 是一款基于 LLM + 知识图谱的智能数据查询产品。用户通过自然语言提问，系统自动检索知识图谱中匹配的表结构、字段关系，生成 SQL 方案并执行，返回结果表格和可视化图表。

**核心功能：**

| 模块 | 功能 |
|------|------|
| 配置中心 | 用户自行配置 LLM API Key、JDBC 数据库连接、Neo4j 图数据库、Embedding 模型 |
| 知识管理 | 定义业务指标（指标名+描述+公式，LLM 推理表字段关联）；管理 Query+SQL 示例（动态 Few-shot） |
| 对话应用 | 自然语言提问 → 知识图谱检索 → SQL 方案 → SQL 执行 → 结果表格 → 柱状图，全流程 SSE 流式逐 token 返回 |
| 用户画像 | 统计查询偏好、满意率、常用表/指标、错误类型 |
| 登录注册 | 用户名+密码注册，JWT 认证，配置数据按 userId 隔离持久化 |

---

## 2. 技术架构

```
┌─────────────────────────────────────────────────────┐
│  前端: React 19 + TypeScript + Vite + Ant Design    │
│  localhost:5173                                     │
└────────────────────────┬────────────────────────────┘
                         │ HTTP + SSE
┌────────────────────────▼────────────────────────────┐
│  后端: FastAPI + Uvicorn (port 8010)                │
│  ├─ /api/auth/*     认证（注册/登录/JWT）             │
│  ├─ /api/config/*   配置管理                         │
│  ├─ /api/knowledge/* 知识管理（指标/FewShot/同步）    │
│  ├─ /api/chat/*     对话（SSE 流式）                 │
│  └─ /api/user/*     用户画像                         │
│                                                     │
│  智能体引擎 (Google ADK LoopAgent)                   │
│  ├─ SQLPlanGenerator → 检索 Ne04j 知识图谱 → 方案    │
│  ├─ SQLExecutor      → 生成 SQL → 执行 → 结果        │
│  └─ PlotAgent        → 图表元数据生成                 │
└────────────────────────┬────────────────────────────┘
                         │
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
   ┌──────────┐  ┌──────────┐  ┌──────────┐
   │  SQLite  │  │  Neo4j   │  │  MySQL/  │
   │ (app.db) │  │ (知识图谱)│  │  JDBC DB │
   │ 配置/会话 │  │ 混合检索  │  │ (查询)   │
   └──────────┘  └──────────┘  └──────────┘
```

### 混合检索架构

```
用户问题
  ├─→ EmbeddingService → 1024维向量 → 向量检索 (cosine)
  └─→ 原始文本 → 全文检索 (Lucene)
       ↓
  RRF 融合 (k=60)
       ↓
  返回: tables + columns + text_values + related_tables
```

---

## 3. 目录结构

```
SmartDataQuery/
├── run_api.py                 # 后端启动入口
├── scripts/
│   └── sync_db_to_neo4j.py    # MySQL 表结构同步到 Neo4j 的脚本
├── my_agent/                  # Python 后端
│   ├── api/                   # FastAPI 层
│   │   ├── app.py             # FastAPI 应用 + CORS
│   │   ├── auth_routes.py     # 注册/登录
│   │   ├── auth_utils.py      # JWT + 密码哈希
│   │   ├── chat_routes.py     # SSE 流式对话
│   │   ├── config_routes.py   # 配置管理
│   │   ├── knowledge_routes.py # 指标/FewShot/同步
│   │   ├── user_routes.py     # 用户画像
│   │   ├── db.py              # SQLite 数据层
│   │   ├── deps.py            # 依赖注入
│   │   └── models.py          # Pydantic 模型
│   ├── agents/                # 智能体引擎
│   │   ├── sql_agent.py       # SQLGenerateSearchAgent (主 Agent)
│   │   └── sub_agents/        # 子 Agent
│   │       ├── sql_plan_agent.py
│   │       ├── sql_excute_agent.py
│   │       └── plot_agent.py
│   ├── tools/                 # 工具层
│   │   ├── neo4j_tool.py      # Neo4j 连接器 + 混合检索
│   │   ├── database_tool.py   # MySQL 连接器
│   │   ├── embedding_tool.py  # 向量嵌入服务
│   │   └── base.py            # LLM 模型工厂
│   ├── config/
│   │   └── conf.py            # 配置类 (Pydantic Settings)
│   ├── prompt/                # LLM 提示词模板
│   └── data/
│       └── app.db             # SQLite 数据库文件
├── smart-query-ui/            # React 前端
│   ├── src/
│   │   ├── api/               # API 客户端
│   │   ├── stores/            # Zustand 状态
│   │   ├── components/        # 组件
│   │   │   ├── Layout/
│   │   │   └── chat/          # 对话组件
│   │   ├── pages/             # 页面
│   │   │   ├── Config/
│   │   │   ├── Chat/
│   │   │   ├── Login/
│   │   │   ├── UserProfile/
│   │   │   └── Knowledge/
│   │   └── types/
│   └── .env                   # API 地址配置
└── README.md                  # 本文档
```

---

## 4. 后端详解

### 4.1 启动流程

```python
# run_api.py
import uvicorn
uvicorn.run("api.app:app", host="0.0.0.0", port=8010)
```

启动时自动执行：
1. 创建 `my_agent/data/` 目录
2. 初始化 SQLite 数据库（创建 users/user_config/conversations/messages/user_profile 表）
3. 注册 API 路由

### 4.2 核心类

| 类 | 文件 | 职责 |
|---|------|------|
| `SQLGenerateSearchAgent` | `agents/sql_agent.py` | 主 Agent，包装 LoopAgent + PlotAgent |
| `Neo4jConnector` | `tools/neo4j_tool.py` | Neo4j 连接，含向量/全文/混合检索，RRF 融合 |
| `DatabaseConnector` | `tools/database_tool.py` | MySQL/JDBC 连接，表结构查询，SQL 执行 |
| `EmbeddingService` | `tools/embedding_tool.py` | 文本向量化（SiliconFlow/OpenAI 兼容 API） |
| `SemanticSearchTool` | `tools/neo4j_tool.py` | ADK 工具，自动向量化 + 混合检索 |

### 4.3 智能体执行流程

```
用户问题
  │
  ▼
SQLPlanGenerator (PlanReActPlanner)
  ├─ 分析问题 → 提取实体
  ├─ semantic_search → 混合检索 Neo4j
  ├─ 评估结果充分性 → 必要时定向补充搜索
  └─ 信息充分 → 输出 /*FINAL_ANSWER*/ → SQL 查询方案 (Markdown)
        │                          ↑ PlanReAct 内置标记，触发阶段切换
  │     ▼
  │  SQLExecutor
  │    ├─ 读取 sql_plan + graph_info
  │    ├─ 生成 SQL → execute_sql_query 工具
  │    ├─ 失败则重试修复
  │    └─ 输出 query_result + database_data
  │
  ▼
PlotAgent
  ├─ 读取 database_data
  ├─ 分析维度/指标
  └─ 输出 plot_metadata (chart_type, x_axis, y_axis)
```

**流式策略：** 所有 Agent 的文本输出默认作为 `thinking` 发送；SQLPlanGenerator 输出 `/*FINAL_ANSWER*/` 之后的内容自动切换为 `sql_plan` 卡片。后端通过 `_split_final_answer` 函数以缓冲区机制检测此标记（防止被 tokenizer 拆散）。

### 4.4 SSE 流式事件类型

| 事件类型 | 来源 | 前端渲染 |
|---------|------|---------|
| `status` | 开始信号 | 状态提示 |
| `thinking` | 所有 Agent 的文本输出（默认） | 可折叠思考气泡（含 PlanReAct 标签清除） |
| `tool_call` | 工具调用请求 | 灰色工具提示 |
| `tool_result` | 工具执行结果 | 结果摘要 |
| `sql_plan` | SQLPlanGenerator 输出 `/*FINAL_ANSWER*/` 之后 | SQL 查询方案卡片（流式追加） |
| `sql` | Agent 完成后从 session state 提取 | 代码块（可复制） |
| `query_result` | SQLExecutor 文本输出 | Markdown 表格渲染 |
| `query_data` | 结构化数据 | 带表头的 `<table>` 组件 |
| `plot` | Agent 完成后提取 | 柱状图（Recharts） |
| `done` | 全部完成 | 保存消息 ID + 清理空消息 |

**流式阶段分离机制：**
- `_split_final_answer(author, text, buf, marker_seen)` — 对 SQLPlanGenerator 的输出进行缓冲区检测，遇到 `/*FINAL_ANSWER*/` 后翻转标记
- 标记前的内容 → `thinking`；标记后的内容 → `sql_plan`
- 缓冲区大小 = `len(/*FINAL_ANSWER*/) - 1`，防止标记被 tokenizer 拆分导致漏检

### 4.5 知识图谱同步

`scripts/sync_db_to_neo4j.py` — 5 阶段流水线：

```
阶段1: 连接 MySQL → 提取表/字段/外键/文本值
阶段2: 连接 Neo4j
阶段3: 清除旧数据 (MATCH (n) DETACH DELETE n)
阶段4: 写入 Table/Column/TextValue 节点 + HAS_COLUMN/HAS_TEXT_VALUE 关系
阶段5: 生成向量嵌入 → 创建向量索引 + 全文索引
```

同步入口：`POST /api/knowledge/sync-schema`（异步任务，通过 `GET /api/knowledge/sync-status` 轮询进度）

---

## 5. 前端详解

### 5.1 技术栈

| 层 | 选型 | 版本 |
|---|------|------|
| 框架 | React | 19.2 |
| 语言 | TypeScript | 6.0 |
| 构建 | Vite | 8.0 |
| UI 库 | Ant Design | 6.4 |
| 路由 | react-router-dom | 7.15 |
| 状态管理 | Zustand | 5.0 |
| HTTP | axios | 1.16 |
| 图表 | Recharts | 3.8 |
| Markdown | react-markdown + remark-gfm | 10.1 |

### 5.2 页面路由

```
/login               → 登录/注册页（免认证）
/chat                → 对话应用（需登录）
/config              → 配置中心（4 Tab: LLM/DB/Neo4j/Embedding + 同步）
/knowledge/indicator → 指标定义 CRUD
/knowledge/fewshot   → Query+SQL 示例管理
/profile             → 用户画像
```

### 5.3 关键组件

| 组件 | 文件 | 功能 |
|------|------|------|
| `ThinkingBlock` | `components/chat/ThinkingBlock.tsx` | 可折叠思考气泡，金色灯泡图标，自动清除 `/*PLANNING*/`、`/*REASONING*/` 等 PlanReAct 控制标签 |
| `SqlPlanCard` | `components/chat/SqlPlanCard.tsx` | SQL 查询方案卡片（主表/关联表/JOIN/WHERE/字段），支持流式内容追加 |
| `SqlCodeBlock` | `components/chat/SqlCodeBlock.tsx` | SQL 语句代码块 + 📋 复制按钮 |
| `QueryResultTable` | `components/chat/QueryResultTable.tsx` | 查询结果表格 |
| `ChartPanel` | `components/chat/ChartPanel.tsx` | 柱状图可视化（Recharts），自动解析表格数据推断 x/y 轴 |
| `ChatMessage` | `components/chat/ChatMessage.tsx` | 消息渲染路由，按 `type` 字段分发到对应组件 |
| `ChatInput` | `components/chat/ChatInput.tsx` | 输入框（Enter 发送，Shift+Enter 换行，停止按钮） |

### 5.4 状态管理

| Store | 职责 |
|-------|------|
| `useAuthStore` | token/userId/username，localStorage 持久化 |
| `useChatStore` | conversations/messages/isStreaming/abortController |
| `useConfigStore` | LLM/DB/Neo4j/Embedding 配置 + 同步状态 |
| `useUserStore` | 用户画像数据 |

---

## 6. 数据库设计

### 6.1 SQLite（配置与会话）

```sql
-- 用户表
CREATE TABLE users (
    user_id TEXT PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TEXT
);

-- 用户配置（LLM/DB/Neo4j/Embedding，JSON 存储）
CREATE TABLE user_config (
    user_id TEXT PRIMARY KEY,
    llm_config TEXT DEFAULT '{}',
    db_config TEXT DEFAULT '{}',
    neo4j_config TEXT DEFAULT '{}',
    embedding_config TEXT DEFAULT '{}',
    updated_at TEXT
);

-- 对话会话
CREATE TABLE conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT UNIQUE NOT NULL,
    user_id TEXT NOT NULL,
    title TEXT DEFAULT '新对话',
    last_message TEXT DEFAULT '',
    message_count INTEGER DEFAULT 0,
    created_at TEXT,
    updated_at TEXT
);

-- 消息记录
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,      -- 'user' | 'assistant'
    content TEXT DEFAULT '',
    msg_type TEXT DEFAULT 'text',
    feedback TEXT,            -- 'positive' | 'negative'
    created_at TEXT
);

-- 用户画像
CREATE TABLE user_profile (
    user_id TEXT PRIMARY KEY,
    total_queries INTEGER DEFAULT 0,
    satisfaction_count INTEGER DEFAULT 0,
    total_feedback_count INTEGER DEFAULT 0,
    top_tables TEXT DEFAULT '[]',
    top_indicators TEXT DEFAULT '[]',
    contributed_indicators INTEGER DEFAULT 0,
    contributed_fewshots INTEGER DEFAULT 0,
    common_errors TEXT DEFAULT '[]',
    last_active TEXT
);
```

### 6.2 Neo4j（知识图谱）

```
节点:
  (:Table {name, description, embedding})
  (:Column {name, table, type, description, date_format, sample_values, embedding})
  (:TextValue {value, column, table, embedding})
  (:Indicator {name, description, formula, embedding})
  (:SQLExample {question, sql, description, embedding})

关系:
  (Table)-[:HAS_COLUMN]->(Column)
  (Column)-[:HAS_TEXT_VALUE]->(TextValue)
  (Table)-[r]->(Table)                     -- 外键/关联关系
  (Indicator)-[:USES_COLUMN]->(Column)
  (SQLExample)-[:USES_COLUMN]->(Column)
  (Indicator)-[:DEPENDS_ON]->(Indicator)

向量索引 (6个):
  table_embedding, column_embedding, text_value_embedding,
  indicator_embedding, sql_embedding, date_value_embedding

全文索引 (3个):
  table_fts (name + description)
  column_fts (name + description)
  text_value_fts (value)
```

---

## 7. API 接口文档

### 7.1 认证

| 方法 | 路由 | 请求体 | 响应 |
|------|------|--------|------|
| POST | `/api/auth/register` | `{username, password}` | `{success, data: {userId, username, token}}` |
| POST | `/api/auth/login` | `{username, password}` | `{success, data: {userId, username, token}}` |

认证方式：Header `Authorization: Bearer <token>`（7 天过期，HMAC-SHA256）

### 7.2 配置

| 方法 | 路由 | 说明 |
|------|------|------|
| POST | `/api/config/save-llm` | 保存 LLM 配置 |
| POST | `/api/config/save-db` | 保存数据库配置 |
| POST | `/api/config/save-neo4j` | 保存 Neo4j 配置 |
| POST | `/api/config/save-embedding` | 保存 Embedding 配置 |
| GET | `/api/config/llm` | 获取 LLM 配置 |
| GET | `/api/config/db` | 获取数据库配置 |
| GET | `/api/config/neo4j` | 获取 Neo4j 配置 |
| GET | `/api/config/embedding` | 获取 Embedding 配置 |
| POST | `/api/config/test-llm` | 测试 LLM 连接 |
| POST | `/api/config/test-db` | 测试数据库连接 |
| POST | `/api/config/test-neo4j` | 测试 Neo4j 连接 |

### 7.3 知识管理

| 方法 | 路由 | 说明 |
|------|------|------|
| POST | `/api/knowledge/indicator` | 创建指标（LLM 推理关联 + 向量化） |
| GET | `/api/knowledge/indicators` | 列表 |
| PUT | `/api/knowledge/indicator/{id}` | 更新 |
| DELETE | `/api/knowledge/indicator/{id}` | 删除 |
| POST | `/api/knowledge/fewshot` | 创建 FewShot（解析 SQL → 关联字段） |
| GET | `/api/knowledge/fewshots` | 列表 |
| PUT | `/api/knowledge/fewshot/{id}` | 更新 |
| DELETE | `/api/knowledge/fewshot/{id}` | 删除 |
| POST | `/api/knowledge/sync-schema` | 启动同步 |
| GET | `/api/knowledge/sync-status` | 查询同步进度 |

### 7.4 对话

| 方法 | 路由 | 说明 |
|------|------|------|
| POST | `/api/chat/new` | 创建新对话，返回 `{sessionId}` |
| GET | `/api/chat/history` | 历史对话列表 |
| GET | `/api/chat/messages/{session_id}` | 某对话的消息记录 |
| POST | `/api/chat/send` | 发送消息，SSE 流式返回（见 4.4 事件类型） |
| POST | `/api/chat/feedback` | 提交反馈 `{session_id, message_id, rating}` |

### 7.5 用户

| 方法 | 路由 | 说明 |
|------|------|------|
| GET | `/api/user/profile` | 用户画像 |
| POST | `/api/user/reset-profile` | 重置画像 |

---

## 8. 环境配置

### 8.1 后端配置

`my_agent/config/conf.py` — 使用 Pydantic BaseSettings，支持 `.env` 覆盖：

```python
# LLM
LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen3-32b"
DEFAULT_LLM_API_KEY = "sk-xxx"

# Neo4j
DEFAULT_NEO4J_URI = "bolt://192.168.85.138:7687"
DEFAULT_NEO4J_USERNAME = "neo4j"
DEFAULT_NEO4J_PASSWORD = "12345678"
DEFAULT_NEO4J_DATABASE = "neo4j"

# Embedding
DEFAULT_EMBEDDING_BASE_URL = "https://api.siliconflow.cn/v1"
DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"

# MySQL
host = "mysql6.sqlpub.com"
port = "3311"
database = "mysql_huanglequ"
```

**注意：** 用户的 API Key 和数据库连接配置存储在 SQLite `user_config` 表中，不在 `conf.py`。

### 8.2 前端配置

`smart-query-ui/.env`：
```
VITE_API_BASE=http://localhost:8010
```

---

## 9. 启动与部署

### 9.1 开发环境启动

```bash
# 后端
cd SmartDataQuery
python run_api.py          # http://localhost:8010

# 前端（新终端）
cd smart-query-ui
npm install
npm run dev                # http://localhost:5173
```

### 9.2 首次使用流程

1. 浏览器打开 `http://localhost:5173`
2. 注册账号 → 登录
3. 配置中心 → 填写 LLM API Key + 数据库连接 + Neo4j 连接 + Embedding 配置
4. 配置中心 → 点击「知识图谱同步」按钮 → 等待同步完成
5. 转到「对话应用」→ 开始提问

### 9.3 生产环境构建

```bash
# 前端构建
cd smart-query-ui && npm run build    # 输出到 dist/

# 后端生产运行
python run_api.py                     # 修改 host/port 参数
# 或使用 gunicorn
gunicorn api.app:app -w 4 -k uvicorn.workers.UvicornWorker
```

### 9.4 依赖清单

**Python（需手动安装或确保已安装）：**
```
fastapi, uvicorn, pydantic, pydantic-settings
neo4j, sqlalchemy, pymysql, aiomysql
google-adk, google-genai
```

**Node.js：** `cd smart-query-ui && npm install`

---

## 10. 开发指南

### 10.1 添加新的 API 路由

1. 在 `my_agent/api/` 下新建 `xxx_routes.py`
2. 创建 `router = APIRouter()`
3. 在 `my_agent/api/app.py` 中注册：`app.include_router(xxx_router, prefix="/api/xxx")`
4. 如需获取当前用户：`from api.deps import get_current_user_id` → `uid = get_current_user_id(request)`

### 10.2 添加新的 SSE 事件类型

1. 后端：在 `chat_routes.py` 的 `event_stream()` 中 `yield` 新类型的 JSON
2. 前端：在 `pages/Chat/index.tsx` 的 `handleSend` 中添加新 eventType 的处理分支
3. 前端：在 `components/chat/ChatMessage.tsx` 中添加新 type 的渲染分支
4. 前端：在 `types/index.ts` 中更新 `ChatMessage.type` 联合类型

### 10.3 修改 Agent 行为

- 提示词：`my_agent/prompt/plan_generate_prompt.py`
- 混合检索配置：`my_agent/tools/neo4j_tool.py` → `hybrid_semantic_search_all_with_related`（RRF k 值、top_k）
- Agent 管道：`my_agent/agents/sql_agent.py` → `create_sql_query_loop_agent`

### 10.4 前端状态流

```
用户点击发送
  → handleSend() → addMessage(user) → addMessage(assistant占位)
  → chatApi.sendMessage(sessionId, query, onChunk, onError, onDone)
  → fetch SSE → reader.read() → 逐行解析
  → JSON.parse → onChunk(content, eventType, eventData)
  → 根据 eventType 分流处理：
      thinking         → appendToStreamMessage('thinking', chunk)
      sql_plan         → appendToStreamMessage('sql_plan', chunk, mode)
      sql              → push 新消息（代码块）
      query_result     → appendToStreamMessage('query_result', chunk, mode)
      query_data       → push 新消息（结构化表格，含 queryResult 字段）
      plot             → push 新消息（图表，含 plotData 字段）
      tool_call        → appendToStreamMessage('tool_call', chunk)
      tool_result      → appendToStreamMessage('tool_result', chunk)
      status           → appendToStreamMessage('status', chunk)
      (其他)            → appendToStreamMessage('text', chunk)
  → onDone → setIsStreaming(false) → 过滤空消息 → 刷新对话列表

注意事项：
  - sql_plan 在流式过程中通过 `append` 模式持续追加内容（不再使用 replace）
  - thinking 消息使用可折叠组件，自动清除 PlanReAct 控制标签
  - sql/query_data/plot 在 Agent 完成后由后端批量发送，视为完整消息
```

---

## 11. 常见问题

### Q1: 知识图谱同步失败

**症状：** `POST /api/knowledge/sync-schema` 返回失败或无进展

**排查：**
1. 确认 MySQL 连接正确（配置中心 → 测试连接）
2. 确认 Neo4j 连接正确（配置中心 → 测试连接）
3. 查看后端控制台日志
4. 手动运行：`python -c "from scripts.sync_db_to_neo4j import sync_database_to_neo4j; import asyncio; asyncio.run(sync_database_to_neo4j())"`

### Q2: 全文索引缺失

**症状：** 日志出现 `There is no such fulltext schema index: table_fts`

**解决：** 系统已添加自动创建逻辑。首次混合检索时会自动调用 `init_all_fulltext_indexes()`。也可执行一次知识图谱同步触发索引创建。

### Q3: 对话返回空或错误

**排查顺序：**
1. 确认 LLM API Key 正确（配置中心 → 测试连接）
2. 确认已执行知识图谱同步（配置中心 → 同步 Tab）
3. 查看后端日志中 Agent 的执行过程
4. 检查 Neo4j 中是否有匹配的表和字段

### Q4: 前端无法连接后端

1. 确认后端已启动：`python run_api.py`
2. 确认 `smart-query-ui/.env` 中 `VITE_API_BASE=http://localhost:8010`
3. 浏览器控制台查看 Network 面板的 CORS 错误
4. 确认 `app.py` 中 CORS `allow_origins` 包含前端地址

### Q5: 图表不显示

- `plot` 事件依赖后端从 `final_state` 提取 `plot_metadata` 和 `database_data`
- 如果 Agent 的 PlotAgent 未生成数据，图表不会显示
- 查看后端日志中 `final_state` 的内容确认是否有 `plot_metadata` 字段
