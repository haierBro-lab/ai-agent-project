# 内容运营 Agent 平台

> 基于 LangGraph + 生产级 RAG 的多智能体内容运营平台
>
> FastAPI · LangGraph v2 · pgvector · Neo4j · MCP · Langfuse v4 · React + Vite

---

## 项目定位

用户提交内容创作任务（主题 + 平台 + 要求），系统自动编排三个 AI Agent 协作完成：

```
用户提交任务
    ↓
┌─────────────────────────────────────────────────────┐
│                   Supervisor（LLM 路由）              │
│                                                      │
│   ┌──────────┐   ┌──────────┐   ┌──────────┐       │
│   │ Research  │──→│  Writer  │──→│ Reviewer │       │
│   │  Agent    │   │  Agent   │   │  Agent   │       │
│   │ 搜索调研  │   │ 内容创作 │   │ 质量审核 │       │
│   └──────────┘   └──────────┘   └──────────┘       │
│        ↕                              │              │
│   MCP Server                   评分 < 7 → 打回修改   │
│  (Web搜索/RAG)                 评分 >= 7 → 人工审批  │
└─────────────────────────────────────────────────────┘
    ↓
人工审批（HITL）→ 发布
```

## 技术栈

| 层 | 技术 | 说明 |
|---|------|------|
| API | FastAPI | REST + SSE 流式输出 |
| Agent 编排 | LangGraph (v2 API) | StateGraph 状态机 + Checkpoint + type-safe invoke/stream |
| 工具协议 | MCP | Web 搜索 / RAG 检索 Server |
| Agent 通信 | A2A（概念对比） | Google 主导的 Agent-to-Agent 协议，面试对比用 |
| 数据库 | SQLAlchemy 2.0 async + PostgreSQL 16 | Day 20 切生产级：asyncpg 主链路 + Alembic 迁移；旁边 pgvector 镜像留给未来 RAG |
| LLM | OpenAI API | 通过 LangChain 抽象，可换模型 |
| 可观测性 | Langfuse SDK v4 | OTEL-native，ClickHouse 收购后的新版本 |
| 部署 | Docker + Compose（Day 21） | 多阶段 Dockerfile；compose 编排 postgres + migrate + app，一键启动 |

## 项目结构

```
ai-agent-project/
├── app/
│   ├── main.py                  # FastAPI 入口 + lifespan（DB 自检 + MCP 预热）
│   ├── config.py                # 环境变量配置
│   ├── database.py              # async_engine（asyncpg）+ sync_engine（psycopg）
│   ├── models.py                # ORM 模型（Task / Article / AgentRun）
│   ├── schemas.py               # Pydantic v2 请求/响应模型
│   ├── api/                     # REST API 端点
│   │   ├── tasks.py             #   任务 CRUD（全 async）
│   │   ├── agents.py            #   Agent 执行 + SSE + HITL 审批
│   │   ├── analytics.py         #   评估 + 成本看板
│   │   ├── memories.py          #   长期记忆 CRUD
│   │   └── rag.py               #   RAG 文档上传 + 检索
│   ├── agents/                  # 多 Agent 编排
│   │   ├── state.py             #   AgentState + 路由枚举
│   │   ├── researcher.py        #   Research Agent（并发工具调用）
│   │   ├── writer.py            #   Writer Agent（修订追踪）
│   │   ├── reviewer.py          #   Reviewer Agent（自动评分）
│   │   ├── supervisor.py        #   路由逻辑
│   │   ├── workflow.py          #   LangGraph StateGraph 编排
│   │   ├── memory.py            #   Checkpointer + Store 初始化
│   │   └── memory_service.py    #   长期记忆管理
│   ├── core/                    # 基础设施
│   │   ├── errors.py            #   业务异常树
│   │   ├── retry.py             #   Tenacity 重试装饰器
│   │   ├── circuit_breaker.py   #   熔断 + 限流
│   │   └── tracing.py           #   Langfuse v4 链路追踪
│   ├── mcp/                     # MCP 工具服务
│   │   ├── web_search.py        #   Web 搜索
│   │   └── rag_server.py        #   RAG 检索
│   └── rag/                     # 生产级 RAG 基础设施
│       ├── models.py            #   pgvector 4 张表
│       ├── pipeline.py          #   4 阶段异步 Ingestion 流水线
│       ├── embeddings.py        #   批量 Embedding + 重试
│       ├── chunking.py          #   Chunking 调度入口
│       ├── parsers/             #   多格式解析（PDF/DOCX/HTML/MD/TXT）
│       ├── strategies/          #   7 种 Chunking 策略
│       ├── retrievers/          #   Dense + BM25 + Hybrid（RRF 融合）
│       ├── query_transformers/  #   5 种查询变换（HyDE/Multi-Query 等）
│       ├── rerankers/           #   Cross-Encoder + LLM + A/B Router
│       ├── adaptive/            #   Self-RAG / CRAG / Agentic RAG
│       ├── graph/               #   GraphRAG（Neo4j 知识图谱）
│       ├── generation/          #   引用生成 + 幻觉检测
│       ├── cache/               #   Embedding 缓存 + 语义缓存（Redis）
│       ├── security/            #   PII 过滤 + RBAC
│       ├── multimodal/          #   图片抽取 + 图片 Embedding
│       └── eval/                #   RAGAS 评估 + A/B 测试
├── frontend/                    # React + Vite + Tailwind 前端
│   └── src/pages/               #   任务管理 / RAG Playground / Chat UI / 评估面板
├── tests/                       # 测试套件（18 个文件，全 mock）
├── scripts/                     # 运维脚本（评估 / 压测 / 混沌测试）
├── alembic/                     # 数据库迁移（4 个版本）
├── Dockerfile                   # 多阶段构建，非 root + healthcheck
├── docker-compose.yml           # postgres + migrate + app 编排
├── .env.example                 # 环境变量模板
└── pyproject.toml               # uv 依赖管理
```

## 数据库设计

```
tasks (内容任务)
├── id, topic, platform, requirements
├── status: pending → researching → writing → reviewing
│          → awaiting_approval → approved/rejected
├── created_at, updated_at
│
├── 1:1 ──→ articles (Agent 产出)
│           ├── research_data    Research Agent 写入
│           ├── draft            Writer Agent 写入
│           ├── final_content    审批后的最终版本
│           ├── review_score     Reviewer Agent 评分
│           └── review_feedback  Reviewer Agent 反馈
│
└── 1:N ──→ agent_runs (执行记录)
            ├── agent_name       哪个 Agent
            ├── input_summary    输入摘要
            ├── output_summary   输出摘要
            └── duration_ms      执行耗时
```

## API 接口

| 方法 | 路径 | 说明 | 状态 |
|------|------|------|------|
| GET | `/` | 健康检查 | Day 11 |
| POST | `/api/tasks` | 创建内容任务 | Day 11 |
| GET | `/api/tasks` | 任务列表（分页） | Day 11 |
| GET | `/api/tasks/{id}` | 任务详情（含文章+执行记录） | Day 11 |
| POST | `/api/tasks/{id}/run` | 启动 Agent 工作流 | Day 12 |
| GET | `/api/tasks/{id}/stream` | 流式输出执行过程（SSE） | Day 12 |
| POST | `/api/tasks/{id}/approve` | 人工审批 | Day 15 |
| POST | `/api/rag/documents` | RAG 文档上传 + 异步流水线 | Day 22 |
| GET | `/api/rag/chunking/strategies` | 列出 7 种 chunking 策略 | Day 23 |
| POST | `/api/rag/chunking/preview` | 多策略并发对比预览 | Day 23 |

## 快速启动

### 方式 A · Docker 一键起（推荐，Day 21）

```bash
# 填好 .env（复制 .env.example 改 OPENAI_API_KEY / LANGFUSE_* 等）
cp .env.example .env

# 一行起全链路：postgres healthy → migrate exit 0 → app healthy
docker compose up -d --build

# 查看状态
docker compose ps
docker logs -f ai_agent_app

# 验证
curl http://localhost:8000/          # → {"status":"ok",...}
# 浏览器访问 http://localhost:8000/docs
```

编排顺序由 `service_completed_successfully` + `service_healthy` 保证：
- `postgres` 先起并通过 `pg_isready` 健康检查
- `migrate` 跑完 `alembic upgrade head` 退出码 0
- `app` 才开始启动、lifespan 自检 + MCP 预热

### 方式 B · 本地开发（直接跑在虚拟环境）

```bash
# 1. 安装依赖
uv sync

# 2. 起 PostgreSQL（Day 20 后的前置步骤，不是自动建表了）
docker compose up -d postgres

# 3. 执行数据库迁移（首次启动或 schema 变更后必做）
uv run alembic upgrade head
# Windows 启动时请使用项目虚拟环境，不要直接运行全局 uvicorn
# 正确示例：.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000

# 4. 启动应用（lifespan 会自检 alembic_version，没迁移直接 fail-fast）
uvicorn app.main:app --reload --port 8000

# 5. 访问 API 文档
# http://localhost:8000/docs
```

## 开发计划

| Day | 内容 | 补充（2026-04 行业更新） | 状态 |
|-----|------|--------------------------|------|
| Day 11 | 架构设计 + FastAPI 骨架 + 数据库 Schema | | Done |
| Day 12 | Research Agent + Writer Agent 实现 | | Done |
| Day 13 | Reviewer Agent + LangGraph 工作流编排 | | Done |
| Day 14 | MCP Server 正式版（RAG + Web 搜索） | + A2A 协议概念对比（MCP vs A2A 定位区分） | Done |
| Day 15 | Agent 记忆系统（checkpointer + store）+ HITL 真实 resume | + LangGraph v2 API（`interrupt` + `Command(resume=...)`）+ lifespan 预热 MCP | Done |
| Day 16 | 错误处理 + 并发优化 | 业务异常树 + tenacity 重试 + CircuitBreaker + asyncio.Semaphore + agent_runs 埋点 | Done |
| Day 17 | Langfuse 可观测 + Ragas 评估 + 后端冻结 | Langfuse SDK **v4**（2026-03 重构，propagate_attributes）；Ragas v0.4 ResponseRelevancy 改名；API 契约冻结 + diff | Done |
| Day 18 | 面试专项：框架横向对比 + 系统设计话术 | LangGraph vs OpenAI Agents SDK vs CrewAI；MCP vs A2A | Done |
| Day 19 | 评估面板 + 运行成本看板（前端补齐） | `/api/analytics/eval` + `/api/analytics/cost` 只读聚合；Token 明细外链 Langfuse | Done |
| Day 20 | 数据库生产化 | PR-1 PG + Alembic（同步） → PR-2 asyncpg 异步化 → PR-3 闭环文档；`docker-compose.yml` 起 pgvector:pg16 | Done |
| Day 21 | Docker 一键部署 | 多阶段 Dockerfile（builder/runtime）+ `.dockerignore` + compose 加 migrate/app 两个 service；`service_completed_successfully` 编排；非 root 用户 + healthcheck | Done |
| Day 22 | **生产级 RAG 基础设施 + 异步 Ingestion 流水线** | pgvector 4 张表（documents/chunks/jobs/dlq）+ HNSW 索引；多格式 parser（PDF/DOCX/MD/HTML/纯文本）+ 注册中心；4 阶段异步流水线 + DLQ；REST API 8 个接口 | Done |
| Day 23 | **RAG 7 种 Chunking 策略 + 对比 API** | ChunkingStrategy ABC + 注册中心；Token/Recursive/Markdown/Semantic/Parent-Child/Hierarchical/Late 七策略；`POST /api/rag/chunking/preview` 多策略并发预览；pytest 基建闭环（`pythonpath` 修复）；27/27 全绿 | Done |
| Day 24 | RAG 多路召回 v1 | Dense（pgvector）+ BM25（rank_bm25）+ RRF + 元数据 pre-filter | Done |
| Day 25 | RAG 5 种 Query 变换 | Rewrite + HyDE + Multi-Query + Self-Query + Step-Back | Done |
| Day 26 | RAG Reranker | Cross-Encoder bge-reranker-v2-m3 本地 + LLM Rerank 兜底 + A/B 路由 | Done |
| Day 27 | GraphRAG 上半场 | Neo4j 接入 / 实体抽取 / 关系抽取 / 子图存储 | Done |
| Day 28 | GraphRAG 下半场 | Community Detection / 子图检索 / Hybrid GraphRAG | Done |
| Day 29 | 高级 RAG 模式 | Self-RAG + CRAG + Adaptive Router + Agentic RAG | Done |
| Day 30 | RAG Generation 层 | Streaming Citation + Faithfulness 校验 + 上下文压缩 | Done |
| Day 31 | RAG 评估闭环工程化 | GT 半自动标注 + Ragas CI + A/B 框架 + GitHub Actions | Done |
| Day 32 | RAG 可观测 + 缓存 + 安全 + 多模态 | EmbeddingCache/SemanticCache + PIIFilter + RBAC + ImageEmbedder | Done |
| Day 33 | RAG 前端 1：文档管理 + Chunk 浏览 | DocumentList / ChunkExplorer / UploadProgress（SSE 进度）；后端新增 `GET /api/rag/jobs/{id}/stream` SSE 端点 | Done |
| Day 34 | RAG 前端 2：检索 Playground | RetrievalPlayground / StrategyCompareTable；Ctrl+Enter 快捷键；score 进度条；策略动态加载 | Done |
| Day 35 | RAG 前端 3：Chat UI + GraphRAG 可视化 | ChatStream / CitationPopover（split 安全渲染）/ GraphView SVG；FaithfulnessBadge | Done |
| Day 36 | RAG 前端 4：评估面板 + 成本看板 | EvalPanel / GTAnnotator / ABTest（Promise.all 并发对比）/ CostBoard；GT JSON 导出 | Done |
| Day 37 | RAG 部署联调 + 简历叙事 | 一键启动 + 8 个面试问答 + README 终稿 | Done |

## 面试要点

### Q: 介绍一下这个项目的架构？

核心是 **Supervisor 模式的多 Agent 系统**：
- FastAPI 提供 REST API + SSE 流式接口
- LangGraph StateGraph 编排 Agent 工作流（显式状态机，每步可暂停/恢复）
- MCP 协议封装工具（Web 搜索、RAG 检索），实现工具与 Agent 解耦
- SQLAlchemy ORM 持久化任务和产出，agent_runs 表提供可观测性

### Q: 为什么选 LangGraph 而不是 LangChain Agent 或 CrewAI？

- LangChain Agent：隐式循环，难以控制执行流程，不适合需要 HITL 的场景
- CrewAI：封装太重，底层不透明，面试讲不清原理（但社区最活跃，44.6k stars，支持 MCP + A2A）
- OpenAI Agents SDK：轻量 Pythonic，适合快速原型，但 Checkpoint/状态持久化不如 LangGraph 成熟
- LangGraph：显式状态机，每个节点是纯函数，支持 Checkpoint（暂停/恢复/时间旅行），HITL 是一等公民

### Q: MCP 和 A2A 有什么区别？

- **MCP（Model Context Protocol）**：Agent → Tool 的标准协议（Anthropic 主导），解决工具碎片化
- **A2A（Agent-to-Agent Protocol）**：Agent → Agent 的通信协议（Google 主导，Linux Foundation 托管），解决跨框架 Agent 互操作
- 两者互补：MCP 让 Agent 能调用工具，A2A 让不同框架的 Agent 能互相协作

### Q: 数据库为什么 Task 和 Article 分两张表？

职责分离 —— Task 是用户输入（创建后基本不变），Article 是 Agent 产出（频繁更新大文本字段）。
分表后列表查询不需要 JOIN 大文本，性能更好。也符合 CQRS 的思想（命令和查询分离）。

### Q: 后端为什么要异步化（asyncpg）？

FastAPI 自身是 async 栈，LangGraph 工具调用也是 async，原来用同步 SQLAlchemy 相当于每次 DB I/O 都吃一个线程。把主链路换成 `asyncpg` 驱动后：
- SSE 长连接不占线程池（一个 agent 流式输出可能几分钟）
- DB I/O 并发能力跟着 event loop 走，10 个并发请求不再互相排队
- 同步生态（Alembic、批处理脚本）保留 `psycopg v3` 驱动，运行时 `.replace("+asyncpg", "+psycopg")` 切换

关键坑：`async_sessionmaker` 必须加 `expire_on_commit=False`，否则 commit 后访问属性会隐式发 SELECT —— 异步里直接 `MissingGreenlet`。

### Q: 关联查询怎么避免 N+1？

两条路：
- 高频关系（如 `Task.article` 在详情页 90% 命中）→ 模型层 `lazy="selectin"`，默认就 eager load
- 偶发关系 → 具体查询里 `.options(selectinload(...))`

SELECT IN 的机制：先查主表拿 ID，再一条 `WHERE id IN (...)` 把关联数据一把捞回。N 次查询变 2 次。

### Q: Alembic 迁移在生产怎么用？

**不在应用进程里跑 `create_all`** —— 应用账号不应该有 DDL 权限。应用启动时只查 `alembic_version`，表不存在直接 fail-fast。
迁移由独立的 `migrate` 容器用运维账号跑 `alembic upgrade head`，跑完退出，app 才启动（靠 compose 的 `service_completed_successfully`）。

**踩过的坑**：PG 原生 ENUM 在 `drop_table` 时不会被一起 drop。autogenerate 的 downgrade 也不加 `DROP TYPE`。upgrade→downgrade→upgrade 第二次就炸。修法：人工在 baseline 的 downgrade 末尾补 `op.execute("DROP TYPE IF EXISTS ...")`。

### Q: SSE 流式接口的 session 管理有什么特殊？

`event_stream` 是 async generator，寿命可能几分钟；FastAPI 注入的 `db` session 在响应首字节后就可能被回收。
做法：在 stream 内需要写 DB 时显式新建独立会话：

```python
async with AsyncSessionLocal() as sub_db:
    ...
```

这样避免「借别人的锅」——主请求 session 已回收、stream 还在继续的场景。

### Q: Docker 部署的关键设计点？

1. **多阶段构建**：builder（uv sync + build-essential）→ runtime（只拷 venv + 源码 + curl）。runtime 没有编译工具，攻击面更小
2. **一次性迁移容器 + `service_completed_successfully`**：postgres healthy → migrate exit 0 → app 启动。启动顺序由 compose 语义保证，不是 sleep
3. **非 root 用户**：`USER app`；凡是运行时要写的目录（/app/data）都在镜像里预建 + chown
4. **healthcheck**：起 30s 预热 + 15s 间隔打 `/`，编排器能感知真实状态
5. **DATABASE_URL 在 compose 层 override**：容器里走内网 `postgres:5432`，不是宿主 `localhost:5433`

### Q: HITL 是怎么实现的？

用 LangGraph v2 API 的 `interrupt` + `Command(resume=...)`：
- 工作流执行到人工审批节点时 `interrupt({"review": result})`，LangGraph 会把状态冻结进 checkpointer
- 前端收到 SSE 事件，弹出审批 UI
- 用户点「通过」→ 后端 `POST /approve`，LangGraph 用 `Command(resume=user_input)` 从冻结点继续

Checkpoint 存在 PostgreSQL（`langgraph-checkpoint-postgres`），服务重启也能恢复。HITL 不是 LangGraph 的插件，是**一等公民**。

### Q: 多 Agent 之间的「记忆」怎么设计？

两层：
- **短期记忆（Checkpointer）**：每个线程的 state 快照，跨 interrupt/resume 复用。Key 是 `thread_id`
- **长期记忆（Store）**：跨会话的偏好/事实。比如用户说「这类稿件要活泼」，下次新任务 Writer agent 会读到这个 style_prefs

Checkpointer 是「这次任务的状态」，Store 是「我了解这个用户的什么」。分层避免把长期偏好和短期 state 混在一起。

### Q: 错误处理的分层？

三层：
1. **业务异常树**：自定义 `LLMError` / `MCPError` / `MCPUnavailable` 等类型，区分可重试 vs 立即失败
2. **重试层**：`tenacity` 装饰器按异常类型重试（网络错 3 次，超时 2 次，鉴权失败 0 次）
3. **熔断 + 限流**：LLM 连续失败打开 CircuitBreaker 跳过一段时间；`asyncio.Semaphore(10)` 防止 MCP 子进程被打爆

重点：`agent_runs` 表埋点每次 agent 执行的 status/duration/error，可观测性不只是日志，是可查询的结构化数据。

### Q: Research Agent 为什么放弃 ReAct，改并发工具调用？

原始 Day 14 是 ReAct：LLM 自主决定调 web_search 还是 rag，可能一来一回三四次。成本高、延迟高、还可能死循环。

Day 16 改成「固定并发 + 单次合成」：
- `asyncio.gather(web_search, rag_search, return_exceptions=True)` 并发跑
- 两路结果一把喂给 LLM，单次合成报告

取舍：牺牲了「LLM 自主选工具」的灵活性，换来可预测的延迟和成本。对**流程固定**的 agent 这是正确取舍；ReAct 适合工具多、调用次数不确定的 open-ended agent。

### Q: 可观测性怎么做的？

**Langfuse SDK v4**（2026-03 OTEL 重构）全链路 trace：
- 每次 agent 执行是一个 trace，节点是 span
- `propagate_attributes` 把 task_id / user_id 打到所有 span
- Token 消耗、延迟、错误率都能聚合
- Langfuse 挂了不拖主链路（`LANGFUSE_ENABLED` 熔断开关）

另外自建 `/api/analytics/cost` 聚合 DB 里的 `agent_runs`，前端看板 + 外链 Langfuse 看明细。两层一个给业务看（稳定）、一个给研发看（全）。

### Q: 评估（Ragas）怎么跑？

Ragas v0.4（2026 初 `ResponseRelevancy` 改名）跑三个核心指标：
- `ResponseRelevancy`：生成回答和 query 的相关性
- `Faithfulness`：回答是否「忠于」检索到的上下文（反幻觉）
- `ContextPrecision`：检索到的 context 里有用的比例

跑法：离线 CLI 读 `evaluations` 数据表、调 LLM 做评委、把结果写回 DB；前端 `/api/analytics/eval` 聚合展示。**评估和业务链路解耦**，不影响主流程性能。
