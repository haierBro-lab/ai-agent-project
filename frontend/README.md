# Content Agent Platform · Frontend

> React + Vite + TypeScript + Tailwind CSS 构建的内容运营 Agent 平台前端。
> 对接 `app/` 目录下的 FastAPI 后端，覆盖 Phase 2 Day 11-18 全部核心能力。

---

## 功能清单

| 页面 | 路径 | 覆盖能力 |
|------|------|---------|
| 任务列表 | `/tasks` | 任务 CRUD（Day 11）+ 4 平台风格选择（Day 12）+ 状态徽章（状态机可视化） |
| 任务详情 | `/tasks/:id` | SSE 流式执行过程（Day 12）+ Writer 实时 token 流 + Reviewer 评分卡（Day 13）+ 人工审批面板（Day 15 HITL）+ Agent 执行日志（Day 16 埋点） |
| 运维面板 | `/ops` | CircuitBreaker 三态快照 + Semaphore 占用（Day 16 可观测） |

**差异化亮点**（这是别人简历里没有的）：
- **实时 SSE 流 + 实时 token 拼接**：面试时能让面试官看到 LLM 逐字"打字"
- **HITL 审批 UI**：审批面板展示 Reviewer 评分 + 自动反馈 JSON + 决策按钮（通过/打回+反馈）
- **运维健康面板**：CLOSED/OPEN/HALF_OPEN 状态可视化——体现工程素养

---

## 启动流程

### 前置要求
- Node.js 18+（推荐 20 LTS）
- 后端已启动（`uvicorn app.main:app --port 8000`）

### 本地开发

```bash
cd D:\ai_project2\agent-learning\ai-agent-project\frontend

# 安装依赖（第一次）
npm install
# 先用项目虚拟环境启动后端，不要直接用全局 uvicorn
# .\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000

# 启动 dev server（自动代理 /api 到 :8000）
npm run dev
# → 浏览器打开 http://localhost:5173
```

### 生产构建

```bash
npm run build     # 产物在 dist/
npm run preview   # 本地预览构建结果
```

可以把 `dist/` 里的内容放到 FastAPI 的 `app/static/` 目录下，或用 nginx 反代。

### 类型检查

```bash
npm run typecheck
```

---

## 目录结构

```
frontend/
├── index.html                    # Vite 入口
├── package.json
├── vite.config.ts                # /api 代理到后端 :8000
├── tailwind.config.js            # 品牌色（brand + accent）
├── tsconfig.json
└── src/
    ├── main.tsx                  # React 18 root + BrowserRouter
    ├── App.tsx                   # 顶部导航 + 路由
    ├── index.css                 # Tailwind + 全局样式
    ├── api.ts                    # fetch 封装 + SSE 工厂
    ├── types.ts                  # 后端契约 TS 类型（对齐 schemas.py）
    ├── components/
    │   ├── StatusBadge.tsx       # 任务状态 + 平台徽章
    │   ├── CreateTaskForm.tsx    # 创建任务表单（4 平台按钮组）
    │   └── ApprovalPanel.tsx     # HITL 审批面板（含草稿 + 评分 + 决策区）
    └── pages/
        ├── TaskListPage.tsx      # 首页：列表 + 创建
        ├── TaskDetailPage.tsx    # 详情：SSE 流 + 审批 + 日志
        └── OpsHealthPage.tsx     # 运维：Breaker + Semaphore 快照
```

---

## 关键技术决策

### 1. 为什么不用 axios / swr / tanstack-query？
数据层简单（7 个接口），`fetch` + 手写一个 `request<T>` 泛型包装器够用。引第三方库增加 bundle 体积 + 学习成本，对面试项目负收益。

### 2. 为什么 SSE 用浏览器原生 `EventSource` 而不是 `fetch + ReadableStream`？
`EventSource` 对 SSE 的 `event:` / `data:` 协议原生解析，断线自动重连。唯一的限制是只支持 GET 且无法自定义 header——本项目 `/stream` 无鉴权，正好契合。

### 3. 为什么独立 dev port (5173) 而不是和 FastAPI 同源？
开发时前后端解耦：FastAPI 专注业务逻辑，Vite 专注 HMR 热更新。通过 `vite.config.ts` 的 `proxy` 消除 CORS 问题。生产构建 `dist/` 后可以交给后端或 CDN 托管。

### 4. 为什么用 Tailwind 而不是 CSS-in-JS（styled-components / emotion）？
Tailwind 在源代码里直接可见样式，面试时让人一眼看懂"这个 UI 是怎么做的"——CSS-in-JS 有构建期宏魔法，不适合展示。

### 5. 为什么 React Router v6 而不是 Next.js / Remix？
纯 CSR SPA 足够，没 SEO / SSR 需求。Next.js 是"面向生产"的框架，对这个学习项目过重。

---

## SSE 事件协议（与后端对齐）

| 事件 | 数据结构 | 前端行为 |
|------|---------|---------|
| `status` | `{agent, message}` | 更新"执行节奏条" + 设置当前活跃 Agent |
| `token` | `{agent, content}` | 若 agent=writer 则拼进 streamingDraft，实现打字机效果 |
| `review` | `{score, revision_count, passed, message}` | 展示评分卡（绿/橙色按 passed） |
| `interrupt` | `{task_id, draft, review_score, ...}` | 触发审批面板渲染 |
| `done` | `{message, next_action, ...}` | 关闭 SSE 连接 + 刷新 task 详情 |
| `error` | `{message}` | 弹出错误提示 + 关闭 SSE |

---

## 面试演示动线（5 分钟）

1. **打开 `/tasks`** → 展示列表 + 新建任务（选"小红书" + 输入"AI Agent 入门"）
2. **进入详情页** → 点【启动工作流】
3. **SSE 流实时展示**：
   - 左栏看到 `[researcher] Research Agent 调研中...` → `[writer] Writer Agent 撰写中...`
   - 右栏看到文字一个一个"打字"出来
   - Reviewer 完成 → 评分卡（比如 6/10 → 橙色，会打回）
   - Writer 重写 → Reviewer 再评 → 可能 7/10 通过
4. **审批面板弹出** → 展示草稿 + 自动评分 + 两个决策按钮
   - 选【打回修改】填反馈"改成口语化" → 工作流再跑一轮
   - 选【通过】→ 状态变 approved，显示最终发布稿
5. **切换到 `/ops`** → 展示 CircuitBreaker 三态 + Semaphore 占用
   - 讲 30 秒"这块是 Day 16 的产出，生产级可观测"

---

## Phase 2 回顾表

| Day | 后端能力 | 前端映射 |
|-----|---------|---------|
| Day 11 | 任务 CRUD + 状态机 | `CreateTaskForm` + `StatusBadge` |
| Day 12 | Research + Writer Agent + SSE | `TaskDetailPage` 的 SSE 流 + 实时 token |
| Day 13 | Reviewer + 打回循环 | 评分卡 + 打回反馈区 |
| Day 14 | MCP 工程化 | （后端透明） |
| Day 15 | 原生 HITL + Type-safe API | `ApprovalPanel` + `next_action` 驱动 UI |
| Day 16 | 错误处理 + CircuitBreaker + Semaphore | `OpsHealthPage` |
| Day 17 | Langfuse + Ragas + 契约冻结 | 顶部"API Docs ↗"链接到 Swagger |
| Day 18 | 面试话术 + 选型对比 | `agent-learning/day18-interview-prep/` |
