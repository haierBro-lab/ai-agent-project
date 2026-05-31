import { NavLink, Route, Routes, Navigate } from "react-router-dom";
import TaskListPage from "./pages/TaskListPage";
import TaskDetailPage from "./pages/TaskDetailPage";
import OpsHealthPage from "./pages/OpsHealthPage";
import EvaluationPage from "./pages/EvaluationPage";
import CostPage from "./pages/CostPage";
import MemoryPage from "./pages/MemoryPage";
import RagDocumentPage from "./pages/RagDocumentPage";
import RagPlaygroundPage from "./pages/RagPlaygroundPage";
import RagChatPage from "./pages/RagChatPage";
import RagEvalPage from "./pages/RagEvalPage";

export default function App() {
  return (
    <div className="min-h-full flex flex-col">
      <Header />
      <main className="flex-1 max-w-6xl w-full mx-auto px-4 py-6">
        <Routes>
          <Route path="/" element={<Navigate to="/tasks" replace />} />
          <Route path="/tasks" element={<TaskListPage />} />
          <Route path="/tasks/:id" element={<TaskDetailPage />} />
          <Route path="/ops" element={<OpsHealthPage />} />
          <Route path="/eval" element={<EvaluationPage />} />
          <Route path="/cost" element={<CostPage />} />
          <Route path="/memories" element={<MemoryPage />} />
          {/* Day 33-36：RAG 前端 */}
          <Route path="/rag" element={<RagDocumentPage />} />
          <Route path="/rag/playground" element={<RagPlaygroundPage />} />
          <Route path="/rag/chat" element={<RagChatPage />} />
          <Route path="/rag/eval" element={<RagEvalPage />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </main>
      <Footer />
    </div>
  );
}

function Header() {
  const linkBase =
    "px-3 py-1.5 rounded-md text-sm font-medium transition-colors";
  const activeClass = "bg-accent-500 text-white";
  const idleClass = "text-brand-100 hover:bg-brand-700";
  return (
    <header className="bg-brand-900 text-white shadow-md">
      <div className="max-w-6xl mx-auto px-4 h-14 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="text-accent-500 text-xl">◆</span>
          <span className="text-lg font-semibold tracking-wide">
            Content Agent Platform
          </span>
          <span className="text-xs text-brand-100 ml-2 hidden md:inline">
            LangGraph · MCP · RAG · Langfuse
          </span>
        </div>
        <nav className="flex items-center gap-2 flex-wrap">
          <NavLink
            to="/tasks"
            className={({ isActive }) =>
              `${linkBase} ${isActive ? activeClass : idleClass}`
            }
          >
            任务
          </NavLink>
          {/* RAG 导航组 */}
          <NavLink
            to="/rag"
            end
            className={({ isActive }) =>
              `${linkBase} ${isActive ? activeClass : idleClass}`
            }
          >
            文档
          </NavLink>
          <NavLink
            to="/rag/playground"
            className={({ isActive }) =>
              `${linkBase} ${isActive ? activeClass : idleClass}`
            }
          >
            检索
          </NavLink>
          <NavLink
            to="/rag/chat"
            className={({ isActive }) =>
              `${linkBase} ${isActive ? activeClass : idleClass}`
            }
          >
            对话
          </NavLink>
          <NavLink
            to="/rag/eval"
            className={({ isActive }) =>
              `${linkBase} ${isActive ? activeClass : idleClass}`
            }
          >
            RAG 评估
          </NavLink>
          <NavLink
            to="/eval"
            className={({ isActive }) =>
              `${linkBase} ${isActive ? activeClass : idleClass}`
            }
          >
            评估
          </NavLink>
          <NavLink
            to="/cost"
            className={({ isActive }) =>
              `${linkBase} ${isActive ? activeClass : idleClass}`
            }
          >
            成本
          </NavLink>
          <NavLink
            to="/memories"
            className={({ isActive }) =>
              `${linkBase} ${isActive ? activeClass : idleClass}`
            }
          >
            记忆
          </NavLink>
          <NavLink
            to="/ops"
            className={({ isActive }) =>
              `${linkBase} ${isActive ? activeClass : idleClass}`
            }
          >
            运维
          </NavLink>
          <a
            href="http://localhost:8000/docs"
            target="_blank"
            rel="noreferrer"
            className={`${linkBase} ${idleClass}`}
            title="FastAPI Swagger 文档"
          >
            API ↗
          </a>
        </nav>
      </div>
    </header>
  );
}

function Footer() {
  return (
    <footer className="bg-white border-t border-brand-100 py-4">
      <div className="max-w-6xl mx-auto px-4 text-xs text-brand-500 flex justify-between">
        <span>
          Phase 2 · Day 11-36 · Supervisor Agent + 生产级 RAG（多路召回 / GraphRAG / 评估闭环 / 前端全栈）
        </span>
        <span className="hidden md:inline">
          React · Vite · TypeScript · Tailwind
        </span>
      </div>
    </footer>
  );
}

function NotFound() {
  return (
    <div className="text-center py-24">
      <h1 className="text-3xl font-bold text-brand-700">404</h1>
      <p className="text-brand-500 mt-2">页面不存在</p>
    </div>
  );
}
