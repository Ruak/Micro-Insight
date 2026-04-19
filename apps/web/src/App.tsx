import { useEffect, useState } from "react";
import { HashRouter, NavLink, Navigate, Route, Routes } from "react-router-dom";
import { api } from "./lib/api";
import { CapabilitiesPage } from "./pages/CapabilitiesPage";
import { HomePage } from "./pages/HomePage";
import { KnowledgePage } from "./pages/KnowledgePage";
import { TrustPage } from "./pages/TrustPage";
import { WorkspacePage } from "./pages/WorkspacePage";
import type { KnowledgePayload } from "./types";

const navItems = [
  { to: "/", label: "产品" },
  { to: "/workspace", label: "工作台" },
  { to: "/capabilities", label: "技术架构" },
  { to: "/knowledge", label: "知识中枢" },
  { to: "/trust", label: "使用边界" },
];

export default function App() {
  const [knowledge, setKnowledge] = useState<KnowledgePayload | null>(null);
  const [health, setHealth] = useState<"online" | "offline">("offline");

  useEffect(() => {
    api.knowledge().then(setKnowledge).catch(() => undefined);
    api.health()
      .then(() => setHealth("online"))
      .catch(() => setHealth("offline"));
  }, []);

  return (
    <HashRouter>
      <div className="app-shell">
        <div className="notice-strip">
          <strong>辅助证据平台</strong>
          <span>所有输出均为可复核证据，结论需经合格人员审阅后方可用于决策或评估。</span>
        </div>

        <header className="topbar">
          <NavLink className="brand" to="/">
            Micro-<span>Insight</span>
          </NavLink>

          <nav className="topbar__nav" aria-label="主导航">
            {navItems.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === "/"}
                className={({ isActive }) => (isActive ? "topbar__link is-active" : "topbar__link")}
              >
                {item.label}
              </NavLink>
            ))}
          </nav>

          <div className="topbar__status">
            <span className={health === "online" ? "pill pill--success" : "pill pill--warning"}>
              {health === "online" ? "推理服务已就绪" : "推理服务离线"}
            </span>
            <NavLink className="button button--ghost button--nav" to="/workspace">
              打开工作台
            </NavLink>
          </div>
        </header>

        <main className="page-main">
          <Routes>
            <Route path="/" element={<HomePage knowledge={knowledge} health={health} />} />
            <Route path="/workspace" element={<WorkspacePage knowledge={knowledge} />} />
            <Route path="/capabilities" element={<CapabilitiesPage />} />
            <Route path="/knowledge" element={<KnowledgePage knowledge={knowledge} />} />
            <Route path="/trust" element={<TrustPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </main>

        <footer className="site-footer">
          <p>Micro-Insight · 多模态行为复核平台 — 让每一段反应，都能被严肃地复看。</p>
        </footer>
      </div>
    </HashRouter>
  );
}
