import type { KnowledgePayload } from "../types";

interface KnowledgePageProps {
  knowledge: KnowledgePayload | null;
}

export function KnowledgePage({ knowledge }: KnowledgePageProps) {
  const topics = knowledge?.topics ?? [];
  const alignment = knowledge?.product_alignment_zh ?? [];

  return (
    <div className="page">
      <section className="page-hero">
        <div className="page-hero__copy">
          <p className="eyebrow eyebrow--accent">Knowledge Center · 知识中枢</p>
          <h1 className="page-hero__title">
            受领域共识约束的推理
            <span className="page-hero__title-line">Knowledge as Constraint</span>
          </h1>
          <p className="page-hero__lede">
            FACS、心理学研究与产品场景知识被维护成结构化主题库，每次报告生成时按当前会话信号召回相关条目，作为 LLM 表达的硬约束。
          </p>
          <p className="page-hero__sub">
            知识在这里是工程组件 —— 控制模型的边界，让结论在缺乏支持时不会被夸大。
          </p>
        </div>
        <div className="hero-panel">
          <span className="hero-panel__eyebrow">Operating Principle</span>
          <strong>{knowledge?.title ?? "知识库正在加载"}</strong>
          <p className="hero-panel__lede">
            {knowledge?.disclaimer ??
              "接口连通后，主题列表会按当前会话动态裁剪，并随报告生成一同落盘以备复核。"}
          </p>
        </div>
      </section>

      <section className="page-section">
        <div className="page-section__heading">
          <div>
            <p className="eyebrow eyebrow--accent">Operating Principles</p>
            <h2>运行原则</h2>
          </div>
          <p>知识参与解释、不参与替代证据；其使用方式决定了系统的可控边界。</p>
        </div>
        <div className="knowledge-disclaimer">
          {alignment.length > 0 ? (
            <ul className="principle-list">
              {alignment.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          ) : (
            <p className="muted-copy">知识库对齐说明将在后端连通后展示。</p>
          )}
        </div>
      </section>

      <section className="page-section">
        <div className="page-section__heading">
          <div>
            <p className="eyebrow eyebrow--accent">Active Topics</p>
            <h2>当前可用主题</h2>
          </div>
          <p>由 AU 信号、MOL 标签与对话上下文动态召回，仅引入与当前会话相关的主题。</p>
        </div>
        <div className="knowledge-grid">
          {topics.map((topic) => (
            <article key={topic.id} className="knowledge-card">
              <span>{topic.title_zh}</span>
              <strong>{topic.summary_zh}</strong>
              <p>{topic.implications_zh}</p>
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}
