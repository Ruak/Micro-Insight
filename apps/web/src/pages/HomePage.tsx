import { NavLink } from "react-router-dom";
import type { KnowledgePayload } from "../types";

interface HomePageProps {
  knowledge: KnowledgePayload | null;
  health: "online" | "offline";
}

export function HomePage({ knowledge, health }: HomePageProps) {
  const topics = knowledge?.topics.slice(0, 3) ?? [];

  return (
    <div className="page">
      <section className="page-hero">
        <div className="page-hero__copy">
          <p className="eyebrow eyebrow--accent">Micro-Insight · 行为复核平台</p>
          <h1 className="page-hero__title">
            证据驱动的行为复核
            <span className="page-hero__title-line">Multimodal Insight · Built for Review</span>
          </h1>
          <p className="page-hero__lede">
            把面部动作、情绪信号与语音内容拆解为可对齐的时间窗，让每一条结论都能回到具体的视频片段。
          </p>
          <p className="page-hero__sub">
            不替代专业判断 —— 让专业判断拥有更完整的旁证。
          </p>
          <div className="hero-actions">
            <NavLink className="button button--primary" to="/workspace">
              打开复核工作台
            </NavLink>
            <NavLink className="button button--ghost" to="/capabilities">
              了解技术架构
            </NavLink>
          </div>
        </div>

        <div className="hero-panel">
          <span className="hero-panel__eyebrow">System Snapshot</span>
          <strong>{health === "online" ? "推理服务已就绪" : "当前仅前端可用"}</strong>
          <p className="hero-panel__lede">
            在线推理、离线分析与结构化报告共用同一条 pipeline，可在工作台内联呈现，也支持整包导出对接既有归档与审阅流程。
          </p>
          <div className="hero-metrics">
            <article className="hero-metric">
              <span>在线模式</span>
              <strong>实时反馈</strong>
              <em>逐帧 AU · MOL 推理</em>
            </article>
            <article className="hero-metric">
              <span>离线模式</span>
              <strong>整段复核</strong>
              <em>含语音对齐与情绪标签</em>
            </article>
            <article className="hero-metric">
              <span>复核报告</span>
              <strong>可被引用</strong>
              <em>每条结论附带证据时间窗</em>
            </article>
          </div>
        </div>
      </section>

      <section className="page-section">
        <div className="page-section__heading">
          <div>
            <p className="eyebrow eyebrow--accent">Why Micro-Insight</p>
            <h2>证据先于结论</h2>
          </div>
          <p>把推理过程拆开，把证据关系放在最前面。</p>
        </div>
        <div className="value-grid value-grid--featured">
          <article className="value-card">
            <span className="value-card__num">01</span>
            <strong>统一的工作台</strong>
            <p>
              现场录制与历史素材使用同一套语言对话证据，避免现场与复核之间的认知断层。
            </p>
          </article>
          <article className="value-card">
            <span className="value-card__num">02</span>
            <strong>可追溯的证据链</strong>
            <p>
              时间窗、信号曲线、报告结论与知识约束相互定位，单击即可在多视图之间互查，精度达到秒级。
            </p>
          </article>
          <article className="value-card">
            <span className="value-card__num">03</span>
            <strong>可对接的输出</strong>
            <p>
              所有中间产物与最终报告均按结构化格式落盘，便于纳入既有研究归档、合规审阅或下游分析流水线。
            </p>
          </article>
        </div>
      </section>

      <section className="page-section">
        <div className="page-section__heading">
          <div>
            <p className="eyebrow eyebrow--accent">From Capture to Report</p>
            <h2>四个入口 · 各取所需</h2>
          </div>
          <p>按工作角色组织信息层次，让不同岗位在合适的语境下读到自己关心的内容。</p>
        </div>
        <div className="timeline-rail timeline-rail--featured">
          <article className="timeline-card">
            <span className="timeline-card__num">01</span>
            <strong>采集 / 上传</strong>
            <em>工作台</em>
            <p>实时预览 AU 与 MOL 推理结果，结束录制或上传后无缝进入整段任务。</p>
          </article>
          <article className="timeline-card">
            <span className="timeline-card__num">02</span>
            <strong>模块与 pipeline</strong>
            <em>技术架构</em>
            <p>查看 AU、MOL、语音、对齐与报告生成的执行顺序与中间产物形态。</p>
          </article>
          <article className="timeline-card">
            <span className="timeline-card__num">03</span>
            <strong>解释边界</strong>
            <em>知识中枢</em>
            <p>把领域知识当作生成报告的硬约束，而非装饰性参考。</p>
          </article>
          <article className="timeline-card">
            <span className="timeline-card__num">04</span>
            <strong>辅助而非裁定</strong>
            <em>使用边界</em>
            <p>把适用场景、限制与责任划分提前讲清楚，让团队在引入前就达成共识。</p>
          </article>
        </div>
      </section>

      <section className="page-section">
        <div className="page-section__heading">
          <div>
            <p className="eyebrow eyebrow--accent">Knowledge Preview</p>
            <h2>知识参与解释 · 不替代证据</h2>
          </div>
          <p>每次报告生成时，系统会按当前会话的信号召回相关主题，把约束条件交给推理过程。</p>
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
