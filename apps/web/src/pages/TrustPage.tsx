export function TrustPage() {
  return (
    <div className="page">
      <section className="page-hero">
        <div className="page-hero__copy">
          <p className="eyebrow eyebrow--accent">Responsibility & Limits · 使用边界</p>
          <h1 className="page-hero__title">
            辅助而非裁定
            <span className="page-hero__title-line">Built for Reviewers, Not Judges</span>
          </h1>
          <p className="page-hero__lede">
            本系统是辅助证据生成器，对个体的判断、评估或决策都需要由合格人员审阅后再生效。
          </p>
          <p className="page-hero__sub">
            把限制写进界面 —— 它和功能一样重要。
          </p>
        </div>
        <div className="hero-panel">
          <span className="hero-panel__eyebrow">Working Principle</span>
          <strong>证据先行 · 结论靠后</strong>
          <p className="hero-panel__lede">
            界面上的高亮、强调与配色都不会把概率性线索包装成确定结论；视觉权重始终服务于证据复看，而不是结论说服。
          </p>
        </div>
      </section>

      <section className="page-section">
        <div className="page-section__heading">
          <div>
            <p className="eyebrow eyebrow--accent">System Boundaries</p>
            <h2>系统边界</h2>
          </div>
          <p>把适用范围与不适用范围公开陈述，作为接入前的共识。</p>
        </div>
        <div className="boundary-grid boundary-grid--featured">
          <article className="boundary-card">
            <span className="boundary-card__num">01</span>
            <strong>概率性线索</strong>
            <em>证据属性</em>
            <p>
              AU、MOL 与语言信号反映的是与某类反应相关的概率分布，不构成诊断、定性或最终判定。
            </p>
          </article>
          <article className="boundary-card">
            <span className="boundary-card__num">02</span>
            <strong>情境不可省略</strong>
            <em>场景依赖</em>
            <p>
              采集环境、任务设定、被试状态都会显著影响信号的可解释强度；脱离上下文使用单点片段会增加误读风险。
            </p>
          </article>
          <article className="boundary-card">
            <span className="boundary-card__num">03</span>
            <strong>服务复核流程</strong>
            <em>报告角色</em>
            <p>
              报告的目标是帮助专业人员定位重点片段、整理证据，而非给出不容质疑的判定结论。
            </p>
          </article>
        </div>
      </section>

      <section className="page-section">
        <div className="page-section__heading">
          <div>
            <p className="eyebrow eyebrow--accent">Recommended Use</p>
            <h2>建议的使用方式</h2>
          </div>
          <p>围绕"证据驱动的复核"组织流程，让自动化做擅长的事，把判断留给人。</p>
        </div>
        <div className="scenario-grid scenario-grid--featured">
          <article className="scenario-card">
            <span className="scenario-card__num">01</span>
            <strong>摘要驱动 · 证据回溯</strong>
            <em>复核工作流</em>
            <p>
              先用摘要锁定关注片段，再回到时间窗、信号曲线与原始视频做最终确认 —— 把模型当作搜索范围的缩窄器。
            </p>
          </article>
          <article className="scenario-card">
            <span className="scenario-card__num">02</span>
            <strong>共享同一份证据</strong>
            <em>团队协作</em>
            <p>
              把会话摘要、知识约束与关键时间窗作为整体交付，减少口头复述带来的偏差，让团队对齐到同一个版本。
            </p>
          </article>
          <article className="scenario-card">
            <span className="scenario-card__num">03</span>
            <strong>模块化扩展</strong>
            <em>持续迭代</em>
            <p>
              系统按模块、pipeline 与应用层分层组织，新增模型或行业知识无需重写工作台 —— 演进路径与产品语言同步生长。
            </p>
          </article>
        </div>
      </section>
    </div>
  );
}
