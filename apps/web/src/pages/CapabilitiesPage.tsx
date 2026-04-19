export function CapabilitiesPage() {
  return (
    <div className="page">
      <section className="page-hero">
        <div className="page-hero__copy">
          <p className="eyebrow eyebrow--accent">Pipeline Architecture · 技术架构</p>
          <h1 className="page-hero__title">
            可被审阅的推理链路
            <span className="page-hero__title-line">Modular by Design</span>
          </h1>
          <p className="page-hero__lede">
            中间产物按统一 schema 落盘，每个模块都可以被独立验证、替换或复算。
          </p>
          <p className="page-hero__sub">
            让推理图既能跑得动，也能被讲清楚。
          </p>
        </div>
        <div className="hero-panel">
          <span className="hero-panel__eyebrow">Operating Mode</span>
          <strong>实时与整段共用一条主链路</strong>
          <p className="hero-panel__lede">
            在线模式提供逐帧反馈，离线模式承接长样本；二者会汇入同一套时间对齐与报告生成阶段，确保结果在不同采集场景下保持可比。
          </p>
        </div>
      </section>

      <section className="page-section">
        <div className="page-section__heading">
          <div>
            <p className="eyebrow eyebrow--accent">End-to-End Pipeline</p>
            <h2>四段式能力链路</h2>
          </div>
          <p>每段输出按统一 schema 落盘，下一阶段以 schema 为契约，模块之间的耦合控制在数据层而不是代码层。</p>
        </div>
        <div className="timeline-rail timeline-rail--featured">
          <article className="timeline-card">
            <span className="timeline-card__num">01</span>
            <strong>视频接入与归档</strong>
            <em>输入层</em>
            <p>现场采集与上传素材统一进入会话工作目录；元数据按帧号、时间戳与编码格式建立索引。</p>
          </article>
          <article className="timeline-card">
            <span className="timeline-card__num">02</span>
            <strong>AU · MOL · 语音</strong>
            <em>模块层</em>
            <p>三条独立 pipeline 并行落盘原始结果，互不耦合，便于替换、升级或单独复算。</p>
          </article>
          <article className="timeline-card">
            <span className="timeline-card__num">03</span>
            <strong>时间窗融合</strong>
            <em>对齐层</em>
            <p>按窗口对各模态进行重采样、时间对齐与置信度融合，形成可被 LLM 引用的标准化事件流。</p>
          </article>
          <article className="timeline-card">
            <span className="timeline-card__num">04</span>
            <strong>知识约束推理</strong>
            <em>报告层</em>
            <p>LLM 在 FACS、心理量表与场景知识的硬约束下生成复核报告，关键结论均回链具体证据窗口。</p>
          </article>
        </div>
      </section>

      <section className="page-section">
        <div className="page-section__heading">
          <div>
            <p className="eyebrow eyebrow--accent">Graceful Degradation</p>
            <h2>语音不是硬依赖</h2>
          </div>
          <p>
            模态缺失时，系统会显式声明当前的分析路径，让阅读者清楚结论由哪些信号支撑。
          </p>
        </div>
        <div className="value-grid value-grid--featured">
          <article className="value-card">
            <span className="value-card__num">01</span>
            <strong>自动降级</strong>
            <em>无音轨</em>
            <p>采集段没有音频流时，推理图自动跳过语音节点，时间对齐与报告生成不会被阻塞。</p>
          </article>
          <article className="value-card">
            <span className="value-card__num">02</span>
            <strong>继续输出</strong>
            <em>无有效语音</em>
            <p>采到音频但识别不到可用语言时，系统会显式声明分析模式，避免误读为整次任务失败。</p>
          </article>
          <article className="value-card">
            <span className="value-card__num">03</span>
            <strong>透明可信</strong>
            <em>报告标注</em>
            <p>生成的报告会注明当前结论依赖哪些模态，让阅读者直接看到结论的支撑层级。</p>
          </article>
        </div>
      </section>
    </div>
  );
}
