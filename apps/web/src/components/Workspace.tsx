import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../lib/api";
import type {
  BundleData,
  JobResponse,
  KnowledgePayload,
  LivePreview,
  LiveSessionState,
  Segment,
  WorkspaceMode,
} from "../types";
import { KeyframePlayer } from "./KeyframePlayer";
import { SignalChart } from "./SignalChart";

interface WorkspaceProps {
  knowledge: KnowledgePayload | null;
}

interface WorkspaceSnapshot {
  mode?: WorkspaceMode;
  jobId?: string | null;
  language?: string;
}

const WORKSPACE_STORAGE_KEY = "micro_insight_workspace_v2";

type LanguageChoice = "auto" | "zh" | "en" | "mixed";

const LANGUAGE_OPTIONS: Array<{ value: LanguageChoice; label: string; hint: string; payload?: string }> = [
  { value: "auto", label: "自动识别", hint: "由 Whisper 自动判断主语言", payload: undefined },
  { value: "zh", label: "中文", hint: "强制按中文转写", payload: "zh" },
  { value: "en", label: "英文", hint: "强制按英文转写", payload: "en" },
  { value: "mixed", label: "中英混合", hint: "按段落自动切换中英", payload: "mixed" },
];

function languagePayload(value: LanguageChoice): string | undefined {
  return LANGUAGE_OPTIONS.find((item) => item.value === value)?.payload;
}

function parseTimestampToMs(token: string): number | null {
  if (!token) return null;
  const trimmed = token.trim();
  const colonParts = trimmed.split(":");
  if (colonParts.length === 1) {
    const value = Number.parseFloat(colonParts[0]);
    return Number.isFinite(value) ? value * 1000 : null;
  }
  let seconds = 0;
  for (let i = 0; i < colonParts.length; i += 1) {
    const num = Number.parseFloat(colonParts[i]);
    if (!Number.isFinite(num)) return null;
    seconds = seconds * 60 + num;
  }
  return seconds * 1000;
}

function parseTimeRangeToMs(range: string | undefined | null): { start: number; end: number } | null {
  if (!range) return null;
  const cleaned = range.replace(/秒/g, "").trim();
  const splitMatch = cleaned.match(/^(.+?)\s*[-~–到至]\s*(.+)$/);
  if (!splitMatch) return null;
  const start = parseTimestampToMs(splitMatch[1]);
  const end = parseTimestampToMs(splitMatch[2]);
  if (start === null || end === null) return null;
  return { start, end };
}

function progressLabel(value: number): string {
  if (!Number.isFinite(value) || value <= 0) return "0%";
  return `${Math.min(100, Math.round(value * 100))}%`;
}


function readWorkspaceSnapshot(): WorkspaceSnapshot {
  if (typeof window === "undefined") return {};
  try {
    const raw = window.localStorage.getItem(WORKSPACE_STORAGE_KEY);
    return raw ? (JSON.parse(raw) as WorkspaceSnapshot) : {};
  } catch {
    return {};
  }
}

function writeWorkspaceSnapshot(snapshot: WorkspaceSnapshot) {
  if (typeof window === "undefined") return;
  window.localStorage.setItem(WORKSPACE_STORAGE_KEY, JSON.stringify(snapshot));
}

function clearWorkspaceSnapshot() {
  if (typeof window === "undefined") return;
  window.localStorage.removeItem(WORKSPACE_STORAGE_KEY);
}

function formatAssessment(value: string | undefined) {
  if (value === "consistent") return "证据收敛 · 结论较稳";
  if (value === "conflict") return "证据冲突 · 需谨慎复核";
  return "证据不足 · 建议补样本";
}

function assessmentTone(value: string | undefined): "ok" | "warn" | "soft" {
  if (value === "consistent") return "ok";
  if (value === "conflict") return "warn";
  return "soft";
}

function formatJobStatus(value: JobResponse["status"] | undefined) {
  if (value === "completed") return "已完成";
  if (value === "failed") return "未完成";
  if (value === "running") return "推理进行中";
  return "排队中";
}

function formatModeLabel(mode: WorkspaceMode) {
  return mode === "live" ? "现场采集" : "上传素材";
}


export function Workspace({ knowledge }: WorkspaceProps) {
  const [mode, setMode] = useState<WorkspaceMode>("live");
  const [job, setJob] = useState<JobResponse | null>(null);
  const [bundleData, setBundleData] = useState<BundleData | null>(null);
  const [activeSegmentIndex, setActiveSegmentIndex] = useState(0);
  const [signalTab, setSignalTab] = useState<"mol" | "au" | "alignment">("mol");
  const [reportTab, setReportTab] = useState<"summary" | "evidence" | "counter" | "caveats">("summary");
  const [offlineFile, setOfflineFile] = useState<File | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [cameraStream, setCameraStream] = useState<MediaStream | null>(null);
  const [liveSession, setLiveSession] = useState<LiveSessionState | null>(null);
  const [livePreview, setLivePreview] = useState<LivePreview | null>(null);
  const [isBootingLive, setIsBootingLive] = useState(false);
  const [isStoppingLive, setIsStoppingLive] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [isHydrating, setIsHydrating] = useState(true);
  const [intakeCollapsed, setIntakeCollapsed] = useState(false);
  const [language, setLanguage] = useState<LanguageChoice>("auto");
  const [seekToken, setSeekToken] = useState(0);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const intervalRef = useRef<number | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recordedChunksRef = useRef<Blob[]>([]);
  const autoCollapsedJobRef = useRef<string | null>(null);

  const segments = bundleData?.fusion_segments?.segments ?? [];
  const activeSegment = segments[activeSegmentIndex] ?? null;
  const report = bundleData?.analysis_result ?? job?.result ?? null;
  const summary = bundleData?.session_summary;
  const voiceOnlyFallback = summary?.analysis_mode === "au_mol_only";
  const highlightedKnowledge = bundleData?.knowledge_brief?.topics ?? knowledge?.topics?.slice(0, 3) ?? [];
  const activeUtterance = activeSegment?.dialogue_context.utterances[0]?.text ?? null;
  const selectedFileName = offlineFile?.name ?? null;

  const playableVideoUrl = useMemo(() => {
    if (!job || job.status !== "completed") return null;
    return api.getJobVideoUrl(job.job_id);
  }, [job?.job_id, job?.status]);

  useEffect(() => {
    if (
      job?.job_id &&
      segments.length > 0 &&
      autoCollapsedJobRef.current !== job.job_id
    ) {
      autoCollapsedJobRef.current = job.job_id;
      setIntakeCollapsed(true);
    }
  }, [segments.length, job?.job_id]);

  useEffect(() => {
    if (!cameraStream || !videoRef.current) return;
    videoRef.current.srcObject = cameraStream;
  }, [cameraStream]);

  useEffect(() => {
    const snapshot = readWorkspaceSnapshot();
    if (snapshot.mode) {
      setMode(snapshot.mode);
    }
    if (snapshot.language && LANGUAGE_OPTIONS.some((item) => item.value === snapshot.language)) {
      setLanguage(snapshot.language as LanguageChoice);
    }

    async function hydrate() {
      if (!snapshot.jobId) {
        setIsHydrating(false);
        return;
      }
      try {
        const restoredJob = await api.getJob(snapshot.jobId);
        setJob(restoredJob);
        if (restoredJob.status === "completed") {
          const restoredBundle = await api.getBundleData(restoredJob.job_id);
          setBundleData(restoredBundle);
        }
      } catch (restoreError) {
        clearWorkspaceSnapshot();
        setError(restoreError instanceof Error ? restoreError.message : "恢复历史任务失败");
      } finally {
        setIsHydrating(false);
      }
    }

    void hydrate();
  }, []);

  useEffect(() => {
    writeWorkspaceSnapshot({ mode, jobId: job?.job_id ?? null, language });
  }, [mode, job?.job_id, language]);

  useEffect(() => {
    if (!job || (job.status !== "queued" && job.status !== "running")) return;

    const timer = window.setInterval(async () => {
      try {
        const next = await api.getJob(job.job_id);
        setJob(next);
        if (next.status === "completed") {
          try {
            const bundle = await api.getBundleData(next.job_id);
            setBundleData(bundle);
            setActiveSegmentIndex(0);
          } catch {
            setError(null);
          }
        }
      } catch (pollError) {
        setError(pollError instanceof Error ? pollError.message : "获取任务状态失败");
      }
    }, 1200);

    return () => window.clearInterval(timer);
  }, [job?.job_id, job?.status]);

  useEffect(() => {
    if (!job || job.status !== "completed" || bundleData) return;

    let disposed = false;
    const jobId = job.job_id;
    async function fetchBundle() {
      try {
        const bundle = await api.getBundleData(jobId);
        if (!disposed) {
          setBundleData(bundle);
          setActiveSegmentIndex(0);
          setError(null);
        }
      } catch {
        if (!disposed) {
          setError("报告已生成，正在同步页面数据...");
          window.setTimeout(() => {
            if (!disposed) {
              void fetchBundle();
            }
          }, 1200);
        }
      }
    }

    void fetchBundle();
    return () => {
      disposed = true;
    };
  }, [job, bundleData]);

  useEffect(() => {
    return () => {
      if (intervalRef.current) {
        window.clearInterval(intervalRef.current);
      }
      cameraStream?.getTracks().forEach((track) => track.stop());
    };
  }, [cameraStream]);

  async function submitOffline() {
    if (!offlineFile) return;
    try {
      setError(null);
      setBundleData(null);
      const created = await api.createOfflineJob(offlineFile, languagePayload(language));
      setJob(created);
      setActiveSegmentIndex(0);
    } catch (submitError) {
      setError(submitError instanceof Error ? submitError.message : "离线任务提交失败");
    }
  }

  async function bootLiveMode() {
    try {
      setIsBootingLive(true);
      setError(null);
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
      const session = await api.startLiveSession();
      setCameraStream(stream);
      setLiveSession(session);
      setLivePreview(null);
      recordedChunksRef.current = [];

      const recorder = new MediaRecorder(
        stream,
        MediaRecorder.isTypeSupported("video/webm;codecs=vp9,opus")
          ? { mimeType: "video/webm;codecs=vp9,opus" }
          : undefined,
      );
      mediaRecorderRef.current = recorder;
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          recordedChunksRef.current.push(event.data);
        }
      };
      recorder.start(1000);
      setIsRecording(true);

      intervalRef.current = window.setInterval(async () => {
        if (!videoRef.current || !canvasRef.current || !session.session_id) return;
        const video = videoRef.current;
        const canvas = canvasRef.current;
        if (!video.videoWidth || !video.videoHeight) return;
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.82));
        if (!blob) return;
        const preview = await api.pushLiveFrame(session.session_id, blob);
        setLivePreview(preview);
      }, 1200);
    } catch (bootError) {
      setError(bootError instanceof Error ? bootError.message : "在线采集启动失败");
    } finally {
      setIsBootingLive(false);
    }
  }

  async function stopLiveMode() {
    if (!liveSession?.session_id || !mediaRecorderRef.current) return;
    try {
      setIsStoppingLive(true);
      setError(null);
      if (intervalRef.current) {
        window.clearInterval(intervalRef.current);
        intervalRef.current = null;
      }

      const recorder = mediaRecorderRef.current;
      await new Promise<void>((resolve) => {
        recorder.onstop = () => resolve();
        recorder.stop();
      });

      const recording = new Blob(recordedChunksRef.current, { type: "video/webm" });
      const created = await api.finishLiveSession(liveSession.session_id, recording, languagePayload(language));
      setJob(created);
      setBundleData(null);
      setIsRecording(false);
      cameraStream?.getTracks().forEach((track) => track.stop());
      setCameraStream(null);
    } catch (stopError) {
      setError(stopError instanceof Error ? stopError.message : "在线采集结束失败");
    } finally {
      setIsStoppingLive(false);
    }
  }

  function handleJumpToSegment(segment: Segment) {
    const index = segments.findIndex((item) => item.segment_id === segment.segment_id);
    if (index >= 0) {
      setActiveSegmentIndex(index);
      setSeekToken((token) => token + 1);
    }
  }

  function findEvidenceTargetIndex(item: { segment_id?: string; time_range?: string }): number {
    if (item.segment_id) {
      const direct = segments.findIndex((segment) => segment.segment_id === item.segment_id);
      if (direct >= 0) return direct;
    }
    if (item.time_range) {
      const sameRange = segments.findIndex((segment) => segment.time_range === item.time_range);
      if (sameRange >= 0) return sameRange;
      const parsed = parseTimeRangeToMs(item.time_range);
      if (parsed) {
        let bestIndex = -1;
        let bestOverlap = 0;
        segments.forEach((segment, idx) => {
          const overlap = Math.max(
            0,
            Math.min(segment.t_end_ms, parsed.end) - Math.max(segment.t_start_ms, parsed.start),
          );
          if (overlap > bestOverlap) {
            bestOverlap = overlap;
            bestIndex = idx;
          }
        });
        if (bestIndex >= 0) return bestIndex;
      }
    }
    return -1;
  }

  function jumpToEvidenceTarget(item: { segment_id?: string; time_range?: string }) {
    const index = findEvidenceTargetIndex(item);
    if (index < 0) return;
    setActiveSegmentIndex(index);
    setSeekToken((token) => token + 1);
  }

  function resetWorkspace() {
    if (intervalRef.current) {
      window.clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    const recorder = mediaRecorderRef.current;
    if (recorder && recorder.state !== "inactive") {
      try {
        recorder.stop();
      } catch {
        /* ignore */
      }
    }
    mediaRecorderRef.current = null;
    recordedChunksRef.current = [];
    cameraStream?.getTracks().forEach((track) => track.stop());
    setCameraStream(null);
    setLiveSession(null);
    setLivePreview(null);
    setIsRecording(false);
    setIsBootingLive(false);
    setIsStoppingLive(false);
    setJob(null);
    setBundleData(null);
    setOfflineFile(null);
    setActiveSegmentIndex(0);
    setSignalTab("mol");
    setReportTab("summary");
    setError(null);
    setIntakeCollapsed(false);
    autoCollapsedJobRef.current = null;
    setSeekToken(0);
    clearWorkspaceSnapshot();
  }

  async function reloadBundle() {
    if (!job?.job_id) return;
    try {
      const refreshed = await api.getJob(job.job_id);
      setJob(refreshed);
      if (refreshed.status === "completed") {
        const bundle = await api.getBundleData(refreshed.job_id);
        setBundleData(bundle);
        setActiveSegmentIndex(0);
        setError(null);
      }
    } catch (reloadError) {
      setError(reloadError instanceof Error ? reloadError.message : "重新加载结果失败");
    }
  }

  const focusTone = assessmentTone(activeSegment?.fusion_scores.global_assessment);

  return (
    <section className="workspace-page">
      <header className="ws-hero">
        <div className="ws-hero__copy">
          <p className="eyebrow eyebrow--accent">Review Console · 复核工作台</p>
          <h1 className="ws-hero__title">
            视频证据
            <span className="ws-hero__title-sep">·</span>模型信号
            <span className="ws-hero__title-sep">·</span>复核报告
            <span className="ws-hero__title-line">在一个画面里完成全部复看。</span>
          </h1>
          <p className="ws-hero__lede">
            左侧时间窗、中央复看舱、右侧 LLM 报告三视联动；任务恢复、模式切换与语言识别均不打断节奏。
          </p>
          <p className="ws-hero__sub">
            无论现场录制还是上传素材，所有任务都落入同一个工作目录，可被搜索、复看、整包导出。
          </p>
          <ul className="ws-hero__chips" aria-label="工作台能力">
            <li>
              <span className="ws-hero__chip-num">01</span>
              <strong>时间窗证据</strong>
              <em>精准到秒的复看坐标</em>
            </li>
            <li>
              <span className="ws-hero__chip-num">02</span>
              <strong>跨模态对齐</strong>
              <em>AU · MOL · 语音同框呈现</em>
            </li>
            <li>
              <span className="ws-hero__chip-num">03</span>
              <strong>可复核报告</strong>
              <em>每条结论都能溯源</em>
            </li>
          </ul>
        </div>
        <aside className="ws-hero__panel">
          <header className="ws-hero__panel-head">
            <span className="ws-hero__panel-eyebrow">Session Snapshot</span>
            <strong>当前任务概览</strong>
          </header>
          <dl className="ws-hero__panel-list">
            <div className="ws-hero__panel-row">
              <dt>采集方式</dt>
              <dd>{formatModeLabel(mode)}</dd>
            </div>
            <div className="ws-hero__panel-row">
              <dt>任务进度</dt>
              <dd>{isHydrating ? "正在恢复" : job ? formatJobStatus(job.status) : "等待任务"}</dd>
            </div>
            <div className="ws-hero__panel-row">
              <dt>任务编号</dt>
              <dd className="ws-hero__panel-id">{job?.job_id ?? "尚未生成"}</dd>
            </div>
          </dl>
          <p className="ws-hero__panel-note">
            {voiceOnlyFallback
              ? "本次会话未识别到有效语音，系统已自动切换为 AU + MOL 推理路径，结论支撑层级会在报告中显式标注。"
              : job?.message ?? "切换页面后会自动恢复最近一次任务，无需手动续传或重新上传素材。"}
          </p>
        </aside>
      </header>

      <section className="ws-toolbar surface">
        <div className="ws-toolbar__row">
          <div className="mode-switch" role="tablist" aria-label="工作模式">
            <button
              className={mode === "live" ? "mode-switch__button is-active" : "mode-switch__button"}
              onClick={() => setMode("live")}
            >
              现场采集
            </button>
            <button
              className={mode === "offline" ? "mode-switch__button is-active" : "mode-switch__button"}
              onClick={() => setMode("offline")}
            >
              上传素材
            </button>
          </div>
          <div className="ws-toolbar__meta">
            <span className={`tone-chip tone-chip--${focusTone}`}>
              {report ? formatAssessment(report.global_assessment) : "等待报告"}
            </span>
            <span className="ws-toolbar__hint">
              {bundleData
                ? `已沉淀 ${segments.length} 个时间窗证据，可在左侧逐个复看`
                : "任务完成后，视频与时间窗证据会自动展开到此工作台。"}
            </span>
          </div>
          <div className="ws-toolbar__actions">
            {job && job.status !== "completed" && (
              <button type="button" className="ws-toolbar__toggle" onClick={reloadBundle}>
                立即刷新进度
              </button>
            )}
            {job && job.status === "completed" && (
              <button type="button" className="ws-toolbar__toggle" onClick={reloadBundle}>
                重新载入报告
              </button>
            )}
            <button
              type="button"
              className="ws-toolbar__toggle"
              onClick={() => setIntakeCollapsed((prev) => !prev)}
            >
              {intakeCollapsed ? "展开采集面板" : "收起采集面板"}
            </button>
            <button
              type="button"
              className="ws-toolbar__toggle ws-toolbar__toggle--primary"
              onClick={resetWorkspace}
            >
              开启新会话
            </button>
          </div>
        </div>

        {job && job.status !== "completed" && job.status !== "failed" && (
          <div className="ws-toolbar__progress" role="status" aria-live="polite">
            <div className="ws-toolbar__progress-meta">
              <span className="ws-toolbar__progress-status">
                <span className="ws-toolbar__progress-dot" /> {formatJobStatus(job.status)}
              </span>
              <span className="ws-toolbar__progress-message">
                {job.message ?? "推理服务正在按阶段执行，请稍候"}
              </span>
              <strong className="ws-toolbar__progress-pct">{progressLabel(job.progress)}</strong>
            </div>
            <div className="ws-toolbar__progress-bar">
              <div
                className="ws-toolbar__progress-fill"
                style={{ width: progressLabel(job.progress) }}
              />
            </div>
          </div>
        )}
        {job && job.status === "failed" && (
          <div className="ws-toolbar__progress ws-toolbar__progress--error" role="alert">
            <div className="ws-toolbar__progress-meta">
              <span className="ws-toolbar__progress-status">本次任务未能完成</span>
              <span className="ws-toolbar__progress-message">{job.message ?? "请查看后端日志，确认问题后重新发起会话"}</span>
            </div>
          </div>
        )}
      </section>

      {!intakeCollapsed && (
        <section className="ws-intake surface">
          <header className="ws-intake__header">
            <div>
              <h3>{mode === "live" ? "现场采集" : "素材上传"}</h3>
              <p>
                {mode === "live"
                  ? "摄像头实时输出 AU 与 MOL 推理预览；结束录制后自动进入整段对齐与报告生成。"
                  : "支持单段长视频；文件名与最近任务进度会保留在浏览器中，便于跨页面继续复看。"}
              </p>
            </div>
            <span className={`tone-chip tone-chip--${focusTone}`}>
              {report ? formatAssessment(report.global_assessment) : "等待报告"}
            </span>
          </header>

          <div className="ws-intake__language">
            <div className="ws-intake__language-head">
              <span className="ws-intake__language-label">语音识别语言</span>
              <span className="muted-copy">
                {LANGUAGE_OPTIONS.find((opt) => opt.value === language)?.hint}
              </span>
            </div>
            <div className="ws-intake__language-options" role="tablist" aria-label="视频语言">
              {LANGUAGE_OPTIONS.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  role="tab"
                  aria-selected={language === opt.value}
                  className={
                    language === opt.value
                      ? "ws-intake__language-pill is-active"
                      : "ws-intake__language-pill"
                  }
                  onClick={() => setLanguage(opt.value)}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {mode === "live" ? (
            <div className="ws-intake__grid">
              <div className="capture-view">
                <video ref={videoRef} autoPlay muted playsInline className="capture-view__video" />
                <canvas ref={canvasRef} hidden />
                {!cameraStream && (
                  <div className="capture-view__overlay">
                    授权摄像头与麦克风后即可开始；所有数据保留在本地服务，不会回传外部。
                  </div>
                )}
                {isRecording && <div className="capture-view__rec">REC</div>}
              </div>
              <div className="capture-controls">
                <div className="capture-controls__group">
                  <span>采集状态</span>
                  <strong>{isRecording ? "正在录制" : "待启动"}</strong>
                </div>
                <div className="capture-controls__group">
                  <span>最近一帧</span>
                  <strong>{livePreview ? `${livePreview.timestamp_ms} ms 已推理` : "等待首帧"}</strong>
                </div>
                <div className="capture-controls__group">
                  <span>实时 MOL 标签</span>
                  <strong>{livePreview?.mol.pred_label ?? "—"}</strong>
                </div>
                <div className="capture-controls__actions">
                  <button
                    className="button button--primary"
                    disabled={isBootingLive || isRecording}
                    onClick={bootLiveMode}
                  >
                    {isBootingLive ? "正在启动…" : "开始现场采集"}
                  </button>
                  <button
                    className="button button--ghost"
                    disabled={!isRecording || isStoppingLive}
                    onClick={stopLiveMode}
                  >
                    {isStoppingLive ? "正在收尾…" : "结束录制并生成报告"}
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <div className="ws-intake__grid">
              <label className={selectedFileName ? "upload-field is-selected" : "upload-field"}>
                <span className="upload-field__title">
                  {selectedFileName ? "已选择素材" : "拖入或点击选择视频文件"}
                </span>
                <strong>{selectedFileName ?? "支持 mp4 / mov / webm"}</strong>
                <p>
                  {selectedFileName
                    ? "确认后即可进入整段对齐与报告生成"
                    : "上传后会依次生成标准化结果、跨模态对齐与可复核报告。"}
                </p>
                <input
                  type="file"
                  accept="video/*"
                  onChange={(event) => {
                    const file = event.target.files?.[0] ?? null;
                    setOfflineFile(file);
                  }}
                />
              </label>
              <div className="capture-controls">
                <div className="capture-controls__group">
                  <span>当前素材</span>
                  <strong>{selectedFileName ?? "尚未选择文件"}</strong>
                </div>
                <p className="muted-copy">
                  已提交的任务会跨页面自动恢复；未提交的本地文件因浏览器安全策略不会保留在 localStorage。
                </p>
                <div className="capture-controls__actions">
                  <button
                    className="button button--primary"
                    disabled={!offlineFile}
                    onClick={submitOffline}
                  >
                    开始整段分析
                  </button>
                  <button
                    className="button button--ghost"
                    disabled={!offlineFile}
                    onClick={() => setOfflineFile(null)}
                  >
                    重新选择
                  </button>
                </div>
              </div>
            </div>
          )}
        </section>
      )}

      <section className="ws-stage">
        <aside className="ws-stage__selector surface">
          <header className="ws-stage__selector-head">
            <div>
              <p className="eyebrow eyebrow--soft">证据时间轴</p>
              <h3>选择关键时间窗</h3>
            </div>
            <span className="ws-stage__selector-count">共 {segments.length} 段</span>
          </header>
          {segments.length === 0 ? (
            <p className="muted-copy">分析完成后，每个时间窗会自动列在这里，点击即可同步播放与右侧报告联动。</p>
          ) : (
            <ul className="ws-stage__selector-list">
              {segments.map((segment, index) => {
                const tone = assessmentTone(segment.fusion_scores.global_assessment);
                const isActive = index === activeSegmentIndex;
                return (
                  <li key={segment.segment_id}>
                    <button
                      type="button"
                      className={`ws-stage__selector-item ws-stage__selector-item--${tone} ${
                        isActive ? "is-active" : ""
                      }`}
                      onClick={() => {
                        setActiveSegmentIndex(index);
                        setSeekToken((token) => token + 1);
                      }}
                    >
                      <span className="ws-stage__selector-id">{segment.segment_id}</span>
                      <strong>{segment.time_range}</strong>
                      <span className="ws-stage__selector-meta">
                        {segment.mol_signals.top1_label} · 证据 {segment.fusion_scores.evidence_strength}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </aside>

        <div className="ws-stage__main">
          <article className="ws-stage__player surface">
            <header className="ws-stage__player-header">
              <div>
                <p className="eyebrow eyebrow--soft">关键帧复看舱</p>
                <h2>慢放、循环、按帧步进 —— 把每条证据看到位</h2>
              </div>
              <div className="ws-stage__player-meta">
                <span>分析路径</span>
                <strong>{summary?.analysis_mode === "au_mol_only" ? "AU + MOL（无语音）" : "多模态融合"}</strong>
              </div>
            </header>
            <KeyframePlayer
              videoSrc={playableVideoUrl}
              segments={segments}
              activeSegment={activeSegment}
              seekToken={seekToken}
              onSeekSegment={handleJumpToSegment}
            />
            <footer className="ws-stage__player-foot">
              <span>视频源：从任务工作目录 00_input/ 自动加载，优先采用 mp4 以保证逐帧可寻址。</span>
              {playableVideoUrl ? (
                <a className="ws-link" href={playableVideoUrl} target="_blank" rel="noreferrer">
                  在新标签页打开原始视频 ↗
                </a>
              ) : null}
            </footer>
          </article>

          <aside className="ws-stage__focus surface">
            <header className="ws-stage__focus-header">
              <div>
                <p className="eyebrow eyebrow--soft">当前时间窗细节</p>
                <h3>{activeSegment?.time_range ?? "等待时间窗"}</h3>
              </div>
              <span className={`tone-chip tone-chip--${focusTone}`}>
                {activeSegment ? formatAssessment(activeSegment.fusion_scores.global_assessment) : "等待结果"}
              </span>
            </header>

            {activeSegment ? (
              <div className="ws-focus__grid">
                <div className="ws-focus__row">
                  <span>面部动作单元</span>
                  <strong>
                    {activeSegment.au_signals.active_aus.map((item) => item.au).slice(0, 4).join(" · ") ||
                      "未检测到稳定 AU"}
                  </strong>
                  <p>有效检出比例 {activeSegment.au_signals.quality.success_ratio}</p>
                </div>
                <div className="ws-focus__row">
                  <span>情绪标签 (MOL)</span>
                  <strong>{activeSegment.mol_signals.top1_label}</strong>
                  <p>
                    平均概率 {activeSegment.mol_signals.top1_prob_mean} · 峰值{" "}
                    {activeSegment.mol_signals.top1_prob_peak}
                  </p>
                </div>
                <div className="ws-focus__row">
                  <span>语音上下文</span>
                  <strong>{activeSegment.dialogue_context.transcript_status ?? "unknown"}</strong>
                  <p>{activeUtterance ?? "本时间窗没有可识别语音内容。"}</p>
                </div>
                <div className="ws-focus__row">
                  <span>跨模态融合</span>
                  <strong>
                    证据强度 {activeSegment.fusion_scores.evidence_strength} · 一致性{" "}
                    {activeSegment.fusion_scores.cross_modal_agreement}
                  </strong>
                  <p>不确定度 {activeSegment.fusion_scores.uncertainty}</p>
                </div>
              </div>
            ) : (
              <p className="muted-copy">任务完成后，从左侧选择任一时间窗，这里会展开对应的 AU、MOL、语音与融合细节。</p>
            )}

            <div className="ws-focus__chips">
              {activeSegment?.au_signals.au_cooccurrence.map((item) => (
                <span key={item.pattern} className="chip chip--accent">
                  {item.pattern}
                </span>
              ))}
              {activeSegment?.dialogue_context.topic_tags.map((item) => (
                <span key={item} className="chip chip--muted">
                  {item}
                </span>
              ))}
              {!activeSegment && <span className="chip chip--muted">等待时间窗结果</span>}
            </div>
          </aside>
        </div>
      </section>

      <section className="ws-analytics">
        <article className="surface ws-analytics__signals">
          <header className="ws-analytics__header">
            <div>
              <p className="eyebrow eyebrow--soft">模态信号视图</p>
              <h3>当前时间窗内的 AU 强度 / MOL 概率 / 融合对齐</h3>
            </div>
            <div className="subtabs">
              <button
                className={signalTab === "mol" ? "subtabs__button is-active" : "subtabs__button"}
                onClick={() => setSignalTab("mol")}
              >
                MOL
              </button>
              <button
                className={signalTab === "au" ? "subtabs__button is-active" : "subtabs__button"}
                onClick={() => setSignalTab("au")}
              >
                AU
              </button>
              <button
                className={signalTab === "alignment" ? "subtabs__button is-active" : "subtabs__button"}
                onClick={() => setSignalTab("alignment")}
              >
                对齐
              </button>
            </div>
          </header>
          <SignalChart segment={activeSegment} tab={signalTab} />

          <div className="metric-grid">
            <article className="metric-card">
              <span>活跃 AU 数量</span>
              <strong>
                {livePreview?.au.active_aus.length ?? activeSegment?.au_signals.active_aus.length ?? 0}
              </strong>
            </article>
            <article className="metric-card">
              <span>主导情绪标签</span>
              <strong>
                {livePreview?.mol.pred_label ?? activeSegment?.mol_signals.top1_label ?? "等待结果"}
              </strong>
            </article>
            <article className="metric-card">
              <span>识别语音片段</span>
              <strong>
                {summary?.voice_summary.utterance_count ??
                  activeSegment?.dialogue_context.utterances.length ??
                  0}
              </strong>
            </article>
          </div>
        </article>

        <article className="surface ws-analytics__report">
          <header className="ws-analytics__header">
            <div>
              <p className="eyebrow eyebrow--soft">LLM 复核报告</p>
              <h3>
                {report ? formatAssessment(report.global_assessment) : "报告生成中"}
              </h3>
            </div>
            <div className="subtabs">
              <button
                className={reportTab === "summary" ? "subtabs__button is-active" : "subtabs__button"}
                onClick={() => setReportTab("summary")}
              >
                摘要
              </button>
              <button
                className={reportTab === "evidence" ? "subtabs__button is-active" : "subtabs__button"}
                onClick={() => setReportTab("evidence")}
              >
                关键证据
              </button>
              <button
                className={reportTab === "counter" ? "subtabs__button is-active" : "subtabs__button"}
                onClick={() => setReportTab("counter")}
              >
                反向证据
              </button>
              <button
                className={reportTab === "caveats" ? "subtabs__button is-active" : "subtabs__button"}
                onClick={() => setReportTab("caveats")}
              >
                注意事项
              </button>
            </div>
          </header>

          {!report && (
            <p className="muted-copy">
              报告完成后将依次展开整体判断、关键证据、反向证据与注意事项；任一条目均可点击回到对应时间窗。
            </p>
          )}

          {report && reportTab === "summary" && (
            <div className="ws-report__summary">
              <p>{report.executive_summary}</p>
              <div className="metric-grid metric-grid--soft">
                <article className="metric-card">
                  <span>证据强度均值</span>
                  <strong>{report.confidence_breakdown.evidence_strength_mean}</strong>
                </article>
                <article className="metric-card">
                  <span>跨模态一致性</span>
                  <strong>{report.confidence_breakdown.cross_modal_agreement_mean}</strong>
                </article>
                <article className="metric-card">
                  <span>整体不确定度</span>
                  <strong>{report.confidence_breakdown.uncertainty_mean}</strong>
                </article>
              </div>
              {report.follow_up?.length > 0 && (
                <div className="ws-report__followup">
                  <h4>建议的复核动作</h4>
                  <ul>
                    {report.follow_up.map((item) => (
                      <li key={item}>{item}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}

          {report && (reportTab === "evidence" || reportTab === "counter") && (
            <ul className="ws-report__list">
              {(reportTab === "evidence" ? report.key_evidence : report.counter_evidence).map((item) => {
                const targetIndex = findEvidenceTargetIndex(item);
                const isActive = targetIndex === activeSegmentIndex && targetIndex >= 0;
                const canJump = targetIndex >= 0;
                return (
                  <li
                    key={`${item.segment_id ?? "noid"}-${item.time_range ?? Math.random().toString(36)}`}
                    className={`ws-report__item${isActive ? " is-active" : ""}${canJump ? "" : " is-disabled"}`}
                    role={canJump ? "button" : undefined}
                    tabIndex={canJump ? 0 : -1}
                    onClick={() => {
                      if (canJump) jumpToEvidenceTarget(item);
                    }}
                    onKeyDown={(event) => {
                      if (!canJump) return;
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        jumpToEvidenceTarget(item);
                      }
                    }}
                  >
                    <div className="ws-report__item-head">
                      <span>{item.segment_id ?? "—"}</span>
                      <strong>{item.time_range ?? "未匹配到时间窗"}</strong>
                      <span className={`ws-report__jump${canJump ? "" : " is-disabled"}`}>
                        {canJump ? "回到该时间窗 ↗" : "暂无对应时间窗"}
                      </span>
                    </div>
                    <p>{item.observation ?? item.reason ?? "点击此条可回到对应的视频片段"}</p>
                    {item.interpretation && <p className="muted-copy">复核解读：{item.interpretation}</p>}
                    {item.modality_alignment && (
                      <p className="muted-copy">模态对齐：{item.modality_alignment}</p>
                    )}
                  </li>
                );
              })}
              {(reportTab === "evidence" ? report.key_evidence : report.counter_evidence).length === 0 && (
                <li className="ws-report__item ws-report__item--empty">
                  本次会话未识别到{reportTab === "evidence" ? "高强度证据" : "需要标注的反向证据"}。
                </li>
              )}
            </ul>
          )}

          {report && reportTab === "caveats" && (
            <div className="ws-report__caveats">
              <ul>
                {report.caveats.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>
          )}
        </article>
      </section>

      {highlightedKnowledge.length > 0 && (
        <section className="surface ws-knowledge">
          <header className="ws-knowledge__head">
            <div>
              <p className="eyebrow eyebrow--soft">报告引用的知识约束</p>
              <h3>本次推理被以下领域共识约束</h3>
            </div>
          </header>
          <div className="ws-knowledge__grid">
            {highlightedKnowledge.map((topic) => (
              <article key={topic.id} className="ws-knowledge__item">
                <strong>{topic.title_zh}</strong>
                <p>{topic.implications_zh}</p>
              </article>
            ))}
          </div>
        </section>
      )}

      {voiceOnlyFallback && (
        <div className="info-banner">
          本次任务未识别到有效语音内容，系统已自动按 AU + MOL 路径生成报告，结论支撑层级会在报告内显式标注。
        </div>
      )}
      {error && <div className="error-banner">{error}</div>}
    </section>
  );
}
