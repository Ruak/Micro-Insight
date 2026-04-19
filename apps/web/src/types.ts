export type JobStatus = "queued" | "running" | "completed" | "failed";
export type WorkspaceMode = "live" | "offline";

export interface ArtifactPaths {
  workspace_dir: string;
  input_video?: string | null;
  manifest?: string | null;
  session_summary?: string | null;
  fusion_segments?: string | null;
  knowledge_brief?: string | null;
  analysis_result?: string | null;
  analysis_report?: string | null;
}

export interface JobResponse {
  job_id: string;
  kind: "offline" | "live-finalize";
  status: JobStatus;
  message?: string | null;
  progress: number;
  artifacts: ArtifactPaths;
  result?: AnalysisResult | null;
}

export interface LivePreview {
  timestamp_ms: number;
  au: {
    success: boolean;
    active_aus: Array<Record<string, string | number>>;
  };
  mol: {
    pred_idx: number;
    pred_label: string;
    pred_score: number;
    distribution: Record<string, number>;
    buffer_fill: number;
    buffer_ready: boolean;
  };
}

export interface LiveSessionState {
  session_id: string;
  status: "recording" | "stopped";
  started_at: string;
  frames_processed: number;
  preview?: LivePreview | null;
  final_job_id?: string | null;
}

export interface KnowledgeReference {
  title?: string;
  url?: string;
  note_zh?: string;
  [key: string]: unknown;
}

export interface KnowledgeTopic {
  id: string;
  title_zh: string;
  summary_zh: string;
  implications_zh: string;
  references: KnowledgeReference[];
}

export interface KnowledgePayload {
  title: string;
  disclaimer: string;
  product_alignment_zh: string[];
  topics: KnowledgeTopic[];
}

export interface Segment {
  segment_id: string;
  time_range: string;
  t_start_ms: number;
  t_end_ms: number;
  analysis_mode?: "multimodal" | "au_mol_only";
  au_signals: {
    active_aus: Array<{
      au: string;
      int_mean: number;
      int_peak: number;
      cls_mean: number;
      delta_mean: number;
    }>;
    au_cooccurrence: Array<{ pattern: string; support: number }>;
    quality: { success_ratio: number; dropped_frames: number };
  };
  mol_signals: {
    top1_label: string;
    top1_prob_mean: number;
    top1_prob_peak: number;
    entropy_mean: number;
    valid_ratio: number;
  };
  dialogue_context: {
    language?: string;
    transcript_status?: string;
    utterances: Array<{
      t_start_ms: number;
      t_end_ms: number;
      text: string;
      confidence?: number;
    }>;
    topic_tags: string[];
  };
  fusion_scores: {
    evidence_strength: number;
    cross_modal_agreement: number;
    uncertainty: number;
    global_assessment: "consistent" | "inconclusive" | "conflict";
  };
}

export interface SessionSummary {
  session_id: string;
  analysis_mode?: "multimodal" | "au_mol_only";
  voice_available?: boolean;
  source_video: {
    name: string;
    duration_sec: number;
  };
  au_summary: {
    rows: number;
    success_rows: number;
  };
  mol_summary: {
    rows: number;
    valid_rows: number;
  };
  voice_summary: {
    transcript_status: string;
    utterance_count: number;
    language: string;
    audio_stream_detected?: boolean;
  };
  segment_count: number;
}

export interface AnalysisEvidence {
  segment_id: string;
  time_range: string;
  observation?: string;
  interpretation?: string;
  modality_alignment?: string;
  confidence?: number;
  reason?: string;
}

export interface AnalysisResult {
  global_assessment: "consistent" | "inconclusive" | "conflict";
  executive_summary: string;
  confidence_breakdown: {
    evidence_strength_mean: number;
    cross_modal_agreement_mean: number;
    uncertainty_mean: number;
  };
  key_evidence: AnalysisEvidence[];
  counter_evidence: AnalysisEvidence[];
  caveats: string[];
  follow_up: string[];
}

export interface BundleData {
  session_summary: SessionSummary | null;
  fusion_segments: { segments: Segment[] } | null;
  knowledge_brief: KnowledgePayload | null;
  analysis_result: AnalysisResult | null;
  analysis_report: string | null;
}
