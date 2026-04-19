from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


Assessment = Literal["consistent", "inconclusive", "conflict"]
JobStatus = Literal["queued", "running", "completed", "failed"]
JobKind = Literal["offline", "live-finalize"]


class ArtifactPaths(BaseModel):
    workspace_dir: str
    input_video: str | None = None
    manifest: str | None = None
    session_summary: str | None = None
    fusion_segments: str | None = None
    knowledge_brief: str | None = None
    analysis_result: str | None = None
    analysis_report: str | None = None


class JobResponse(BaseModel):
    job_id: str
    kind: JobKind
    status: JobStatus
    message: str | None = None
    progress: float = 0.0
    artifacts: ArtifactPaths
    result: dict[str, Any] | None = None


class LiveSessionPreview(BaseModel):
    timestamp_ms: int
    au: dict[str, Any]
    mol: dict[str, Any]


class LiveSessionState(BaseModel):
    session_id: str
    status: Literal["recording", "stopped"]
    started_at: str
    frames_processed: int = 0
    preview: LiveSessionPreview | None = None
    final_job_id: str | None = None


class KnowledgeTopic(BaseModel):
    id: str
    title_zh: str
    summary_zh: str
    implications_zh: str
    references: list[dict[str, Any]] = Field(default_factory=list)
