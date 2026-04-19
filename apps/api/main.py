from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.knowledge import load_topic_knowledge
from pipeline.orchestrator import DEFAULT_RUNTIME_DIR, run_session_pipeline
from pipeline.report import _enrich_evidence_item  # noqa: WPS450
from pipeline.schemas import ArtifactPaths, JobResponse, LiveSessionPreview, LiveSessionState
from .state import JobRecord, LiveSession


app = FastAPI(title="Micro-Insight API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS: dict[str, JobRecord] = {}
LIVE_SESSIONS: dict[str, LiveSession] = {}


def infer_job_kind(input_video: Path | None) -> str:
    if input_video and input_video.name.startswith("live-recording"):
        return "live-finalize"
    return "offline"


WORKSPACE_MARKER_NAME = "_workspace.json"


def write_job_marker(record: JobRecord) -> None:
    try:
        record.workspace_dir.mkdir(parents=True, exist_ok=True)
        marker = record.workspace_dir / WORKSPACE_MARKER_NAME
        marker.write_text(
            json.dumps({"job_id": record.job_id, "kind": record.kind}, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        # 标记文件写失败时不影响主流程；只是会在重启后恢复不到。
        pass


def find_workspace_for_job(job_id: str) -> Path | None:
    direct = (DEFAULT_RUNTIME_DIR / job_id).resolve()
    if direct.exists():
        return direct
    if not DEFAULT_RUNTIME_DIR.exists():
        return None
    for child in DEFAULT_RUNTIME_DIR.iterdir():
        if not child.is_dir():
            continue
        marker = child / WORKSPACE_MARKER_NAME
        if not marker.exists():
            continue
        try:
            data = json.loads(marker.read_text(encoding="utf-8"))
        except Exception:
            continue
        if data.get("job_id") == job_id:
            return child.resolve()
    return None


def hydrate_job_record(job_id: str) -> JobRecord | None:
    workspace_dir = find_workspace_for_job(job_id)
    if workspace_dir is None or not workspace_dir.exists():
        return None

    input_dir = workspace_dir / "00_input"
    input_video = next((path for path in sorted(input_dir.glob("*")) if path.is_file()), None)
    summary_path = workspace_dir / "03_aligned" / "session_summary.json"
    fusion_path = workspace_dir / "03_aligned" / "fusion_segments.json"
    knowledge_path = workspace_dir / "03_aligned" / "knowledge_brief.json"
    result_path = workspace_dir / "04_report" / "analysis_result.json"
    report_path = workspace_dir / "04_report" / "analysis_report.md"
    manifest_path = workspace_dir / "manifest.json"

    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
    if result_path.exists():
        status = "completed"
        progress = 1.0
        message = "分析完成"
    elif summary_path.exists() or fusion_path.exists():
        status = "running"
        progress = 0.7
        message = "任务已恢复，正在等待结果同步"
    else:
        status = "queued"
        progress = 0.1
        message = "任务已恢复"

    return JobRecord(
        job_id=job_id,
        kind=infer_job_kind(input_video),
        status=status,
        workspace_dir=workspace_dir,
        message=message,
        progress=progress,
        result=result,
        artifacts={
            "input_video": str(input_video) if input_video else None,
            "manifest": str(manifest_path) if manifest_path.exists() else None,
            "session_summary": str(summary_path) if summary_path.exists() else None,
            "fusion_segments": str(fusion_path) if fusion_path.exists() else None,
            "knowledge_brief": str(knowledge_path) if knowledge_path.exists() else None,
            "analysis_result": str(result_path) if result_path.exists() else None,
            "analysis_report": str(report_path) if report_path.exists() else None,
        },
    )


def reconcile_job_record(record: JobRecord) -> JobRecord:
    hydrated = hydrate_job_record(record.job_id)
    if hydrated is None:
        return record

    # 优先以磁盘上的最终产物校正内存状态，避免前端长时间看到过期的 failed/running。
    if hydrated.status == "completed":
        record.status = "completed"
        record.progress = 1.0
        record.message = hydrated.message
        record.result = hydrated.result
        record.artifacts = hydrated.artifacts
        return record

    if record.status == "failed" and hydrated.status in {"queued", "running"}:
        record.status = hydrated.status
        record.progress = hydrated.progress
        record.message = hydrated.message
        record.artifacts = hydrated.artifacts
    return record


def get_job_record(job_id: str) -> JobRecord | None:
    record = JOBS.get(job_id)
    if record is not None:
        return reconcile_job_record(record)

    hydrated = hydrate_job_record(job_id)
    if hydrated is not None:
        JOBS[job_id] = hydrated
    return hydrated


def artifact_paths(record: JobRecord) -> ArtifactPaths:
    return ArtifactPaths(
        workspace_dir=str(record.workspace_dir),
        input_video=record.artifacts.get("input_video"),
        manifest=record.artifacts.get("manifest"),
        session_summary=record.artifacts.get("session_summary"),
        fusion_segments=record.artifacts.get("fusion_segments"),
        knowledge_brief=record.artifacts.get("knowledge_brief"),
        analysis_result=record.artifacts.get("analysis_result"),
        analysis_report=record.artifacts.get("analysis_report"),
    )


def serialize_job(record: JobRecord) -> JobResponse:
    return JobResponse(
        job_id=record.job_id,
        kind=record.kind,
        status=record.status,
        message=record.message,
        progress=record.progress,
        artifacts=artifact_paths(record),
        result=record.result,
    )


def normalize_language(language: str | None) -> str | None:
    if language is None:
        return None
    value = language.strip().lower()
    if value in {"", "auto", "mixed", "multi", "multilang", "multi-lang", "auto-detect"}:
        return None
    aliases = {
        "zh-cn": "zh",
        "zh_cn": "zh",
        "chinese": "zh",
        "english": "en",
        "en-us": "en",
    }
    return aliases.get(value, value)


def run_job(record: JobRecord, input_video: Path, language: str | None = None) -> None:
    def report(progress: float, message: str) -> None:
        record.progress = progress
        record.message = message
        if record.status not in {"failed", "completed"}:
            record.status = "running"

    try:
        record.status = "running"
        record.progress = 0.05
        record.message = "排队运行 pipeline"
        result = run_session_pipeline(
            input_video,
            workspace_dir=record.workspace_dir,
            language=normalize_language(language),
            progress_callback=report,
        )
        record.progress = 1.0
        record.status = "completed"
        record.message = "分析完成"
        record.result = result.get("result")
        record.artifacts = {
            "input_video": str(input_video),
            "manifest": result.get("manifest"),
            "session_summary": result.get("session_summary"),
            "fusion_segments": result.get("fusion_segments"),
            "knowledge_brief": result.get("knowledge_brief"),
            "analysis_result": str(record.workspace_dir / "04_report" / "analysis_result.json"),
            "analysis_report": str(record.workspace_dir / "04_report" / "analysis_report.md"),
        }
    except Exception as exc:
        record.status = "failed"
        record.progress = 1.0
        record.message = str(exc)


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


@app.get("/api/knowledge")
def knowledge() -> dict:
    return load_topic_knowledge()


@app.post("/api/offline/jobs", response_model=JobResponse)
async def create_offline_job(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    language: str | None = Form(None),
) -> JobResponse:
    job_id = f"job_{uuid.uuid4().hex[:8]}"
    workspace_dir = (DEFAULT_RUNTIME_DIR / job_id).resolve()
    input_dir = workspace_dir / "00_input"
    input_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(video.filename or "upload.mp4").suffix or ".mp4"
    input_video = input_dir / f"source{suffix}"
    input_video.write_bytes(await video.read())

    record = JobRecord(
        job_id=job_id,
        kind="offline",
        status="queued",
        workspace_dir=workspace_dir,
        message="任务已入队",
        artifacts={"input_video": str(input_video)},
    )
    JOBS[job_id] = record
    write_job_marker(record)
    background_tasks.add_task(run_job, record, input_video, language)
    return serialize_job(record)


@app.get("/api/jobs/{job_id}", response_model=JobResponse)
def get_job(job_id: str) -> JobResponse:
    record = get_job_record(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return serialize_job(record)


@app.get("/api/jobs/{job_id}/report")
def get_job_report(job_id: str) -> dict:
    record = get_job_record(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    report_path = record.workspace_dir / "04_report" / "analysis_result.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="报告尚未生成")
    return {"report": report_path.read_text(encoding="utf-8")}


PLAYABLE_VIDEO_SUFFIXES = (".mp4", ".m4v", ".mov", ".webm")
PLAYABLE_MIME = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
}


def resolve_playable_video(record: JobRecord) -> Path | None:
    input_dir = record.workspace_dir / "00_input"
    if not input_dir.exists():
        return None

    candidates = [path for path in input_dir.iterdir() if path.is_file()]
    if not candidates:
        return None

    def score(path: Path) -> int:
        suffix = path.suffix.lower()
        if suffix == ".mp4":
            return 0
        if suffix in (".m4v", ".mov"):
            return 1
        if suffix == ".webm":
            return 2
        return 9

    candidates.sort(key=score)
    return candidates[0] if score(candidates[0]) < 9 else None


@app.get("/api/jobs/{job_id}/video")
def get_job_video(job_id: str):
    record = get_job_record(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    video_path = resolve_playable_video(record)
    if video_path is None or not video_path.exists():
        raise HTTPException(status_code=404, detail="未找到可回放的视频文件")
    media_type = PLAYABLE_MIME.get(video_path.suffix.lower(), "application/octet-stream")
    return FileResponse(
        path=video_path,
        media_type=media_type,
        filename=video_path.name,
        headers={"Accept-Ranges": "bytes", "Cache-Control": "no-cache"},
    )


def _backfill_evidence_segments(analysis_result: dict | None, fusion_segments) -> dict | None:
    if not isinstance(analysis_result, dict):
        return analysis_result
    if not fusion_segments:
        return analysis_result

    if isinstance(fusion_segments, dict):
        seg_list = fusion_segments.get("segments") or []
    elif isinstance(fusion_segments, list):
        seg_list = fusion_segments
    else:
        seg_list = []

    pool: list[dict] = []
    seen: set[str] = set()
    for seg in seg_list:
        if not isinstance(seg, dict):
            continue
        sid = seg.get("segment_id")
        if not sid or sid in seen:
            continue
        seen.add(sid)
        pool.append({"segment_id": sid, "time_range": seg.get("time_range")})

    for bucket in ("key_evidence", "counter_evidence"):
        items = analysis_result.get(bucket)
        if not isinstance(items, list):
            continue
        analysis_result[bucket] = [
            _enrich_evidence_item(item, pool) if isinstance(item, dict) else item
            for item in items
        ]
    return analysis_result


@app.get("/api/jobs/{job_id}/bundle-data")
def get_job_bundle_data(job_id: str) -> dict:
    record = get_job_record(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="任务不存在")

    summary_path = record.workspace_dir / "03_aligned" / "session_summary.json"
    fusion_path = record.workspace_dir / "03_aligned" / "fusion_segments.json"
    knowledge_path = record.workspace_dir / "03_aligned" / "knowledge_brief.json"
    result_path = record.workspace_dir / "04_report" / "analysis_result.json"
    report_path = record.workspace_dir / "04_report" / "analysis_report.md"

    fusion_segments = json.loads(fusion_path.read_text(encoding="utf-8")) if fusion_path.exists() else None
    analysis_result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
    analysis_result = _backfill_evidence_segments(analysis_result, fusion_segments)

    payload = {
        "session_summary": json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None,
        "fusion_segments": fusion_segments,
        "knowledge_brief": json.loads(knowledge_path.read_text(encoding="utf-8")) if knowledge_path.exists() else None,
        "analysis_result": analysis_result,
        "analysis_report": report_path.read_text(encoding="utf-8") if report_path.exists() else None,
    }
    return payload


@app.post("/api/live/sessions", response_model=LiveSessionState)
def start_live_session() -> LiveSessionState:
    session_id = f"live_{uuid.uuid4().hex[:8]}"
    workspace_dir = (DEFAULT_RUNTIME_DIR / session_id).resolve()
    workspace_dir.mkdir(parents=True, exist_ok=True)
    session = LiveSession(session_id=session_id, workspace_dir=workspace_dir)
    LIVE_SESSIONS[session_id] = session
    return LiveSessionState(session_id=session_id, status="recording", started_at=session.started_at)


@app.post("/api/live/sessions/{session_id}/frames", response_model=LiveSessionPreview)
async def push_live_frame(session_id: str, frame: UploadFile = File(...)) -> LiveSessionPreview:
    session = LIVE_SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    if session.status != "recording":
        raise HTTPException(status_code=400, detail="会话已结束")

    try:
        session.ensure_processors()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"初始化在线推理失败: {exc}") from exc

    file_bytes = await frame.read()
    buffer = np.frombuffer(file_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="无法解析图像帧")

    timestamp_ms = session.frames_processed * 1000
    au_result = session.au_processor.process_frame(image, session.frames_processed)
    mol_result = session.mol_processor.process_frame(image)
    session.frames_processed += 1
    session.preview = {
        "timestamp_ms": timestamp_ms,
        "au": au_result,
        "mol": mol_result,
    }
    return LiveSessionPreview(timestamp_ms=timestamp_ms, au=au_result, mol=mol_result)


@app.get("/api/live/sessions/{session_id}", response_model=LiveSessionState)
def get_live_session(session_id: str) -> LiveSessionState:
    session = LIVE_SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    preview = LiveSessionPreview(**session.preview) if session.preview else None
    return LiveSessionState(
        session_id=session.session_id,
        status=session.status,
        started_at=session.started_at,
        frames_processed=session.frames_processed,
        preview=preview,
        final_job_id=session.final_job_id,
    )


@app.post("/api/live/sessions/{session_id}/finish", response_model=JobResponse)
async def finish_live_session(
    session_id: str,
    background_tasks: BackgroundTasks,
    recording: UploadFile = File(...),
    language: str | None = Form(None),
) -> JobResponse:
    session = LIVE_SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")

    session.status = "stopped"
    job_id = f"job_{uuid.uuid4().hex[:8]}"
    session.final_job_id = job_id
    input_dir = session.workspace_dir / "00_input"
    input_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(recording.filename or "recording.webm").suffix or ".webm"
    input_video = input_dir / f"live-recording{suffix}"
    input_video.write_bytes(await recording.read())

    record = JobRecord(
        job_id=job_id,
        kind="live-finalize",
        status="queued",
        workspace_dir=session.workspace_dir,
        message="在线会话已结束，正在生成报告",
        artifacts={"input_video": str(input_video)},
    )
    JOBS[job_id] = record
    write_job_marker(record)
    session.close()
    background_tasks.add_task(run_job, record, input_video, language)
    return serialize_job(record)
