from __future__ import annotations

import json
import subprocess
import shutil
import uuid
from pathlib import Path
from typing import Callable, Optional

import cv2

ProgressCallback = Optional[Callable[[float, str], None]]

from .adapters import run_au_on_video, run_mol_on_video, transcribe_media
from .fusion import (
    au_rows_to_events,
    build_fusion,
    load_csv_rows,
    mol_rows_to_events,
    voice_rows_to_events,
    write_jsonl,
)
from .knowledge import load_facs_knowledge, select_relevant_topics
from .report import generate_report


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNTIME_DIR = PROJECT_ROOT / "runtime_data" / "sessions"
FFMPEG_PATH = PROJECT_ROOT / "Voice" / "ffmpeg.exe"


def get_video_meta(video_path: Path, session_id: str) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration_ms = int(round(frame_count * 1000 / fps)) if fps else 0
    cap.release()
    return {
        "session_id": session_id,
        "path": str(video_path),
        "name": video_path.name,
        "fps": round(fps, 4),
        "frame_count": frame_count,
        "duration_ms": duration_ms,
        "duration_sec": round(duration_ms / 1000, 3),
        "width": width,
        "height": height,
        "size_bytes": video_path.stat().st_size,
    }


def ensure_workspace(session_id: str, workspace_dir: Path | None = None) -> dict[str, Path]:
    root = (workspace_dir or DEFAULT_RUNTIME_DIR / session_id).resolve()
    paths = {
        "root": root,
        "input": root / "00_input",
        "raw": root / "01_raw",
        "normalized": root / "02_normalized",
        "aligned": root / "03_aligned",
        "report": root / "04_report",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def prepare_video_input(source_path: Path, input_dir: Path) -> Path:
    target_path = input_dir / source_path.name
    if source_path.resolve() != target_path.resolve():
        shutil.copy2(source_path, target_path)

    if target_path.suffix.lower() == ".mp4":
        return target_path

    transcoded = input_dir / f"{target_path.stem}.mp4"
    if not FFMPEG_PATH.exists():
        return target_path

    command = [
        str(FFMPEG_PATH),
        "-hide_banner",
        "-y",
        "-i",
        str(target_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(transcoded),
    ]
    try:
        subprocess.run(command, capture_output=True, check=True)
        return transcoded if transcoded.exists() else target_path
    except Exception:
        return target_path


def run_session_pipeline(
    video_path: Path,
    workspace_dir: Path | None = None,
    session_id: str | None = None,
    language: str | None = None,
    progress_callback: ProgressCallback = None,
) -> dict:
    session_id = session_id or f"session_{uuid.uuid4().hex[:8]}"
    paths = ensure_workspace(session_id, workspace_dir)

    def report_progress(value: float, message: str) -> None:
        if progress_callback is None:
            return
        try:
            progress_callback(max(0.0, min(value, 1.0)), message)
        except Exception:
            pass

    report_progress(0.05, "准备视频输入")
    input_video = prepare_video_input(video_path, paths["input"])

    report_progress(0.10, "读取视频元数据")
    video_meta = get_video_meta(input_video, session_id=session_id)
    au_csv = paths["raw"] / "au.csv"
    mol_csv = paths["raw"] / "mol.csv"
    wav_path = paths["raw"] / "voice.wav"
    transcript_path = paths["raw"] / "voice_transcript.json"

    report_progress(0.18, "运行 AU 面部动作单元检测")
    au_meta = run_au_on_video(input_video, au_csv, video_meta)
    report_progress(0.42, "运行 MOL 微表情/情绪推理")
    mol_meta = run_mol_on_video(input_video, mol_csv, video_meta)
    report_progress(0.62, "语音转写与对齐")
    voice_meta = transcribe_media(input_video, wav_path, transcript_path, language=language)
    voice_payload = json.loads(transcript_path.read_text(encoding="utf-8"))

    report_progress(0.74, "归一化模态事件")
    au_events = au_rows_to_events(load_csv_rows(au_csv), session_id)
    mol_events = mol_rows_to_events(load_csv_rows(mol_csv), session_id)
    voice_events = voice_rows_to_events(voice_payload, session_id)

    au_events_path = paths["normalized"] / "au_events.jsonl"
    mol_events_path = paths["normalized"] / "mol_events.jsonl"
    voice_events_path = paths["normalized"] / "voice_events.jsonl"
    write_jsonl(au_events_path, au_events)
    write_jsonl(mol_events_path, mol_events)
    write_jsonl(voice_events_path, voice_events)

    report_progress(0.82, "时间窗证据融合")
    segments, session_summary = build_fusion(au_csv, mol_csv, voice_payload, video_meta)
    session_summary["session_id"] = session_id
    report_progress(0.88, "知识检索与筛选")
    knowledge_brief = select_relevant_topics(voice_payload, segments)
    facs_knowledge = load_facs_knowledge()

    fusion_path = paths["aligned"] / "fusion_segments.json"
    summary_path = paths["aligned"] / "session_summary.json"
    knowledge_path = paths["aligned"] / "knowledge_brief.json"
    manifest_path = paths["root"] / "manifest.json"

    fusion_path.write_text(json.dumps({"segments": segments}, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(session_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    knowledge_path.write_text(json.dumps(knowledge_brief, ensure_ascii=False, indent=2), encoding="utf-8")

    report_progress(0.93, "调用 LLM 生成复核报告")
    report_result = generate_report(paths["report"], session_summary, segments, knowledge_brief, facs_knowledge)

    manifest = {
        "session_id": session_id,
        "source_video": video_meta,
        "modules": {
            "au": au_meta,
            "mol": mol_meta,
            "voice": voice_meta,
        },
        "normalized_outputs": {
            "au_events": str(au_events_path),
            "mol_events": str(mol_events_path),
            "voice_events": str(voice_events_path),
        },
        "aligned_outputs": {
            "session_summary": str(summary_path),
            "fusion_segments": str(fusion_path),
            "knowledge_brief": str(knowledge_path),
        },
        "report_outputs": {
            "analysis_result": str(paths["report"] / "analysis_result.json"),
            "analysis_report": str(paths["report"] / "analysis_report.md"),
            "analysis_context": str(paths["report"] / "analysis_context.json"),
            "raw_llm_response": str(paths["report"] / "raw_llm_response.txt"),
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    report_progress(1.0, "分析完成")

    return {
        "session_id": session_id,
        "workspace_dir": str(paths["root"]),
        "manifest": str(manifest_path),
        "session_summary": str(summary_path),
        "fusion_segments": str(fusion_path),
        "knowledge_brief": str(knowledge_path),
        "analysis_result": str(paths["report"] / "analysis_result.json"),
        "analysis_report": str(paths["report"] / "analysis_report.md"),
        "result": report_result,
    }
