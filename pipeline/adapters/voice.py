from __future__ import annotations

import json
from pathlib import Path
from statistics import mean


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VOICE_DIR = PROJECT_ROOT / "Voice"


def classify_audio_failure(exc: Exception) -> str:
    message = str(exc)
    lowered = message.lower()
    if "未检测到音频流" in message or "no audio" in lowered:
        return "no_audio_stream"
    if "未能从媒体中解码出音频数据" in message:
        return "empty_audio_stream"
    return "audio_extract_failed"


def transcribe_media(media_path: Path, wav_output: Path, transcript_output: Path, language: str | None = None) -> dict:
    from Voice.wav2srt import ensure_ffmpeg_in_path, load_whisper_model, media_to_wav

    transcript_status = "pending_asr"
    audio_stream_detected = False
    blocking_reason = None
    utterances: list[dict] = []
    confidence = None
    topic_tags: list[str] = []
    detected_language = language

    required_modules = {
        "whisper": True,
        "av": True,
        "opencc": True,
    }

    try:
        wav_path = media_to_wav(media_path, wav_output)
        audio_stream_detected = True
    except Exception as exc:
        wav_path = None
        transcript_status = classify_audio_failure(exc)
        blocking_reason = str(exc)

    if wav_path is not None:
        try:
            ensure_ffmpeg_in_path()
            model = load_whisper_model("base")
            transcribe_kwargs = {
                "fp16": False,
                "verbose": False,
            }
            if language:
                transcribe_kwargs["language"] = language
            result = model.transcribe(str(wav_path), **transcribe_kwargs)
            detected_language = language or result.get("language")
            utterances = [
                {
                    "t_start_ms": int(round(float(segment["start"]) * 1000)),
                    "t_end_ms": int(round(float(segment["end"]) * 1000)),
                    "text": str(segment["text"]).strip(),
                    "confidence": round(float(segment.get("avg_logprob", 0.0)), 4),
                }
                for segment in result.get("segments", [])
                if str(segment.get("text", "")).strip()
            ]
            transcript_text = " ".join(item["text"] for item in utterances).lower()
            keywords = {
                "trust": ["trust", "reliable", "believe", "信任"],
                "lying": ["lie", "lying", "deception", "dishonest", "撒谎", "欺骗"],
                "emotion": ["emotion", "feeling", "expression", "情绪", "感觉"],
                "analysis": ["analysis", "detect", "detection", "micro-expression", "分析", "识别"],
                "school": ["school", "student", "校园", "学生"],
                "mental-health": ["depression", "mental", "therapy", "抑郁", "康复", "心理"],
            }
            topic_tags = [tag for tag, words in keywords.items() if any(word in transcript_text for word in words)]
            confidence_values = [item["confidence"] for item in utterances if item["confidence"] is not None]
            confidence = round(mean(confidence_values), 4) if confidence_values else None
            transcript_status = "ready" if utterances else "no_speech_detected"
        except Exception as exc:
            transcript_status = "asr_failed"
            blocking_reason = str(exc)

    transcript_payload = {
        "language": detected_language,
        "transcript_status": transcript_status,
        "audio_stream_detected": audio_stream_detected,
        "audio_file": str(wav_output) if wav_path is not None else None,
        "utterances": utterances,
        "topic_tags": topic_tags,
        "confidence": confidence,
        "blocking_reason": blocking_reason,
        "required_modules": required_modules,
    }
    transcript_output.parent.mkdir(parents=True, exist_ok=True)
    transcript_output.write_text(json.dumps(transcript_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "json": str(transcript_output),
        "language": transcript_payload["language"],
        "transcript_status": transcript_status,
        "audio_stream_detected": audio_stream_detected,
        "audio_file": str(wav_output) if wav_path is not None else None,
        "utterance_count": len(utterances),
        "analysis_mode_hint": "multimodal" if utterances else "au_mol_only",
        "required_modules": required_modules,
    }
