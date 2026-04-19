from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean


WINDOW_MS = 2000
STEP_MS = 500
AU_ACTIVE_INT_THRESHOLD = 0.35
AU_ACTIVE_CLS_THRESHOLD = 0.5
MOL_LABELS = ["surprise", "happiness", "disgust", "repression", "others"]


@dataclass
class TimedRow:
    t_ms: int
    payload: dict


def safe_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def format_ms(ms: int) -> str:
    total_ms = max(0, int(ms))
    hours, rem = divmod(total_ms, 3600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02}.{millis:03}"


def parse_time_to_ms(time_str: str) -> int:
    hours, minutes, sec_ms = time_str.split(":")
    seconds, millis = sec_ms.split(".")
    return (
        int(hours) * 3600_000
        + int(minutes) * 60_000
        + int(seconds) * 1000
        + int(millis)
    )


def overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    return max(start_a, start_b) < min(end_a, end_b)


def load_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_timed_rows_from_csv(path: Path) -> list[TimedRow]:
    rows = []
    for row in load_csv_rows(path):
        rows.append(TimedRow(t_ms=parse_time_to_ms(row["time"]), payload=row))
    return rows


def au_rows_to_events(rows: list[dict], session_id: str) -> list[dict]:
    events = []
    for row in rows:
        frame = int(row["frame"])
        t_ms = parse_time_to_ms(row["time"])
        payload = {
            key: (safe_float(value) if key not in {"frame", "time"} else value)
            for key, value in row.items()
            if key not in {"frame", "time"}
        }
        events.append(
            {
                "event_id": f"{session_id}_au_{frame:04d}",
                "modality": "au",
                "t_start_ms": t_ms,
                "t_end_ms": t_ms,
                "confidence": safe_float(row.get("success", 0)),
                "payload": payload,
            }
        )
    return events


def mol_rows_to_events(rows: list[dict], session_id: str) -> list[dict]:
    events = []
    for row in rows:
        frame = int(row["frame"])
        t_ms = parse_time_to_ms(row["time"])
        pred_idx = int(float(row["pred_idx"]))
        confidence = safe_float(row["pred_score"]) if pred_idx >= 0 else 0.0
        events.append(
            {
                "event_id": f"{session_id}_mol_{frame:04d}",
                "modality": "mol",
                "t_start_ms": t_ms,
                "t_end_ms": t_ms,
                "confidence": confidence,
                "payload": {
                    "frame": frame,
                    "pred_idx": pred_idx,
                    "pred_label": row["pred_label"],
                    "pred_score": safe_float(row["pred_score"]),
                    "distribution": {f"p{i}": safe_float(row[f"p{i}"]) for i in range(len(MOL_LABELS))},
                },
            }
        )
    return events


def voice_rows_to_events(transcript_payload: dict, session_id: str) -> list[dict]:
    events = []
    for idx, utterance in enumerate(transcript_payload.get("utterances", []), start=1):
        events.append(
            {
                "event_id": f"{session_id}_voice_{idx:04d}",
                "modality": "transcript",
                "t_start_ms": int(utterance["t_start_ms"]),
                "t_end_ms": int(utterance["t_end_ms"]),
                "confidence": utterance.get("confidence"),
                "payload": utterance,
            }
        )
    return events


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def collect_au_signals(window_rows: list[TimedRow]) -> dict:
    valid_rows = [r for r in window_rows if int(float(r.payload.get("success", "0"))) == 1]
    if not valid_rows:
        return {
            "active_aus": [],
            "au_cooccurrence": [],
            "quality": {"success_ratio": 0.0, "dropped_frames": len(window_rows)},
        }

    first_payload = valid_rows[0].payload
    int_cols = [key for key in first_payload if key.endswith("_int")]
    cls_cols = [key for key in first_payload if key.endswith("_cls")]
    delta_cols = [key for key in first_payload if key.endswith("_delta")]

    active_aus = []
    active_names = []
    for cls_col in cls_cols:
        au_name = cls_col.replace("_cls", "")
        int_col = f"{au_name}_int"
        delta_col = f"{au_name}_delta"
        cls_vals = [safe_float(row.payload.get(cls_col, 0)) for row in valid_rows]
        int_vals = [safe_float(row.payload.get(int_col, 0)) for row in valid_rows] if int_col in int_cols else []
        delta_vals = [safe_float(row.payload.get(delta_col, 0)) for row in valid_rows] if delta_col in delta_cols else []

        cls_mean = mean(cls_vals) if cls_vals else 0.0
        int_mean = mean(int_vals) if int_vals else 0.0
        int_peak = max(int_vals) if int_vals else 0.0
        delta_mean = mean(delta_vals) if delta_vals else 0.0

        if int_peak >= AU_ACTIVE_INT_THRESHOLD or cls_mean >= AU_ACTIVE_CLS_THRESHOLD:
            active_names.append(au_name)
            active_aus.append(
                {
                    "au": au_name,
                    "int_mean": round(int_mean, 4),
                    "int_peak": round(int_peak, 4),
                    "cls_mean": round(cls_mean, 4),
                    "delta_mean": round(delta_mean, 4),
                }
            )

    cooccurrence = []
    if len(active_names) >= 2:
        cooccurrence.append(
            {
                "pattern": " + ".join(sorted(active_names[:4])),
                "support": round(len(valid_rows) / max(1, len(window_rows)), 4),
            }
        )

    return {
        "active_aus": active_aus,
        "au_cooccurrence": cooccurrence,
        "quality": {
            "success_ratio": round(len(valid_rows) / max(1, len(window_rows)), 4),
            "dropped_frames": len(window_rows) - len(valid_rows),
        },
    }


def collect_mol_signals(window_rows: list[TimedRow]) -> dict:
    valid_rows = [row for row in window_rows if int(float(row.payload.get("pred_idx", "-1"))) >= 0]
    if not valid_rows:
        return {
            "top1_label": "none",
            "top1_prob_mean": 0.0,
            "top1_prob_peak": 0.0,
            "entropy_mean": 1.0,
            "valid_ratio": 0.0,
        }

    label_counts: dict[str, int] = {}
    top_probs = []
    entropies = []
    for row in valid_rows:
        label = row.payload.get("pred_label", "unknown")
        label_counts[label] = label_counts.get(label, 0) + 1
        probs = [safe_float(row.payload.get(f"p{i}", 0)) for i in range(len(MOL_LABELS))]
        prob_sum = sum(probs)
        normalized = [prob / prob_sum for prob in probs] if prob_sum else [0.0 for _ in probs]
        entropy = 0.0
        for prob in normalized:
            if prob > 0:
                entropy -= prob * math.log(prob + 1e-12)
        max_entropy = math.log(len(normalized) + 1e-12) if len(normalized) > 1 else 1.0
        entropies.append(entropy / max_entropy if max_entropy > 0 else 0.0)
        top_probs.append(safe_float(row.payload.get("pred_score", 0)))

    top_label = sorted(label_counts.items(), key=lambda item: item[1], reverse=True)[0][0]
    return {
        "top1_label": top_label,
        "top1_prob_mean": round(mean(top_probs), 4),
        "top1_prob_peak": round(max(top_probs), 4),
        "entropy_mean": round(mean(entropies), 4) if entropies else 1.0,
        "valid_ratio": round(len(valid_rows) / max(1, len(window_rows)), 4),
    }


def collect_dialogue_context(voice_payload: dict, start_ms: int, end_ms: int) -> dict:
    utterances = [
        utterance
        for utterance in voice_payload.get("utterances", [])
        if overlap(start_ms, end_ms, int(utterance["t_start_ms"]), int(utterance["t_end_ms"]))
    ]
    return {
        "language": voice_payload.get("language"),
        "transcript_status": voice_payload.get("transcript_status"),
        "utterances": utterances,
        "topic_tags": voice_payload.get("topic_tags", []),
    }


def has_voice_evidence(voice_payload: dict) -> bool:
    return bool(voice_payload.get("utterances"))


def describe_voice_mode(voice_payload: dict) -> str:
    transcript_status = voice_payload.get("transcript_status")
    if has_voice_evidence(voice_payload):
        return "multimodal"
    if transcript_status in {"no_audio_stream", "no_speech_detected", "audio_extract_failed", "asr_failed"}:
        return "au_mol_only"
    return "au_mol_only"


def build_fusion(au_csv: Path, mol_csv: Path, voice_payload: dict, video_meta: dict) -> tuple[list[dict], dict]:
    au_rows = load_timed_rows_from_csv(au_csv)
    mol_rows = load_timed_rows_from_csv(mol_csv)
    voice_available = has_voice_evidence(voice_payload)
    analysis_mode = describe_voice_mode(voice_payload)

    segments = []
    segment_id = 0
    for start_ms in range(0, max(video_meta["duration_ms"] - WINDOW_MS, 0) + STEP_MS, STEP_MS):
        end_ms = min(start_ms + WINDOW_MS, video_meta["duration_ms"])
        au_window = [row for row in au_rows if start_ms <= row.t_ms < end_ms]
        mol_window = [row for row in mol_rows if start_ms <= row.t_ms < end_ms]
        dialogue_context = collect_dialogue_context(voice_payload, start_ms, end_ms)

        au_signals = collect_au_signals(au_window)
        mol_signals = collect_mol_signals(mol_window)
        transcript_coverage = 1.0 if dialogue_context["utterances"] else 0.0

        if voice_available:
            uncertainty = round(
                min(
                    1.0,
                    (
                        mol_signals["entropy_mean"]
                        + (1.0 - au_signals["quality"]["success_ratio"])
                        + (1.0 - transcript_coverage)
                    )
                    / 3.0,
                ),
                4,
            )
            evidence_strength = round(
                min(
                    1.0,
                    0.35 * min(1.0, len(au_signals["active_aus"]) / 4.0)
                    + 0.35 * mol_signals["top1_prob_mean"]
                    + 0.15 * au_signals["quality"]["success_ratio"]
                    + 0.15 * transcript_coverage,
                ),
                4,
            )
            cross_modal_agreement = round(
                max(
                    -1.0,
                    min(
                        1.0,
                        (au_signals["quality"]["success_ratio"] + transcript_coverage) / 2.0 - mol_signals["entropy_mean"],
                    ),
                ),
                4,
            )
        else:
            uncertainty = round(
                min(
                    1.0,
                    (mol_signals["entropy_mean"] + (1.0 - au_signals["quality"]["success_ratio"])) / 2.0,
                ),
                4,
            )
            evidence_strength = round(
                min(
                    1.0,
                    0.45 * min(1.0, len(au_signals["active_aus"]) / 4.0)
                    + 0.4 * mol_signals["top1_prob_mean"]
                    + 0.15 * au_signals["quality"]["success_ratio"],
                ),
                4,
            )
            cross_modal_agreement = round(
                max(
                    -1.0,
                    min(
                        1.0,
                        au_signals["quality"]["success_ratio"] + mol_signals["top1_prob_mean"] - mol_signals["entropy_mean"] - 0.5,
                    ),
                ),
                4,
            )

        if uncertainty >= 0.65:
            assessment = "inconclusive"
        elif cross_modal_agreement >= 0.2:
            assessment = "consistent"
        else:
            assessment = "conflict"

        segments.append(
            {
                "segment_id": f"seg_{segment_id:04d}",
                "t_start_ms": start_ms,
                "t_end_ms": end_ms,
                "time_range": f"{format_ms(start_ms)}-{format_ms(end_ms)}",
                "au_signals": au_signals,
                "mol_signals": mol_signals,
                "dialogue_context": dialogue_context,
                "analysis_mode": analysis_mode,
                "fusion_scores": {
                    "evidence_strength": evidence_strength,
                    "cross_modal_agreement": cross_modal_agreement,
                    "uncertainty": uncertainty,
                    "global_assessment": assessment,
                },
                "evidence_refs": {
                    "au_source": au_csv.name,
                    "mol_source": mol_csv.name,
                    "voice_source": voice_payload.get("audio_file"),
                    "au_frame_range": [au_window[0].payload["frame"], au_window[-1].payload["frame"]] if au_window else [],
                    "mol_frame_range": [mol_window[0].payload["frame"], mol_window[-1].payload["frame"]] if mol_window else [],
                },
            }
        )
        segment_id += 1

    summary = {
        "session_id": video_meta["session_id"],
        "source_video": video_meta,
        "window_config": {"window_ms": WINDOW_MS, "step_ms": STEP_MS},
        "au_summary": {
            "rows": len(au_rows),
            "success_rows": sum(int(float(row.payload.get("success", "0"))) for row in au_rows),
            "time_range_ms": [0, video_meta["duration_ms"]],
        },
        "mol_summary": {
            "rows": len(mol_rows),
            "valid_rows": sum(1 for row in mol_rows if int(float(row.payload.get("pred_idx", "-1"))) >= 0),
            "time_range_ms": [0, video_meta["duration_ms"]],
            "label_map": {f"class_{idx}": label for idx, label in enumerate(MOL_LABELS)},
        },
        "voice_summary": {
            "language": voice_payload.get("language"),
            "transcript_status": voice_payload.get("transcript_status"),
            "utterance_count": len(voice_payload.get("utterances", [])),
            "audio_stream_detected": voice_payload.get("audio_stream_detected"),
        },
        "analysis_mode": analysis_mode,
        "voice_available": voice_available,
        "segment_count": len(segments),
    }
    return segments, summary
