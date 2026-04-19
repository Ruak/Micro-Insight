from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTOTYPE_KNOWLEDGE = PROJECT_ROOT / "micro-insight-prototype" / "data" / "knowledge-base.json"
FACS_KNOWLEDGE = PROJECT_ROOT / "LLM" / "FACS-AU.json"


def load_topic_knowledge() -> dict:
    return json.loads(PROTOTYPE_KNOWLEDGE.read_text(encoding="utf-8"))


def load_facs_knowledge() -> dict:
    return json.loads(FACS_KNOWLEDGE.read_text(encoding="utf-8"))


def select_relevant_topics(voice_payload: dict, segments: list[dict]) -> dict:
    knowledge = load_topic_knowledge()
    transcript = " ".join(item.get("text", "") for item in voice_payload.get("utterances", [])).lower()
    active_aus = {
        au_item["au"]
        for segment in segments
        for au_item in segment.get("au_signals", {}).get("active_aus", [])
    }
    top_labels = {
        segment.get("mol_signals", {}).get("top1_label", "")
        for segment in segments
    }

    chosen: list[dict] = []
    for topic in knowledge.get("topics", []):
        topic_id = topic.get("id", "")
        include = False
        if topic_id == "facs_au" and active_aus:
            include = True
        elif topic_id == "microexpression_limits" and top_labels:
            include = True
        elif topic_id == "ai_depression_ethics" and any(word in transcript for word in ("depress", "depression", "康复", "抑郁")):
            include = True
        elif topic_id == "school_screening_guardrails" and any(word in transcript for word in ("school", "student", "校园", "学生")):
            include = True
        elif topic_id == "emotion_ai_ethics_framework":
            include = True

        if include:
            chosen.append(topic)

    if not chosen:
        chosen = knowledge.get("topics", [])[:3]

    return {
        "title": knowledge.get("title"),
        "disclaimer": knowledge.get("disclaimer"),
        "product_alignment_zh": knowledge.get("product_alignment_zh", []),
        "topics": chosen,
    }
