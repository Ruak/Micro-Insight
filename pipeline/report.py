from __future__ import annotations

import json
import os
import re
from pathlib import Path
from statistics import mean


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL_NAME = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")


def load_dotenv() -> None:
    for dotenv_path in (PROJECT_ROOT / ".env",):
        if not dotenv_path.exists():
            continue
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def compact_segment(segment: dict) -> dict:
    active_aus = sorted(
        segment.get("au_signals", {}).get("active_aus", []),
        key=lambda item: (float(item.get("int_peak", 0.0)), float(item.get("cls_mean", 0.0))),
        reverse=True,
    )[:6]
    return {
        "segment_id": segment.get("segment_id"),
        "time_range": segment.get("time_range"),
        "fusion_scores": segment.get("fusion_scores", {}),
        "active_aus": active_aus,
        "mol_signals": segment.get("mol_signals", {}),
        "dialogue_context": segment.get("dialogue_context", {}),
    }


def build_voice_note(session_summary: dict) -> str:
    voice_summary = session_summary.get("voice_summary", {})
    transcript_status = voice_summary.get("transcript_status", "unknown")
    utterance_count = int(voice_summary.get("utterance_count", 0) or 0)

    if utterance_count > 0:
        return f"已识别到 {utterance_count} 段语音内容，报告将结合语言、AU 与 MOL 共同推理。"
    if transcript_status == "no_audio_stream":
        return "未检测到音轨，本次报告仅基于 AU 与 MOL 的时间对齐结果生成。"
    if transcript_status == "no_speech_detected":
        return "检测到音频但未识别到有效语音内容，本次报告仅基于 AU 与 MOL 的时间对齐结果生成。"
    if transcript_status == "asr_failed":
        return "语音转写未成功完成，本次报告回退为 AU 与 MOL 的对齐分析。"
    if transcript_status == "audio_extract_failed":
        return "音频提取未成功完成，本次报告回退为 AU 与 MOL 的对齐分析。"
    return "本次语言证据不足，报告以 AU 与 MOL 结果为主。"


def build_analysis_context(session_summary: dict, segments: list[dict], knowledge_brief: dict, facs_knowledge: dict) -> dict:
    sorted_segments = sorted(
        segments,
        key=lambda segment: (
            float(segment.get("fusion_scores", {}).get("evidence_strength", 0.0)),
            -float(segment.get("fusion_scores", {}).get("uncertainty", 1.0)),
        ),
        reverse=True,
    )
    voice_summary = session_summary.get("voice_summary", {})
    utterance_count = int(voice_summary.get("utterance_count", 0) or 0)
    analysis_mode = session_summary.get("analysis_mode") or ("multimodal" if utterance_count > 0 else "au_mol_only")
    voice_available = bool(session_summary.get("voice_available", utterance_count > 0))

    return {
        "session_overview": session_summary,
        "analysis_mode": analysis_mode,
        "voice_available": voice_available,
        "voice_note": build_voice_note(session_summary),
        "key_evidence": [compact_segment(segment) for segment in sorted_segments[:4]],
        "counter_evidence": [
            compact_segment(segment)
            for segment in segments
            if segment.get("fusion_scores", {}).get("global_assessment") == "conflict"
        ][:3],
        "uncertain_evidence": [
            compact_segment(segment)
            for segment in segments
            if float(segment.get("fusion_scores", {}).get("uncertainty", 1.0)) >= 0.45
        ][:3],
        "knowledge_brief": knowledge_brief,
        "facs_constraints": facs_knowledge,
    }


def format_observation(item: dict, voice_available: bool) -> str:
    active_aus = item.get("active_aus", [])
    top_label = item.get("mol_signals", {}).get("top1_label", "unknown")
    utterances = item.get("dialogue_context", {}).get("utterances", [])
    parts = [
        f"检测到 {len(active_aus)} 个活跃 AU",
        f"MOL 主标签为 {top_label}",
    ]
    if voice_available:
        parts.append(f"时间窗内关联 {len(utterances)} 段语音内容")
    else:
        parts.append("本时间窗无可用语音证据")
    return "，".join(parts) + "。"


def format_interpretation(item: dict, voice_available: bool) -> str:
    assessment = item.get("fusion_scores", {}).get("global_assessment", "inconclusive")
    uncertainty = float(item.get("fusion_scores", {}).get("uncertainty", 1.0))
    if assessment == "consistent":
        base = "当前时间窗内的 AU 与 MOL 证据方向较为一致。"
    elif assessment == "conflict":
        base = "当前时间窗内不同信号之间存在一定张力，需要谨慎解读。"
    else:
        base = "当前时间窗内证据仍偏不确定，适合继续结合上下文复核。"

    if not voice_available:
        return f"{base} 由于缺少稳定语音内容，本段判断主要依据 AU 与 MOL 的联合表现。"
    if uncertainty >= 0.45:
        return f"{base} 虽然存在语音内容，但整体不确定度仍偏高。"
    return f"{base} 语言内容可作为辅助参照，但结论仍应回到证据链本身。"


def fallback_result(context: dict) -> dict:
    key_evidence = context.get("key_evidence", [])
    voice_available = bool(context.get("voice_available"))
    evidence_strength_mean = (
        round(mean(float(item["fusion_scores"].get("evidence_strength", 0.0)) for item in key_evidence), 4)
        if key_evidence
        else 0.0
    )
    agreement_mean = (
        round(mean(float(item["fusion_scores"].get("cross_modal_agreement", 0.0)) for item in key_evidence), 4)
        if key_evidence
        else 0.0
    )
    uncertainty_mean = (
        round(mean(float(item["fusion_scores"].get("uncertainty", 1.0)) for item in key_evidence), 4)
        if key_evidence
        else 1.0
    )

    if uncertainty_mean >= 0.55:
        assessment = "inconclusive"
    elif agreement_mean >= 0.2:
        assessment = "consistent"
    else:
        assessment = "conflict"

    if not key_evidence:
        summary = "本次未提取到足够稳定的证据窗口，当前结果仅能作为待复核线索。"
    elif voice_available:
        summary = "本次报告综合了语言、AU 与 MOL 的时间对齐结果，结论以证据强度和跨模态一致性为依据。"
    else:
        summary = "本次未检测到可用语音证据，报告已切换为 AU 与 MOL 对齐推理，不将无语音视为整体失败。"

    return {
        "global_assessment": assessment,
        "executive_summary": summary,
        "confidence_breakdown": {
            "evidence_strength_mean": evidence_strength_mean,
            "cross_modal_agreement_mean": agreement_mean,
            "uncertainty_mean": uncertainty_mean,
        },
        "key_evidence": [
            {
                "segment_id": item["segment_id"],
                "time_range": item["time_range"],
                "observation": format_observation(item, voice_available),
                "interpretation": format_interpretation(item, voice_available),
                "modality_alignment": item["fusion_scores"].get("global_assessment", "inconclusive"),
                "confidence": item["fusion_scores"].get("evidence_strength", 0.0),
            }
            for item in key_evidence[:3]
        ],
        "counter_evidence": [
            {
                "segment_id": item["segment_id"],
                "time_range": item["time_range"],
                "reason": "该时间窗内信号之间存在冲突或不确定性，需要结合上下文继续复核。",
            }
            for item in context.get("counter_evidence", [])[:3]
        ],
        "caveats": [
            "AU 与 FACS 仅提供概率性线索，不能替代人工判断或诊断结论。",
            "MOL 标签更适合做时间窗级别的趋势观察，不宜单独作出强结论。",
            context.get("voice_note", "语言证据不足时，建议回到视频与时间窗证据链进行复核。"),
        ],
        "follow_up": [
            "优先复核证据强度高且不确定度较低的时间窗。",
            "如需提高结论稳定性，建议补充更长时段样本或更多上下文信息。",
            "在正式使用中，应将该结果作为辅助分析材料，而非唯一判定依据。",
        ],
    }


def list_segment_ids(context: dict) -> list[dict]:
    seen: set[str] = set()
    pool: list[dict] = []
    for bucket in ("key_evidence", "counter_evidence", "uncertain_evidence"):
        for item in context.get(bucket, []):
            sid = item.get("segment_id")
            if not sid or sid in seen:
                continue
            seen.add(sid)
            pool.append({
                "segment_id": sid,
                "time_range": item.get("time_range"),
                "global_assessment": item.get("fusion_scores", {}).get("global_assessment"),
            })
    return pool


def build_prompt(context: dict) -> str:
    available_segments = list_segment_ids(context)
    segments_brief = json.dumps(available_segments, ensure_ascii=False)
    return (
        "你是一名审慎的多模态辅助分析系统报告生成器。\n"
        "请基于输入上下文输出一个 JSON 对象，不要输出额外解释。\n"
        "必须包含以下字段："
        "global_assessment、executive_summary、confidence_breakdown、key_evidence、counter_evidence、caveats、follow_up。\n"
        "要求：\n"
        "1. 结论必须以证据链为中心，避免夸大。\n"
        "2. 如果没有可用语音内容，不要把它写成失败，而是明确说明本次依据 AU 与 MOL 对齐结果推理。\n"
        "3. 所有表述保持中文、专业、克制、可复核。\n"
        "4. key_evidence 最多 3 条，counter_evidence 最多 3 条；**每一条都必须包含**\n"
        "   segment_id、time_range、observation、interpretation、modality_alignment、confidence。\n"
        "5. segment_id 与 time_range 必须严格使用以下候选时间窗之一，禁止生造或留空：\n"
        f"   {segments_brief}\n"
        "6. counter_evidence 字段中，请优先选择 global_assessment 为 conflict 或 inconclusive 的窗口；\n"
        "   如确无反向窗口，可返回空数组 []，但任何条目都必须带上合法的 segment_id/time_range。\n\n"
        f"{json.dumps(context, ensure_ascii=False, indent=2)}"
    )


def extract_json_object(text: str) -> dict:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", stripped, flags=re.S)
    if not match:
        raise ValueError("LLM 返回中未找到 JSON 对象")
    return json.loads(match.group(0))


SEG_ID_PATTERN = re.compile(r"\b(seg_\d{3,5})\b")
TIME_RANGE_PATTERNS = (
    re.compile(r"(\d{1,3}\.\d{1,3})\s*[-~–到至]\s*(\d{1,3}\.\d{1,3})\s*秒?"),
    re.compile(r"(\d{1,2}:\d{2}(?:\.\d{1,3})?)\s*[-~–到至]\s*(\d{1,2}:\d{2}(?:\.\d{1,3})?)"),
)


def _parse_segment_id_from_text(text: str) -> str | None:
    if not text:
        return None
    match = SEG_ID_PATTERN.search(text)
    return match.group(1) if match else None


def _parse_time_range_from_text(text: str) -> str | None:
    if not text:
        return None
    for pat in TIME_RANGE_PATTERNS:
        match = pat.search(text)
        if match:
            return f"{match.group(1)}-{match.group(2)}"
    return None


def _build_segment_pool(context: dict) -> list[dict]:
    seen: set[str] = set()
    pool: list[dict] = []
    for bucket in ("key_evidence", "counter_evidence", "uncertain_evidence"):
        for seg in context.get(bucket, []):
            sid = seg.get("segment_id")
            if not sid or sid in seen:
                continue
            seen.add(sid)
            pool.append(seg)
    return pool


def _enrich_evidence_item(item: dict, pool: list[dict]) -> dict:
    enriched = dict(item) if isinstance(item, dict) else {}
    text_pool = " ".join(
        str(enriched.get(field, ""))
        for field in ("observation", "interpretation", "reason", "modality_alignment")
        if enriched.get(field)
    )

    if not enriched.get("segment_id"):
        enriched["segment_id"] = _parse_segment_id_from_text(text_pool)
    if not enriched.get("time_range"):
        enriched["time_range"] = _parse_time_range_from_text(text_pool)

    by_id = {seg.get("segment_id"): seg for seg in pool if seg.get("segment_id")}
    by_range = {seg.get("time_range"): seg for seg in pool if seg.get("time_range")}

    if enriched.get("segment_id") in by_id:
        seg = by_id[enriched["segment_id"]]
        enriched.setdefault("time_range", seg.get("time_range"))
        if not enriched.get("time_range"):
            enriched["time_range"] = seg.get("time_range")
    if enriched.get("time_range") in by_range and not enriched.get("segment_id"):
        enriched["segment_id"] = by_range[enriched["time_range"]].get("segment_id")

    if enriched.get("segment_id") and not enriched.get("time_range"):
        seg = by_id.get(enriched["segment_id"])
        if seg:
            enriched["time_range"] = seg.get("time_range")

    return enriched


def _ensure_evidence_payload(
    raw_items: list,
    fallback_items: list[dict],
    pool: list[dict],
    *,
    minimum: int,
    limit: int,
) -> list[dict]:
    enriched: list[dict] = []
    used_ids: set[str] = set()

    for item in raw_items or []:
        if not isinstance(item, dict):
            continue
        normalized = _enrich_evidence_item(item, pool)
        sid = normalized.get("segment_id")
        if sid and sid in used_ids:
            continue
        if sid:
            used_ids.add(sid)
        enriched.append(normalized)
        if len(enriched) >= limit:
            break

    if len(enriched) < minimum:
        for item in fallback_items:
            if not isinstance(item, dict):
                continue
            normalized = _enrich_evidence_item(item, pool)
            sid = normalized.get("segment_id")
            if sid and sid in used_ids:
                continue
            if sid:
                used_ids.add(sid)
            enriched.append(normalized)
            if len(enriched) >= minimum or len(enriched) >= limit:
                break

    return enriched[:limit]


def sanitize_result(result: dict, context: dict) -> dict:
    fallback = fallback_result(context)
    assessment = result.get("global_assessment")
    if assessment not in {"consistent", "inconclusive", "conflict"}:
        assessment = fallback["global_assessment"]

    pool = _build_segment_pool(context)
    key_evidence = _ensure_evidence_payload(
        result.get("key_evidence") or [],
        fallback.get("key_evidence", []),
        pool,
        minimum=min(1, len(fallback.get("key_evidence", []))),
        limit=3,
    )
    counter_evidence = _ensure_evidence_payload(
        result.get("counter_evidence") or [],
        fallback.get("counter_evidence", []),
        pool,
        minimum=0,
        limit=3,
    )

    normalized = {
        "global_assessment": assessment,
        "executive_summary": result.get("executive_summary", fallback["executive_summary"]),
        "confidence_breakdown": result.get("confidence_breakdown", fallback["confidence_breakdown"]),
        "key_evidence": key_evidence,
        "counter_evidence": counter_evidence,
        "caveats": result.get("caveats", fallback["caveats"])[:4],
        "follow_up": result.get("follow_up", fallback["follow_up"])[:4],
    }
    if not isinstance(normalized["confidence_breakdown"], dict):
        normalized["confidence_breakdown"] = fallback["confidence_breakdown"]
    return normalized


def call_llm(prompt: str) -> tuple[dict, str]:
    load_dotenv()
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("缺少 DEEPSEEK_API_KEY")

    from openai import OpenAI  # noqa: WPS433

    client = OpenAI(api_key=api_key, base_url=BASE_URL)
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "你负责输出结构化分析报告。"
                    "你必须只返回 JSON，且内容审慎、可复核、不过度推断。"
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        timeout=180,
    )
    content = (response.choices[0].message.content or "").strip()
    return extract_json_object(content), content


def render_markdown(result: dict, context: dict) -> str:
    overview = context["session_overview"]
    voice_summary = overview.get("voice_summary", {})
    lines = [
        "# 多模态辅助分析报告",
        "",
        "## 1. 总览",
        f"- 全局判断：`{result['global_assessment']}`",
        f"- 分析模式：`{context.get('analysis_mode', 'multimodal')}`",
        f"- 执行摘要：{result['executive_summary']}",
        f"- 语音说明：{context.get('voice_note', '')}",
        "",
        "## 2. 会话信息",
        f"- 会话 ID：`{overview['session_id']}`",
        f"- 源视频：`{overview['source_video']['name']}`",
        f"- 时长：`{overview['source_video']['duration_sec']}s`",
        f"- AU 成功帧：`{overview['au_summary']['success_rows']}/{overview['au_summary']['rows']}`",
        f"- MOL 有效帧：`{overview['mol_summary']['valid_rows']}/{overview['mol_summary']['rows']}`",
        f"- 语音状态：`{voice_summary.get('transcript_status', 'unknown')}`",
        "",
        "## 3. 关键证据",
    ]
    for item in result.get("key_evidence", []):
        lines.extend(
            [
                f"- `{item['segment_id']}` `{item['time_range']}`",
                f"  观察：{item.get('observation', '')}",
                f"  解读：{item.get('interpretation', '')}",
                f"  对齐：`{item.get('modality_alignment', 'inconclusive')}`，置信度：`{item.get('confidence', 0.0)}`",
            ]
        )
    if context.get("knowledge_brief", {}).get("topics"):
        lines.extend(["", "## 4. 知识库约束"])
        for topic in context["knowledge_brief"]["topics"]:
            lines.append(f"- **{topic['title_zh']}**：{topic['implications_zh']}")
    lines.extend(["", "## 5. 注意事项"])
    for item in result.get("caveats", []):
        lines.append(f"- {item}")
    lines.extend(["", "## 6. 建议复核方向"])
    for item in result.get("follow_up", []):
        lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


def generate_report(report_dir: Path, session_summary: dict, segments: list[dict], knowledge_brief: dict, facs_knowledge: dict) -> dict:
    context = build_analysis_context(session_summary, segments, knowledge_brief, facs_knowledge)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "analysis_context.json").write_text(
        json.dumps(context, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    try:
        result, raw_response = call_llm(build_prompt(context))
        result = sanitize_result(result, context)
    except Exception as exc:
        raw_response = f"LLM 调用失败，已回退到规则化报告：{exc}"
        result = fallback_result(context)

    (report_dir / "raw_llm_response.txt").write_text(raw_response, encoding="utf-8")
    (report_dir / "analysis_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    markdown = render_markdown(result, context)
    (report_dir / "analysis_report.md").write_text(markdown, encoding="utf-8")
    return result
