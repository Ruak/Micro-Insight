from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean


sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
os.environ["PYTHONIOENCODING"] = "utf-8"

BASE_DIR = Path(__file__).parent.resolve()
PROJECT_ROOT = BASE_DIR.parent
PROMPT_FILE = BASE_DIR / "prompt_template.txt"
DEFAULT_BUNDLE_DIR = PROJECT_ROOT / "delivery" / "testvideo_en_llm_bundle"

INPUT_DIR_NAME = "03_llm"
RAW_DIR_NAME = "01_raw"
REPORT_DIR_NAME = "04_report"

BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL_NAME = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
ASSESSMENT_ENUM = {"consistent", "inconclusive", "conflict"}
MAX_KEY_EVIDENCE = 3
MAX_COUNTER_EVIDENCE = 3


def load_dotenv() -> None:
    for dotenv_path in (PROJECT_ROOT / ".env", BASE_DIR / ".env"):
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


def resolve_bundle_dir(bundle_dir: str | Path | None = None) -> Path:
    resolved = Path(bundle_dir).resolve() if bundle_dir else DEFAULT_BUNDLE_DIR.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"未找到 bundle 目录: {resolved}")
    return resolved


def ms_to_hhmmss(ms: int) -> str:
    total_ms = max(0, int(ms))
    hours, rem = divmod(total_ms, 3600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02}.{millis:03}"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def report_paths(bundle_dir: Path) -> dict[str, Path]:
    report_dir = bundle_dir / REPORT_DIR_NAME
    report_dir.mkdir(parents=True, exist_ok=True)
    return {
        "report_dir": report_dir,
        "analysis_result": report_dir / "analysis_result.json",
        "analysis_report": report_dir / "analysis_report.md",
        "analysis_context": report_dir / "analysis_context.json",
        "raw_llm_response": report_dir / "raw_llm_response.txt",
    }


def load_bundle_data(bundle_dir: Path) -> dict:
    input_dir = bundle_dir / INPUT_DIR_NAME
    raw_dir = bundle_dir / RAW_DIR_NAME
    data = {
        "bundle_dir": bundle_dir,
        "manifest": read_json(bundle_dir / "manifest.json"),
        "session_summary": read_json(input_dir / "session_summary.json"),
        "fusion_data": read_json(input_dir / "fusion_segments.json"),
        "knowledge_data": read_json(input_dir / "FACS-AU.json"),
        "voice_data": read_json(raw_dir / "voice_transcript_en.json"),
        "paths": report_paths(bundle_dir),
    }
    return data


def compact_segment(segment: dict) -> dict:
    au_signals = segment.get("au_signals", {})
    mol_signals = segment.get("mol_signals", {})
    dialogue_context = segment.get("dialogue_context", {})
    active_aus = sorted(
        au_signals.get("active_aus", []),
        key=lambda item: (float(item.get("int_peak", 0.0)), float(item.get("cls_mean", 0.0))),
        reverse=True,
    )[:6]
    utterances = [
        {
            "time_range": f'{ms_to_hhmmss(item["t_start_ms"])}-{ms_to_hhmmss(item["t_end_ms"])}',
            "text": item["text"],
        }
        for item in dialogue_context.get("utterances", [])
    ]
    return {
        "segment_id": segment.get("segment_id"),
        "time_range": f'{ms_to_hhmmss(segment.get("t_start_ms", 0))}-{ms_to_hhmmss(segment.get("t_end_ms", 0))}',
        "fusion_scores": segment.get("fusion_scores", {}),
        "au_signals": {
            "quality": au_signals.get("quality", {}),
            "active_aus": active_aus,
            "au_cooccurrence": au_signals.get("au_cooccurrence", []),
        },
        "mol_signals": mol_signals,
        "dialogue_context": {
            "transcript_status": dialogue_context.get("transcript_status"),
            "language": dialogue_context.get("language"),
            "topic_tags": dialogue_context.get("topic_tags", []),
            "utterances": utterances,
        },
        "evidence_refs": segment.get("evidence_refs", {}),
    }


def build_evidence_pack(bundle_data: dict) -> dict:
    segments = bundle_data["fusion_data"].get("segments", [])
    score = lambda seg: float(seg.get("fusion_scores", {}).get("evidence_strength", 0.0))
    uncertainty = lambda seg: float(seg.get("fusion_scores", {}).get("uncertainty", 1.0))
    agreement = lambda seg: float(seg.get("fusion_scores", {}).get("cross_modal_agreement", 0.0))

    sorted_segments = sorted(segments, key=lambda seg: (score(seg), -uncertainty(seg)), reverse=True)
    key_segments = [compact_segment(seg) for seg in sorted_segments[:4]]

    counter_candidates = [
        seg for seg in segments
        if seg.get("fusion_scores", {}).get("global_assessment") == "conflict" or agreement(seg) < 0.25
    ]
    counter_segments = [compact_segment(seg) for seg in sorted(counter_candidates, key=score, reverse=True)[:3]]

    uncertain_candidates = [seg for seg in segments if uncertainty(seg) >= 0.45]
    uncertain_segments = [compact_segment(seg) for seg in sorted(uncertain_candidates, key=uncertainty, reverse=True)[:3]]

    assessment_counts = Counter(seg.get("fusion_scores", {}).get("global_assessment", "inconclusive") for seg in segments)
    voice_summary = bundle_data["session_summary"].get("voice_summary", {})

    return {
        "session_overview": {
            "session_id": bundle_data["session_summary"].get("session_id"),
            "video": bundle_data["session_summary"].get("source_video", {}),
            "window_config": bundle_data["session_summary"].get("window_config", {}),
            "assessment_counts": dict(assessment_counts),
            "voice_summary": voice_summary,
            "au_summary": bundle_data["session_summary"].get("au_summary", {}),
            "mol_summary": bundle_data["session_summary"].get("mol_summary", {}),
        },
        "key_evidence": key_segments,
        "counter_evidence": counter_segments,
        "uncertainty_evidence": uncertain_segments,
        "knowledge_constraints": bundle_data["knowledge_data"],
    }


def build_prompt(evidence_pack: dict) -> str:
    template = PROMPT_FILE.read_text(encoding="utf-8")
    return template.replace("{{analysis_context}}", json.dumps(evidence_pack, ensure_ascii=False, indent=2))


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
        raise ValueError("LLM 输出中未找到 JSON 对象")
    return json.loads(match.group(0))


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _summary_confidence_from_evidence(evidence_pack: dict) -> dict:
    key_evidence = evidence_pack.get("key_evidence", [])
    if not key_evidence:
        return {
            "evidence_strength_mean": 0.0,
            "cross_modal_agreement_mean": 0.0,
            "uncertainty_mean": 1.0,
        }

    evidence_strength_values = [_safe_float(item.get("fusion_scores", {}).get("evidence_strength", 0.0)) for item in key_evidence]
    agreement_values = [_safe_float(item.get("fusion_scores", {}).get("cross_modal_agreement", 0.0)) for item in key_evidence]
    uncertainty_values = [_safe_float(item.get("fusion_scores", {}).get("uncertainty", 1.0), default=1.0) for item in key_evidence]
    return {
        "evidence_strength_mean": round(_clamp(mean(evidence_strength_values)), 4),
        "cross_modal_agreement_mean": round(_clamp(mean(agreement_values)), 4),
        "uncertainty_mean": round(_clamp(mean(uncertainty_values)), 4),
    }


def sanitize_result(result: dict, evidence_pack: dict) -> dict:
    if not isinstance(result, dict):
        return fallback_result(evidence_pack)

    normalized = dict(result)
    summary_conf = _summary_confidence_from_evidence(evidence_pack)
    confidence_breakdown = normalized.get("confidence_breakdown", {})
    if not isinstance(confidence_breakdown, dict):
        confidence_breakdown = {}
    normalized["confidence_breakdown"] = {
        "evidence_strength_mean": round(
            _clamp(_safe_float(confidence_breakdown.get("evidence_strength_mean", summary_conf["evidence_strength_mean"]))), 4
        ),
        "cross_modal_agreement_mean": round(
            _clamp(_safe_float(confidence_breakdown.get("cross_modal_agreement_mean", summary_conf["cross_modal_agreement_mean"]))), 4
        ),
        "uncertainty_mean": round(
            _clamp(_safe_float(confidence_breakdown.get("uncertainty_mean", summary_conf["uncertainty_mean"]))), 4
        ),
    }

    assessment = str(normalized.get("global_assessment", "")).strip().lower()
    if assessment not in ASSESSMENT_ENUM:
        assessment = "inconclusive"
    normalized["global_assessment"] = assessment

    normalized["executive_summary"] = str(normalized.get("executive_summary", "")).strip()
    if not normalized["executive_summary"]:
        normalized["executive_summary"] = fallback_result(evidence_pack).get("executive_summary", "")

    key_evidence = normalized.get("key_evidence", [])
    if not isinstance(key_evidence, list):
        key_evidence = []
    cleaned_key = []
    for item in key_evidence[:MAX_KEY_EVIDENCE]:
        if not isinstance(item, dict):
            continue
        modality_alignment = str(item.get("modality_alignment", "inconclusive")).strip().lower()
        if modality_alignment not in ASSESSMENT_ENUM:
            modality_alignment = "inconclusive"
        cleaned_key.append(
            {
                "segment_id": str(item.get("segment_id", "")),
                "time_range": str(item.get("time_range", "")),
                "observation": str(item.get("observation", "")),
                "interpretation": str(item.get("interpretation", "")),
                "modality_alignment": modality_alignment,
                "confidence": round(_clamp(_safe_float(item.get("confidence", 0.0))), 4),
            }
        )
    normalized["key_evidence"] = cleaned_key

    counter_evidence = normalized.get("counter_evidence", [])
    if not isinstance(counter_evidence, list):
        counter_evidence = []
    cleaned_counter = []
    for item in counter_evidence[:MAX_COUNTER_EVIDENCE]:
        if not isinstance(item, dict):
            continue
        cleaned_counter.append(
            {
                "segment_id": str(item.get("segment_id", "")),
                "time_range": str(item.get("time_range", "")),
                "reason": str(item.get("reason", "")),
            }
        )
    normalized["counter_evidence"] = cleaned_counter

    caveats = normalized.get("caveats", [])
    follow_up = normalized.get("follow_up", [])
    normalized["caveats"] = [str(x) for x in caveats] if isinstance(caveats, list) else []
    normalized["follow_up"] = [str(x) for x in follow_up] if isinstance(follow_up, list) else []
    return normalized


def fallback_result(evidence_pack: dict) -> dict:
    overview = evidence_pack["session_overview"]
    key_evidence = evidence_pack["key_evidence"]
    counter_evidence = evidence_pack["counter_evidence"]
    uncertainty_evidence = evidence_pack["uncertainty_evidence"]

    evidence_strength_values = [
        float(item["fusion_scores"].get("evidence_strength", 0.0))
        for item in key_evidence
    ]
    uncertainty_values = [
        float(item["fusion_scores"].get("uncertainty", 1.0))
        for item in key_evidence
    ]
    agreement_values = [
        float(item["fusion_scores"].get("cross_modal_agreement", 0.0))
        for item in key_evidence
    ]

    avg_evidence = round(mean(evidence_strength_values), 4) if evidence_strength_values else 0.0
    avg_uncertainty = round(mean(uncertainty_values), 4) if uncertainty_values else 1.0
    avg_agreement = round(mean(agreement_values), 4) if agreement_values else 0.0

    if overview["voice_summary"].get("transcript_status") != "ready":
        global_assessment = "inconclusive"
    elif avg_uncertainty >= 0.55:
        global_assessment = "inconclusive"
    elif avg_agreement >= 0.2:
        global_assessment = "consistent"
    else:
        global_assessment = "conflict"

    executive_summary = (
        "当前视频可提取到较完整的 AU 与 MOL 时序信号，但对话文本证据有限。"
        if overview["voice_summary"].get("transcript_status") == "ready"
        else "当前视频已完成 AU 与 MOL 检测，但 Voice 文本证据仍存在缺口，整体结论应按不充分证据理解。"
    )

    return {
        "global_assessment": global_assessment,
        "executive_summary": executive_summary,
        "confidence_breakdown": {
            "evidence_strength_mean": avg_evidence,
            "cross_modal_agreement_mean": avg_agreement,
            "uncertainty_mean": avg_uncertainty,
        },
        "key_evidence": [
            {
                "segment_id": item["segment_id"],
                "time_range": item["time_range"],
                "observation": (
                    f'AU 活跃数 {len(item["au_signals"]["active_aus"])}，'
                    f'MOL 主标签为 {item["mol_signals"].get("top1_label")}，'
                    f'转写片段数 {len(item["dialogue_context"]["utterances"])}'
                ),
                "interpretation": "该窗口提供了当前会话中较高强度的跨模态线索，但仍需结合反证窗口理解。",
                "modality_alignment": item["fusion_scores"].get("global_assessment"),
                "confidence": item["fusion_scores"].get("evidence_strength"),
            }
            for item in key_evidence[:3]
        ],
        "counter_evidence": [
            {
                "segment_id": item["segment_id"],
                "time_range": item["time_range"],
                "reason": "该窗口存在跨模态冲突或语音文本缺失，不能支持稳定单向结论。",
            }
            for item in counter_evidence[:3]
        ],
        "caveats": [
            "本结果仅表示线索一致性，不表示真实性、诚实性或心理诊断。",
            "Voice 模块只提供文本语境，不参与声学情绪判断。",
            "若 AU 跟踪失帧或转写缺失，结论应下调置信度。",
        ] + (
            ["当前 bundle 的 Voice 文本证据仍不足，应补做英语转写复核。"] if overview["voice_summary"].get("transcript_status") != "ready" else []
        ),
        "follow_up": [
            "复核关键窗口对应原视频帧与原始 AU/MOL 记录。",
            "对高冲突窗口补充人工标注，核对是否存在遮挡、侧脸或跟踪失效。",
            "在后续批量分析中固定使用同一 bundle 协议输入 LLM。",
        ],
        "top_uncertainty_segments": [
            {
                "segment_id": item["segment_id"],
                "time_range": item["time_range"],
                "uncertainty": item["fusion_scores"].get("uncertainty"),
            }
            for item in uncertainty_evidence[:3]
        ],
    }


def render_report(result: dict, bundle_data: dict) -> str:
    summary = bundle_data["session_summary"]
    voice_summary = summary.get("voice_summary", {})
    lines = [
        "# TestVedio 微表情综合分析报告",
        "",
        "## 1. 全局结论",
        f'- 结论枚举: `{result["global_assessment"]}`',
        f'- 摘要: {result["executive_summary"]}',
        f'- 证据强度均值: {result["confidence_breakdown"]["evidence_strength_mean"]}',
        f'- 跨模态一致度均值: {result["confidence_breakdown"]["cross_modal_agreement_mean"]}',
        f'- 不确定性均值: {result["confidence_breakdown"]["uncertainty_mean"]}',
        "",
        "## 2. 输入概况",
        f'- 视频: `{summary["source_video"]["name"]}`',
        f'- 时长: `{summary["source_video"]["duration_sec"]}s`',
        f'- AU 有效帧: `{summary["au_summary"]["success_rows"]}/{summary["au_summary"]["rows"]}`',
        f'- MOL 有效窗: `{summary["mol_summary"]["valid_rows"]}/{summary["mol_summary"]["rows"]}`',
        f'- Voice 状态: `{voice_summary.get("transcript_status")}`',
        f'- Voice 语言: `{voice_summary.get("language")}`',
        "",
        "## 3. 关键证据",
    ]

    for item in result.get("key_evidence", []):
        lines.extend(
            [
                f'- `{item["segment_id"]}` `{item["time_range"]}`',
                f'  观察: {item["observation"]}',
                f'  解释: {item["interpretation"]}',
                f'  一致性: `{item["modality_alignment"]}` 置信度 `{item["confidence"]}`',
            ]
        )

    lines.extend(["", "## 4. 反证与冲突"])
    if result.get("counter_evidence"):
        for item in result["counter_evidence"]:
            lines.extend(
                [
                    f'- `{item["segment_id"]}` `{item["time_range"]}`',
                    f'  原因: {item["reason"]}',
                ]
            )
    else:
        lines.append("- 未发现显著反证窗口。")

    lines.extend(["", "## 5. 局限与风险"])
    for item in result.get("caveats", []):
        lines.append(f"- {item}")

    lines.extend(["", "## 6. 后续建议"])
    for item in result.get("follow_up", []):
        lines.append(f"- {item}")

    if bundle_data["voice_data"].get("utterances"):
        lines.extend(["", "## 7. Voice Transcript 摘要"])
        for utterance in bundle_data["voice_data"]["utterances"]:
            lines.append(
                f'- `{ms_to_hhmmss(utterance["t_start_ms"])}-{ms_to_hhmmss(utterance["t_end_ms"])}` {utterance["text"]}'
            )

    return "\n".join(lines) + "\n"


def call_llm(prompt: str) -> tuple[dict, str]:
    load_dotenv()
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("缺少 DEEPSEEK_API_KEY 环境变量")

    from openai import OpenAI  # noqa: WPS433

    client = OpenAI(api_key=api_key, base_url=BASE_URL)
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是微表情、微动作与对话文本一致性分析助手。"
                    "你只能依据输入证据作答，必须使用中文，必须输出 JSON 对象，"
                    "不得输出医学诊断、法律判断、人格定性或虚构背景。"
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        timeout=180,
    )
    content = (response.choices[0].message.content or "").strip()
    return extract_json_object(content), content


def run_analysis(bundle_dir: str | Path | None = None) -> bool:
    bundle_path = resolve_bundle_dir(bundle_dir)
    bundle_data = load_bundle_data(bundle_path)
    evidence_pack = build_evidence_pack(bundle_data)
    bundle_data["paths"]["analysis_context"].write_text(
        json.dumps(evidence_pack, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    result = None
    raw_response = ""
    try:
        prompt = build_prompt(evidence_pack)
        result, raw_response = call_llm(prompt)
    except Exception as exc:
        raw_response = f"LLM 调用失败，已退回本地规则报告:\n{exc}"
        result = fallback_result(evidence_pack)
    result = sanitize_result(result, evidence_pack)

    bundle_data["paths"]["raw_llm_response"].write_text(raw_response, encoding="utf-8")
    report_markdown = render_report(result, bundle_data)

    payload = {
        "session_id": bundle_data["session_summary"].get("session_id"),
        "bundle_dir": str(bundle_path),
        "model": MODEL_NAME,
        "base_url": BASE_URL,
        "global_assessment": result.get("global_assessment", "inconclusive"),
        "confidence_breakdown": result.get("confidence_breakdown", {}),
        "executive_summary": result.get("executive_summary", ""),
        "key_evidence": result.get("key_evidence", []),
        "counter_evidence": result.get("counter_evidence", []),
        "caveats": result.get("caveats", []),
        "follow_up": result.get("follow_up", []),
        "lineage": {
            "manifest": "manifest.json",
            "session_summary": f"{INPUT_DIR_NAME}/session_summary.json",
            "fusion_segments": f"{INPUT_DIR_NAME}/fusion_segments.json",
            "knowledge_base": f"{INPUT_DIR_NAME}/FACS-AU.json",
            "voice_transcript": f"{RAW_DIR_NAME}/voice_transcript_en.json",
        },
    }

    bundle_data["paths"]["analysis_result"].write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    bundle_data["paths"]["analysis_report"].write_text(report_markdown, encoding="utf-8")
    return True


if __name__ == "__main__":
    target_bundle = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
    run_analysis(target_bundle)
