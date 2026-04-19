from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean


BASE_DIR = Path(__file__).parent.resolve()
PROJECT_ROOT = BASE_DIR.parent
AU_OUTPUTS_DIR = PROJECT_ROOT / "AU" / "outputs"
MOL_OUTPUTS_DIR = PROJECT_ROOT / "MOL" / "outputs"

FUSION_SEGMENTS_FILE = BASE_DIR / "fusion_segments.json"
SESSION_SUMMARY_FILE = BASE_DIR / "session_summary.json"

WINDOW_MS = 2000
STEP_MS = 500
AU_ACTIVE_INT_THRESHOLD = 0.35
AU_ACTIVE_CLS_THRESHOLD = 0.5

MOL_LABEL_MAP = {
    "class_0": "surprise",
    "class_1": "happiness",
    "class_2": "disgust",
    "class_3": "repression",
    "class_4": "others",
}


@dataclass
class TimedRow:
    t_ms: int
    payload: dict


def _parse_time_to_ms(time_str: str) -> int:
    dt = datetime.strptime(time_str, "%H:%M:%S.%f")
    return ((dt.hour * 3600 + dt.minute * 60 + dt.second) * 1000) + int(dt.microsecond / 1000)


def _latest_csv(directory: Path, prefix: str) -> Path:
    files = sorted(directory.glob(f"{prefix}*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise FileNotFoundError(f"在 {directory} 中未找到 {prefix}*.csv")
    return files[0]


def _safe_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _load_au_rows(path: Path) -> tuple[list[TimedRow], dict]:
    rows: list[TimedRow] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        raw_rows = list(reader)

    if not raw_rows:
        return rows, {"rows": 0, "success_rows": 0, "time_range_ms": [0, 0]}

    t0 = _parse_time_to_ms(raw_rows[0]["time"])
    success_count = 0

    for row in raw_rows:
        t_ms = _parse_time_to_ms(row["time"]) - t0
        success = int(float(row.get("success", "0"))) == 1
        if success:
            success_count += 1
        rows.append(TimedRow(t_ms=t_ms, payload=row))

    summary = {
        "rows": len(raw_rows),
        "success_rows": success_count,
        "time_range_ms": [rows[0].t_ms, rows[-1].t_ms],
    }
    return rows, summary


def _load_mol_rows(path: Path) -> tuple[list[TimedRow], dict]:
    rows: list[TimedRow] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        raw_rows = list(reader)

    if not raw_rows:
        return rows, {"rows": 0, "valid_rows": 0, "time_range_ms": [0, 0]}

    t0 = _parse_time_to_ms(raw_rows[0]["time"])
    valid_count = 0
    for row in raw_rows:
        t_ms = _parse_time_to_ms(row["time"]) - t0
        pred_idx = int(float(row.get("pred_idx", "-1")))
        if pred_idx >= 0:
            valid_count += 1
        rows.append(TimedRow(t_ms=t_ms, payload=row))

    summary = {
        "rows": len(raw_rows),
        "valid_rows": valid_count,
        "time_range_ms": [rows[0].t_ms, rows[-1].t_ms],
    }
    return rows, summary


def _window_slice(rows: list[TimedRow], start_ms: int, end_ms: int) -> list[TimedRow]:
    return [r for r in rows if start_ms <= r.t_ms < end_ms]


def _collect_au_signals(window_rows: list[TimedRow]) -> dict:
    valid_rows = [r for r in window_rows if int(float(r.payload.get("success", "0"))) == 1]
    if not valid_rows:
        return {
            "active_aus": [],
            "au_cooccurrence": [],
            "quality": {"success_ratio": 0.0, "dropped_frames": len(window_rows)},
        }

    first_payload = valid_rows[0].payload
    int_cols = [k for k in first_payload.keys() if k.endswith("_int")]
    cls_cols = [k for k in first_payload.keys() if k.endswith("_cls")]
    delta_cols = [k for k in first_payload.keys() if k.endswith("_delta")]

    active_aus = []
    active_names = []
    for cls_col in cls_cols:
        au_name = cls_col.replace("_cls", "")
        int_col = f"{au_name}_int"
        delta_col = f"{au_name}_delta"

        cls_vals = [_safe_float(r.payload.get(cls_col, "0")) for r in valid_rows]
        int_vals = [_safe_float(r.payload.get(int_col, "0")) for r in valid_rows] if int_col in int_cols else []
        delta_vals = [_safe_float(r.payload.get(delta_col, "0")) for r in valid_rows] if delta_col in delta_cols else []

        cls_mean = mean(cls_vals) if cls_vals else 0.0
        int_mean = mean(int_vals) if int_vals else 0.0
        int_peak = max(int_vals) if int_vals else 0.0
        delta_mean = mean(delta_vals) if delta_vals else 0.0

        is_active = (int_peak >= AU_ACTIVE_INT_THRESHOLD) or (cls_mean >= AU_ACTIVE_CLS_THRESHOLD)
        if is_active:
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
        cooccurrence.append({"pattern": " + ".join(sorted(active_names[:4])), "support": round(len(valid_rows) / max(1, len(window_rows)), 4)})

    return {
        "active_aus": active_aus,
        "au_cooccurrence": cooccurrence,
        "quality": {
            "success_ratio": round(len(valid_rows) / max(1, len(window_rows)), 4),
            "dropped_frames": len(window_rows) - len(valid_rows),
        },
    }


def _collect_mol_signals(window_rows: list[TimedRow]) -> dict:
    valid_rows = []
    for r in window_rows:
        pred_idx = int(float(r.payload.get("pred_idx", "-1")))
        if pred_idx >= 0:
            valid_rows.append(r)

    if not valid_rows:
        return {
            "top1_label": "none",
            "top1_prob_mean": 0.0,
            "top1_prob_peak": 0.0,
            "entropy_mean": 1.0,
            "valid_ratio": 0.0,
        }

    label_counts: dict[str, int] = {}
    probs_for_top_label = []
    entropy_values = []

    for r in valid_rows:
        raw_label = r.payload.get("pred_label", "unknown")
        label = MOL_LABEL_MAP.get(raw_label, raw_label)
        label_counts[label] = label_counts.get(label, 0) + 1

        prob_cols = sorted([k for k in r.payload.keys() if k.startswith("p") and k[1:].isdigit()], key=lambda x: int(x[1:]))
        probs = [_safe_float(r.payload.get(c, "0")) for c in prob_cols]
        if probs:
            probs = [max(0.0, p) for p in probs]
            s = sum(probs)
            if s > 0:
                norm = [p / s for p in probs]
            else:
                norm = [0.0 for _ in probs]
            entropy = 0.0
            for p in norm:
                if p > 0:
                    entropy -= p * math.log(p + 1e-12)
            max_entropy = math.log(len(norm) + 1e-12) if len(norm) > 1 else 1.0
            entropy_values.append(entropy / max_entropy if max_entropy > 0 else 0.0)

        probs_for_top_label.append(_safe_float(r.payload.get("pred_score", "0")))

    top_label = sorted(label_counts.items(), key=lambda x: x[1], reverse=True)[0][0]

    return {
        "top1_label": top_label,
        "top1_prob_mean": round(mean(probs_for_top_label), 4),
        "top1_prob_peak": round(max(probs_for_top_label), 4),
        "entropy_mean": round(mean(entropy_values), 4) if entropy_values else 1.0,
        "valid_ratio": round(len(valid_rows) / max(1, len(window_rows)), 4),
    }


def build_fusion_files() -> tuple[Path, Path]:
    au_csv = _latest_csv(AU_OUTPUTS_DIR, "OPENFACE_OFFICIAL_AU_")
    mol_csv = _latest_csv(MOL_OUTPUTS_DIR, "MOL_RT_")

    au_rows, au_summary = _load_au_rows(au_csv)
    mol_rows, mol_summary = _load_mol_rows(mol_csv)

    if not au_rows or not mol_rows:
        raise RuntimeError("AU 或 MOL 输出为空，无法构建融合输入。")

    global_start = min(au_rows[0].t_ms, mol_rows[0].t_ms)
    global_end = max(au_rows[-1].t_ms, mol_rows[-1].t_ms)

    segments = []
    segment_id = 0
    t = global_start
    while t <= global_end:
        start_ms = t
        end_ms = t + WINDOW_MS
        au_win = _window_slice(au_rows, start_ms, end_ms)
        mol_win = _window_slice(mol_rows, start_ms, end_ms)
        if not au_win and not mol_win:
            t += STEP_MS
            continue

        au_signals = _collect_au_signals(au_win)
        mol_signals = _collect_mol_signals(mol_win)
        uncertainty = round(min(1.0, (mol_signals["entropy_mean"] + (1.0 - au_signals["quality"]["success_ratio"])) / 2.0), 4)

        evidence_strength = round(
            min(
                1.0,
                0.4 * min(1.0, len(au_signals["active_aus"]) / 4.0)
                + 0.4 * mol_signals["top1_prob_mean"]
                + 0.2 * au_signals["quality"]["success_ratio"],
            ),
            4,
        )

        cross_modal_agreement = round(max(0.0, 1.0 - abs(mol_signals["top1_prob_mean"] - au_signals["quality"]["success_ratio"])), 4)

        if uncertainty >= 0.65:
            global_assessment = "inconclusive"
        elif cross_modal_agreement >= 0.6:
            global_assessment = "consistent"
        else:
            global_assessment = "conflict"

        segments.append(
            {
                "segment_id": f"seg_{segment_id:04d}",
                "t_start_ms": start_ms,
                "t_end_ms": end_ms,
                "au_signals": au_signals,
                "mol_signals": mol_signals,
                "dialogue_context": {"utterances": [], "topic_tags": []},
                "fusion_scores": {
                    "evidence_strength": evidence_strength,
                    "cross_modal_agreement": cross_modal_agreement,
                    "uncertainty": uncertainty,
                    "global_assessment": global_assessment,
                },
                "evidence_refs": {
                    "au_source": au_csv.name,
                    "mol_source": mol_csv.name,
                    "au_frame_range": [au_win[0].payload["frame"], au_win[-1].payload["frame"]] if au_win else [],
                    "mol_frame_range": [mol_win[0].payload["frame"], mol_win[-1].payload["frame"]] if mol_win else [],
                },
            }
        )
        segment_id += 1
        t += STEP_MS

    session_summary = {
        "session_id": datetime.now().strftime("session_%Y%m%d_%H%M%S"),
        "source_files": {"au_csv": str(au_csv), "mol_csv": str(mol_csv)},
        "window_config": {"window_ms": WINDOW_MS, "step_ms": STEP_MS},
        "au_summary": au_summary,
        "mol_summary": mol_summary,
        "segment_count": len(segments),
        "label_map": MOL_LABEL_MAP,
    }

    with FUSION_SEGMENTS_FILE.open("w", encoding="utf-8") as f:
        json.dump({"segments": segments}, f, ensure_ascii=False, indent=2)
    with SESSION_SUMMARY_FILE.open("w", encoding="utf-8") as f:
        json.dump(session_summary, f, ensure_ascii=False, indent=2)

    return FUSION_SEGMENTS_FILE, SESSION_SUMMARY_FILE


if __name__ == "__main__":
    fusion_path, summary_path = build_fusion_files()
    print(f"✅ 已生成融合输入: {fusion_path}")
    print(f"✅ 已生成会话摘要: {summary_path}")
