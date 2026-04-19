from __future__ import annotations

import csv
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
AU_DIR = PROJECT_ROOT / "AU"
DEPS_DIR = AU_DIR / "deps"
ASSETS_DIR = DEPS_DIR / "openface_assets"
LANDMARK_MODEL = ASSETS_DIR / "LandmarkDetector" / "model" / "main_clnf_general.txt"
LANDMARK_ROOT = ASSETS_DIR / "LandmarkDetector"
AU_ROOT = ASSETS_DIR / "FaceAnalyser"
AU_LIST = [1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 25, 26, 28, 45]
AU_CLASS_ONLY = {28}
AU_INTENSITY_LIST = [au for au in AU_LIST if au not in AU_CLASS_ONLY]
EMA_ALPHA = 0.35
AU_ACTIVE_INT_THRESHOLD = 0.35
AU_ACTIVE_CLS_THRESHOLD = 0.5


def format_ms(ms: int) -> str:
    total_ms = max(0, int(ms))
    hours, rem = divmod(total_ms, 3600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02}.{millis:03}"


def load_bridge_module():
    os.add_dll_directory(str(DEPS_DIR))
    if str(DEPS_DIR) not in sys.path:
        sys.path.insert(0, str(DEPS_DIR))
    import openface_official_bridge as ofb  # noqa: WPS433

    return ofb


def normalize_au_name(name: str) -> str:
    digits = "".join(ch for ch in name if ch.isdigit())
    return f"AU{int(digits)}" if digits else name


def extract_aus(au_reg: dict, au_cls: dict) -> tuple[dict[int, float], dict[int, float]]:
    intensities: dict[int, float] = {}
    classes: dict[int, float] = {}
    for au in AU_LIST:
        key = f"AU{au}"
        intensity = 0.0
        cls_value = 0.0
        for raw_key, raw_value in au_reg.items():
            if normalize_au_name(str(raw_key)) == key:
                intensity = float(raw_value)
                break
        for raw_key, raw_value in au_cls.items():
            if normalize_au_name(str(raw_key)) == key:
                cls_value = float(raw_value)
                break
        intensities[au] = intensity
        classes[au] = cls_value
    return intensities, classes


class AUFrameProcessor:
    def __init__(self) -> None:
        if not LANDMARK_MODEL.exists():
            raise FileNotFoundError(f"未找到 OpenFace 模型: {LANDMARK_MODEL}")

        ofb = load_bridge_module()
        self.runtime = ofb.OpenFaceOfficialRuntime(
            str(LANDMARK_MODEL),
            str(LANDMARK_ROOT),
            str(AU_ROOT),
        )
        self.ema_int = {au: 0.0 for au in AU_INTENSITY_LIST}
        self.ema_cls = {au: 0.0 for au in AU_LIST}

    def process_frame(self, frame_bgr, t_sec: float) -> dict:
        result = self.runtime.process_bgr(frame_bgr, t_sec, True)
        success = bool(result["success"])
        au_int, au_cls = extract_aus(dict(result["au_reg"]), dict(result["au_cls"]))
        payload: dict[str, float] = {"success": float(success)}
        active_aus = []

        for au in AU_LIST:
            cls_value = au_cls[au] if success else 0.0
            self.ema_cls[au] = EMA_ALPHA * cls_value + (1.0 - EMA_ALPHA) * self.ema_cls[au] if success else 0.0
            if au in AU_CLASS_ONLY:
                payload[f"AU{au}_cls"] = round(self.ema_cls[au], 4)
                if self.ema_cls[au] >= AU_ACTIVE_CLS_THRESHOLD:
                    active_aus.append({"au": f"AU{au}", "score": round(self.ema_cls[au], 4)})
                continue

            intensity = au_int[au] if success else 0.0
            self.ema_int[au] = EMA_ALPHA * intensity + (1.0 - EMA_ALPHA) * self.ema_int[au] if success else 0.0
            payload[f"AU{au}_int"] = round(self.ema_int[au], 4)
            payload[f"AU{au}_cls"] = round(self.ema_cls[au], 4)
            payload[f"AU{au}_delta"] = round(self.ema_int[au], 4)

            if self.ema_int[au] >= AU_ACTIVE_INT_THRESHOLD or self.ema_cls[au] >= AU_ACTIVE_CLS_THRESHOLD:
                active_aus.append(
                    {
                        "au": f"AU{au}",
                        "intensity": round(self.ema_int[au], 4),
                        "classification": round(self.ema_cls[au], 4),
                    }
                )

        active_aus.sort(key=lambda item: item.get("intensity", item.get("score", 0.0)), reverse=True)
        return {
            "success": success,
            "payload": payload,
            "active_aus": active_aus[:6],
        }

    def close(self) -> None:
        self.runtime.reset()


def run_au_on_video(video_path: Path, output_csv: Path, video_meta: dict) -> dict:
    import cv2

    processor = AUFrameProcessor()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        processor.close()
        raise RuntimeError(f"无法打开视频: {video_path}")

    header = ["frame", "time", "success"]
    for au in AU_LIST:
        if au in AU_CLASS_ONLY:
            header.append(f"AU{au}_cls")
        else:
            header.extend([f"AU{au}_int", f"AU{au}_cls", f"AU{au}_delta"])

    frame_id = 0
    success_rows = 0
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    try:
        with output_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                t_ms = int(round((frame_id * 1000) / video_meta["fps"])) if video_meta["fps"] else 0
                result = processor.process_frame(frame, frame_id / video_meta["fps"] if video_meta["fps"] else 0.0)
                if result["success"]:
                    success_rows += 1
                row = [frame_id + 1, format_ms(t_ms), int(result["success"])]
                for au in AU_LIST:
                    if au in AU_CLASS_ONLY:
                        row.append(result["payload"].get(f"AU{au}_cls", 0.0))
                    else:
                        row.extend(
                            [
                                result["payload"].get(f"AU{au}_int", 0.0),
                                result["payload"].get(f"AU{au}_cls", 0.0),
                                result["payload"].get(f"AU{au}_delta", 0.0),
                            ]
                        )
                writer.writerow(row)
                frame_id += 1
    finally:
        cap.release()
        processor.close()

    return {
        "csv": str(output_csv),
        "rows": frame_id,
        "success_rows": success_rows,
        "time_range_ms": [0, video_meta["duration_ms"]],
        "baseline_strategy": "zero_baseline",
        "model_version": "openface_official_bridge",
    }
