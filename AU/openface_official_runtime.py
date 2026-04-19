from __future__ import annotations

import csv
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable

import cv2


BASE_DIR = Path(__file__).parent.resolve()
DEPS_DIR = BASE_DIR / "deps"
OUTPUTS_DIR = BASE_DIR / "outputs"
ASSETS_DIR = DEPS_DIR / "openface_assets"
LANDMARK_MODEL = ASSETS_DIR / "LandmarkDetector" / "model" / "main_clnf_general.txt"
LANDMARK_ROOT = ASSETS_DIR / "LandmarkDetector"
AU_ROOT = ASSETS_DIR / "FaceAnalyser"
AU_LIST = [1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 25, 26, 28, 45]
AU_CLASS_ONLY = {28}
AU_INTENSITY_LIST = [au for au in AU_LIST if au not in AU_CLASS_ONLY]
EMA_ALPHA = 0.35
BASELINE_INPUT_DIR = BASE_DIR / "baseline_inputs"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
BASELINE_MAX_VIDEO_FRAMES = 120
BASELINE_VIDEO_FRAME_STEP = 5


def load_bridge_module():
    # Ensure local runtime DLLs (openblas/flang/libomp) can be resolved.
    os.add_dll_directory(str(DEPS_DIR))
    if str(DEPS_DIR) not in sys.path:
        sys.path.insert(0, str(DEPS_DIR))
    # Optional: user can point to opencv_world410.dll directory.
    opencv_dll_dir = os.environ.get("OPENFACE_OPENCV_DLL_DIR")
    if opencv_dll_dir:
        os.add_dll_directory(opencv_dll_dir)

    import openface_official_bridge as ofb  # noqa: WPS433

    return ofb


def normalize_au_name(name: str) -> str:
    # OpenFace returns names like AU01_r, AU12_c etc in some paths.
    # We normalize to AU{id}.
    digits = "".join(ch for ch in name if ch.isdigit())
    if not digits:
        return name
    return f"AU{int(digits)}"


def extract_aus(au_reg: dict, au_cls: dict) -> tuple[dict[int, float], dict[int, float]]:
    intensities: dict[int, float] = {}
    classes: dict[int, float] = {}
    for au in AU_LIST:
        key = f"AU{au}"
        intensity = 0.0
        cls_value = 0.0
        for k, v in au_reg.items():
            if normalize_au_name(str(k)) == key:
                intensity = float(v)
                break
        for k, v in au_cls.items():
            if normalize_au_name(str(k)) == key:
                cls_value = float(v)
                break
        intensities[au] = intensity
        classes[au] = cls_value
    return intensities, classes


def iter_baseline_media_files() -> Iterable[Path]:
    if not BASELINE_INPUT_DIR.exists():
        return []
    files = [p for p in BASELINE_INPUT_DIR.iterdir() if p.is_file()]
    files.sort(key=lambda p: p.name.lower())
    return files


def build_personal_baseline(runtime) -> dict[int, float]:
    BASELINE_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    files = list(iter_baseline_media_files())
    baseline_samples = {au: [] for au in AU_INTENSITY_LIST}
    for media_path in files:
        suffix = media_path.suffix.lower()
        if suffix in IMAGE_EXTS:
            image = cv2.imread(str(media_path))
            if image is None:
                continue
            t_sec = cv2.getTickCount() / cv2.getTickFrequency()
            result = runtime.process_bgr(image, t_sec, True)
            if bool(result["success"]):
                au_int, _ = extract_aus(dict(result["au_reg"]), dict(result["au_cls"]))
                for au in AU_INTENSITY_LIST:
                    baseline_samples[au].append(au_int[au])
        elif suffix in VIDEO_EXTS:
            cap = cv2.VideoCapture(str(media_path))
            if not cap.isOpened():
                continue
            frame_idx = 0
            accepted = 0
            while accepted < BASELINE_MAX_VIDEO_FRAMES:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                if frame_idx % BASELINE_VIDEO_FRAME_STEP != 0:
                    continue
                t_sec = cv2.getTickCount() / cv2.getTickFrequency()
                result = runtime.process_bgr(frame, t_sec, True)
                if not bool(result["success"]):
                    continue
                au_int, _ = extract_aus(dict(result["au_reg"]), dict(result["au_cls"]))
                for au in AU_INTENSITY_LIST:
                    baseline_samples[au].append(au_int[au])
                accepted += 1
            cap.release()

    baseline = {}
    for au in AU_INTENSITY_LIST:
        vals = baseline_samples[au]
        baseline[au] = sum(vals) / len(vals) if vals else 0.0
    runtime.reset()
    return baseline


def run_webcam(device_id: int = 0) -> Path:
    if not LANDMARK_MODEL.exists():
        raise FileNotFoundError(
            f"未找到官方跟踪模型: {LANDMARK_MODEL}\n"
            "先运行: python AU/setup/prepare_openface_assets.py"
        )

    ofb = load_bridge_module()
    runtime = ofb.OpenFaceOfficialRuntime(
        str(LANDMARK_MODEL),
        str(LANDMARK_ROOT),
        str(AU_ROOT),
    )
    baseline = build_personal_baseline(runtime)
    baseline_samples_count = sum(1 for _ in iter_baseline_media_files())
    print(
        f"[baseline] dir={BASELINE_INPUT_DIR} files={baseline_samples_count} "
        f"(无有效人脸样本时基线默认0)"
    )
    cap = cv2.VideoCapture(device_id, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头: {device_id}")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUTPUTS_DIR / f"OPENFACE_OFFICIAL_AU_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    header = ["frame", "time", "success"]
    for au in AU_LIST:
        if au in AU_CLASS_ONLY:
            header.append(f"AU{au}_cls")
        else:
            header.extend([f"AU{au}_int", f"AU{au}_cls", f"AU{au}_delta"])

    ema_int = {au: 0.0 for au in AU_INTENSITY_LIST}
    ema_cls = {au: 0.0 for au in AU_LIST}
    frame_id = 0
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_id += 1
            ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]

            t_sec = cv2.getTickCount() / cv2.getTickFrequency()
            result = runtime.process_bgr(frame, t_sec, True)
            success = bool(result["success"])
            au_reg = dict(result["au_reg"])
            au_cls = dict(result["au_cls"])
            au_int, au_cls_values = extract_aus(au_reg, au_cls)

            row = [frame_id, ts, int(success)]
            vis = frame.copy()
            for i, au in enumerate(AU_LIST):
                key = f"AU{au}"
                intensity = au_int[au]
                cls_value = au_cls_values[au]

                if success:
                    if au not in AU_CLASS_ONLY:
                        ema_int[au] = EMA_ALPHA * intensity + (1.0 - EMA_ALPHA) * ema_int[au]
                    ema_cls[au] = EMA_ALPHA * cls_value + (1.0 - EMA_ALPHA) * ema_cls[au]
                else:
                    # success filtering: invalid tracking frame outputs zeros.
                    if au not in AU_CLASS_ONLY:
                        ema_int[au] = 0.0
                    ema_cls[au] = 0.0

                out_cls = ema_cls[au]
                if au in AU_CLASS_ONLY:
                    row.append(round(out_cls, 3))
                    vis_text = f"{key}:cls{out_cls:.2f}"
                else:
                    out_int = ema_int[au]
                    out_delta = out_int - baseline[au]
                    row.extend([round(out_int, 3), round(out_cls, 3), round(out_delta, 3)])
                    vis_text = f"{key}:{out_int:.2f}|d{out_delta:.2f}"

                x = 10 + (i // 8) * 220
                y = 28 + (i % 8) * 24
                cv2.putText(
                    vis,
                    vis_text,
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                )

            cv2.putText(
                vis,
                f"track_success={int(success)}",
                (10, vis.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0) if success else (0, 0, 255),
                2,
            )
            writer.writerow(row)
            cv2.imshow("OpenFace official runtime (Python bridge)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    return out_csv


if __name__ == "__main__":
    path = run_webcam(0)
    print(f"Done. Saved: {path}")
