from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path


BASE_DIR = Path(__file__).parent.resolve()
OUTPUTS_DIR = BASE_DIR / "outputs"


def format_ms(ms: int) -> str:
    total_ms = max(0, int(ms))
    hours, rem = divmod(total_ms, 3600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02}.{millis:03}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AU 离线视频分析")
    parser.add_argument("input", type=str, help="输入视频路径")
    parser.add_argument("--output", type=str, default="", help="输出 CSV 路径")
    return parser.parse_args()


def resolve_output_path(video_path: Path, output_arg: str) -> Path:
    if output_arg:
        return Path(output_arg).resolve()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return OUTPUTS_DIR / f"OPENFACE_OFFLINE_{video_path.stem}_{timestamp}.csv"


def run_video(video_path: Path, output_path: Path | None = None) -> Path:
    import cv2
    from openface_official_runtime import (
        AU_CLASS_ONLY,
        AU_INTENSITY_LIST,
        AU_LIST,
        AU_ROOT,
        EMA_ALPHA,
        LANDMARK_MODEL,
        LANDMARK_ROOT,
        build_personal_baseline,
        extract_aus,
        load_bridge_module,
    )

    if not LANDMARK_MODEL.exists():
        raise FileNotFoundError(
            f"未找到官方跟踪模型: {LANDMARK_MODEL}\n"
            "先运行: python AU/setup/prepare_openface_assets.py"
        )
    if not video_path.exists():
        raise FileNotFoundError(f"未找到输入视频: {video_path}")

    ofb = load_bridge_module()
    runtime = ofb.OpenFaceOfficialRuntime(
        str(LANDMARK_MODEL),
        str(LANDMARK_ROOT),
        str(AU_ROOT),
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        runtime.reset()
        raise RuntimeError(f"无法打开视频: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    out_csv = output_path or resolve_output_path(video_path, "")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    baseline = build_personal_baseline(runtime)
    header = ["frame", "time", "success"]
    for au in AU_LIST:
        if au in AU_CLASS_ONLY:
            header.append(f"AU{au}_cls")
        else:
            header.extend([f"AU{au}_int", f"AU{au}_cls", f"AU{au}_delta"])

    ema_int = {au: 0.0 for au in AU_INTENSITY_LIST}
    ema_cls = {au: 0.0 for au in AU_LIST}
    frame_id = 0

    try:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                t_ms = int(round(frame_id * 1000 / fps)) if fps else 0
                t_sec = frame_id / fps if fps else 0.0
                result = runtime.process_bgr(frame, t_sec, True)
                success = bool(result["success"])
                au_int, au_cls_values = extract_aus(dict(result["au_reg"]), dict(result["au_cls"]))

                row = [frame_id + 1, format_ms(t_ms), int(success)]
                for au in AU_LIST:
                    cls_value = au_cls_values[au] if success else 0.0
                    ema_cls[au] = EMA_ALPHA * cls_value + (1.0 - EMA_ALPHA) * ema_cls[au] if success else 0.0

                    if au in AU_CLASS_ONLY:
                        row.append(round(ema_cls[au], 4))
                        continue

                    intensity = au_int[au] if success else 0.0
                    ema_int[au] = EMA_ALPHA * intensity + (1.0 - EMA_ALPHA) * ema_int[au] if success else 0.0
                    delta = ema_int[au] - baseline[au]
                    row.extend([round(ema_int[au], 4), round(ema_cls[au], 4), round(delta, 4)])

                writer.writerow(row)
                frame_id += 1
    finally:
        cap.release()
        runtime.reset()

    return out_csv


def main() -> None:
    args = parse_args()
    video_path = Path(args.input).resolve()
    output_path = resolve_output_path(video_path, args.output)
    print(f"开始处理 AU: {video_path}")
    saved_path = run_video(video_path, output_path)
    print(f"AU 输出已保存: {saved_path}")


if __name__ == "__main__":
    main()
