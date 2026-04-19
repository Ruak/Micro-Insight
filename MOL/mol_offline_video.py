from __future__ import annotations

import argparse
import csv
from collections import deque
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
    try:
        import torch

        default_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        default_device = "cpu"

    parser = argparse.ArgumentParser(description="MOL 离线视频分析")
    parser.add_argument("input", type=str, help="输入视频路径")
    parser.add_argument("--output", type=str, default="", help="输出 CSV 路径")
    parser.add_argument("--model_path", type=str, default="MOL_CASME2_GPU_bs4_CASME2_01_5cls.pth")
    parser.add_argument("--device", type=str, default=default_device)
    parser.add_argument("--cls", type=int, default=5, help="类别数")
    parser.add_argument("--neighbor_num", type=int, default=4)
    parser.add_argument("--window_size", type=int, default=8, help="时序窗口长度")
    parser.add_argument("--input_size", type=int, default=128, help="输入尺寸")
    parser.add_argument("--labels", type=str, default="", help="逗号分隔标签名")
    return parser.parse_args()


def resolve_output_path(video_path: Path, output_arg: str) -> Path:
    if output_arg:
        return Path(output_arg).resolve()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return OUTPUTS_DIR / f"MOL_OFFLINE_{video_path.stem}_{timestamp}.csv"


def run_video(args: argparse.Namespace, video_path: Path, output_path: Path | None = None) -> Path:
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F

    from mol_official_runtime import (
        build_face_detector,
        load_model,
        preprocess_frame,
        resolve_labels,
    )

    if not video_path.exists():
        raise FileNotFoundError(f"未找到输入视频: {video_path}")

    model_path = BASE_DIR / args.model_path
    if not model_path.exists():
        raise FileNotFoundError(f"未找到模型文件: {model_path}")

    device = torch.device(args.device)
    labels = resolve_labels(args.labels, args.cls)
    model = load_model(model_path, device, args.cls, args.neighbor_num)
    detector = build_face_detector()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    out_csv = output_path or resolve_output_path(video_path, "")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    header = ["frame", "time", "pred_idx", "pred_label", "pred_score"]
    for idx in range(args.cls):
        header.append(f"p{idx}")

    frame_buffer = deque(maxlen=args.window_size)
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
                face, _ = preprocess_frame(frame, detector, args.input_size)
                frame_buffer.append(face)

                pred_idx = -1
                pred_label = "warming_up"
                pred_score = 0.0
                probs = [0.0] * args.cls

                if len(frame_buffer) == args.window_size:
                    clip = torch.from_numpy(np.stack(list(frame_buffer))).to(dtype=torch.float32, device=device)
                    clip = clip.unsqueeze(0).unsqueeze(0)
                    with torch.no_grad():
                        pred_mer, _, _ = model(clip)
                        prob_tensor = F.softmax(pred_mer, dim=1)[0]
                        pred_idx = int(torch.argmax(prob_tensor).item())
                        pred_score = float(prob_tensor[pred_idx].item())
                        probs = [float(x) for x in prob_tensor.tolist()]
                        pred_label = labels[pred_idx]

                row = [frame_id + 1, format_ms(t_ms), pred_idx, pred_label, round(pred_score, 4)]
                writer.writerow(row + [round(prob, 4) for prob in probs])
                frame_id += 1
    finally:
        cap.release()

    return out_csv


def main() -> None:
    args = parse_args()
    video_path = Path(args.input).resolve()
    output_path = resolve_output_path(video_path, args.output)
    print(f"开始处理 MOL: {video_path}")
    saved_path = run_video(args, video_path, output_path)
    print(f"MOL 输出已保存: {saved_path}")


if __name__ == "__main__":
    main()
