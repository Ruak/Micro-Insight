from __future__ import annotations

import csv
import sys
from collections import deque
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MOL_DIR = PROJECT_ROOT / "MOL"
MOL_LABELS = ["surprise", "happiness", "disgust", "repression", "others"]


def format_ms(ms: int) -> str:
    total_ms = max(0, int(ms))
    hours, rem = divmod(total_ms, 3600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02}.{millis:03}"


def load_model(device_name: str = "cpu"):
    import torch

    if str(MOL_DIR) not in sys.path:
        sys.path.insert(0, str(MOL_DIR))
    from MOL_model import MOL  # noqa: WPS433

    args = type("Args", (), {"cls": 5, "neighbor_num": 4})()
    device = torch.device(device_name)
    model = MOL(args).to(device)
    checkpoint_path = MOL_DIR / "MOL_CASME2_GPU_bs4_CASME2_01_5cls.pth"
    checkpoint = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    model.load_state_dict(checkpoint, strict=False)
    model.eval()
    return model, device


def build_face_detector():
    import cv2

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    return cv2.CascadeClassifier(str(cascade_path))


def preprocess_frame(frame_bgr, detector, input_size: int = 128):
    import cv2

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
        face = gray[y : y + h, x : x + w]
    else:
        face = gray
    face = cv2.resize(face, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    return face.astype("float32") / 255.0


class MOLFrameProcessor:
    def __init__(self, device_name: str = "cpu", window_size: int = 8) -> None:
        self.model, self.device = load_model(device_name)
        self.detector = build_face_detector()
        self.window_size = window_size
        self.frame_buffer = deque(maxlen=window_size)

    def process_frame(self, frame_bgr) -> dict:
        import numpy as np
        import torch
        import torch.nn.functional as F

        face = preprocess_frame(frame_bgr, self.detector)
        self.frame_buffer.append(face)

        pred_idx = -1
        pred_label = "warming_up"
        pred_score = 0.0
        probs = [0.0] * len(MOL_LABELS)

        if len(self.frame_buffer) == self.window_size:
            clip = torch.from_numpy(np.stack(list(self.frame_buffer))).to(dtype=torch.float32, device=self.device)
            clip = clip.unsqueeze(0).unsqueeze(0)
            with torch.no_grad():
                pred_mer, _, _ = self.model(clip)
                prob_tensor = F.softmax(pred_mer, dim=1)[0]
                pred_idx = int(torch.argmax(prob_tensor).item())
                pred_score = float(prob_tensor[pred_idx].item())
                probs = [float(x) for x in prob_tensor.tolist()]
                pred_label = MOL_LABELS[pred_idx]

        return {
            "pred_idx": pred_idx,
            "pred_label": pred_label,
            "pred_score": round(pred_score, 4),
            "distribution": {f"p{i}": round(prob, 4) for i, prob in enumerate(probs)},
            "buffer_fill": len(self.frame_buffer),
            "buffer_ready": len(self.frame_buffer) == self.window_size,
        }


def run_mol_on_video(video_path: Path, output_csv: Path, video_meta: dict, device_name: str = "cpu") -> dict:
    import cv2

    processor = MOLFrameProcessor(device_name=device_name)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    frame_id = 0
    valid_rows = 0
    header = ["frame", "time", "pred_idx", "pred_label", "pred_score", "p0", "p1", "p2", "p3", "p4"]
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
                result = processor.process_frame(frame)
                if result["pred_idx"] >= 0:
                    valid_rows += 1
                writer.writerow(
                    [
                        frame_id + 1,
                        format_ms(t_ms),
                        result["pred_idx"],
                        result["pred_label"],
                        result["pred_score"],
                        result["distribution"]["p0"],
                        result["distribution"]["p1"],
                        result["distribution"]["p2"],
                        result["distribution"]["p3"],
                        result["distribution"]["p4"],
                    ]
                )
                frame_id += 1
    finally:
        cap.release()

    return {
        "csv": str(output_csv),
        "rows": frame_id,
        "valid_rows": valid_rows,
        "time_range_ms": [0, video_meta["duration_ms"]],
        "window_size_frames": processor.window_size,
        "label_map": {f"class_{idx}": label for idx, label in enumerate(MOL_LABELS)},
        "model_version": "MOL_CASME2_GPU_bs4_CASME2_01_5cls.pth",
    }
