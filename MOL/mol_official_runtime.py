from __future__ import annotations

import argparse
import csv
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F

from MOL_model import MOL


BASE_DIR = Path(__file__).parent.resolve()
OUTPUTS_DIR = BASE_DIR / "outputs"


def parse_args():
    parser = argparse.ArgumentParser(description="MOL 实时识别")
    parser.add_argument("--model_path", type=str, default="MOL_CASME2_GPU_bs4_CASME2_01_5cls.pth")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--camera_id", type=int, default=0)
    parser.add_argument("--cls", type=int, default=5, help="类别数")
    parser.add_argument("--neighbor_num", type=int, default=4)
    parser.add_argument("--window_size", type=int, default=8, help="时序窗口长度")
    parser.add_argument("--input_size", type=int, default=128, help="输入尺寸")
    parser.add_argument("--labels", type=str, default="", help="逗号分隔标签名，例如: anger,disgust,fear,happy,surprise")
    return parser.parse_args()


def resolve_labels(labels_arg: str, cls_num: int) -> list[str]:
    if labels_arg.strip():
        labels = [name.strip() for name in labels_arg.split(",") if name.strip()]
        if len(labels) == cls_num:
            return labels
    return [f"class_{i}" for i in range(cls_num)]


def load_model(model_path: Path, device: torch.device, cls_num: int, neighbor_num: int):
    args = argparse.Namespace(cls=cls_num, neighbor_num=neighbor_num)
    model = MOL(args).to(device)

    checkpoint = torch.load(str(model_path), map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    model.load_state_dict(checkpoint, strict=False)
    model.eval()
    return model


def build_face_detector():
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    return detector


def preprocess_frame(frame_bgr, detector, input_size: int):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
        face = gray[y : y + h, x : x + w]
        face_box = (x, y, w, h)
    else:
        face = gray
        face_box = None

    face = cv2.resize(face, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    face = face.astype("float32") / 255.0
    return face, face_box


def run_webcam(args) -> Path:
    model_path = BASE_DIR / args.model_path
    if not model_path.exists():
        raise FileNotFoundError(f"未找到模型文件: {model_path}")

    device = torch.device(args.device)
    labels = resolve_labels(args.labels, args.cls)
    model = load_model(model_path, device, args.cls, args.neighbor_num)
    detector = build_face_detector()

    cap = cv2.VideoCapture(args.camera_id, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头: {args.camera_id}")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUTPUTS_DIR / f"MOL_RT_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

    header = ["frame", "time", "pred_idx", "pred_label", "pred_score"]
    for idx in range(args.cls):
        header.append(f"p{idx}")

    frame_buffer = deque(maxlen=args.window_size)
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

            face, face_box = preprocess_frame(frame, detector, args.input_size)
            frame_buffer.append(face)

            pred_idx = -1
            pred_label = "warming_up"
            pred_score = 0.0
            probs = [0.0] * args.cls

            if len(frame_buffer) == args.window_size:
                clip = torch.tensor(list(frame_buffer), dtype=torch.float32, device=device)
                clip = clip.unsqueeze(0).unsqueeze(0)
                clip = clip.permute(0, 1, 2, 3, 4)

                with torch.no_grad():
                    pred_mer, _, _ = model(clip)
                    prob_tensor = F.softmax(pred_mer, dim=1)[0]
                    pred_idx = int(torch.argmax(prob_tensor).item())
                    pred_score = float(prob_tensor[pred_idx].item())
                    probs = [float(x) for x in prob_tensor.tolist()]
                    pred_label = labels[pred_idx]

            row = [frame_id, ts, pred_idx, pred_label, round(pred_score, 4)] + [round(x, 4) for x in probs]
            writer.writerow(row)

            vis = frame.copy()
            if face_box is not None:
                x, y, w, h = face_box
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)

            cv2.putText(
                vis,
                f"pred={pred_label} score={pred_score:.3f}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                vis,
                f"buffer={len(frame_buffer)}/{args.window_size}",
                (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            cv2.imshow("MOL realtime", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    return out_csv


if __name__ == "__main__":
    parsed_args = parse_args()
    output_path = run_webcam(parsed_args)
    print(f"Done. Saved: {output_path}")
