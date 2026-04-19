from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).parent.resolve()
OUTPUTS_DIR = BASE_DIR / "outputs"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def load_whisper_model(model_name: str = "base"):
    try:
        import whisper  # pyright: ignore[reportMissingImports]
    except Exception as exc:  # pragma: no cover - depends on local env
        raise RuntimeError("Whisper 导入失败，请安装 openai-whisper") from exc

    module_file = str(getattr(whisper, "__file__", ""))
    if module_file.endswith("whisper.py") or not hasattr(whisper, "load_model"):
        raise RuntimeError("检测到错误的 whisper 包，请卸载 whisper 并安装 openai-whisper")

    return whisper.load_model(model_name)


def format_srt_time(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


def resolve_ffmpeg_binary() -> str | None:
    bundled = BASE_DIR / "ffmpeg.exe"
    if bundled.exists():
        return str(bundled)
    return shutil.which("ffmpeg")


def ensure_ffmpeg_in_path() -> None:
    ffmpeg_binary = resolve_ffmpeg_binary()
    if not ffmpeg_binary:
        return

    ffmpeg_dir = str(Path(ffmpeg_binary).resolve().parent)
    current_path = os.environ.get("PATH", "")
    path_items = current_path.split(os.pathsep) if current_path else []
    normalized_items = {item.lower() for item in path_items}
    if ffmpeg_dir.lower() not in normalized_items:
        os.environ["PATH"] = ffmpeg_dir if not current_path else f"{ffmpeg_dir}{os.pathsep}{current_path}"


def extract_wav_with_ffmpeg(media_path: Path, wav_path: Path, target_sample_rate: int) -> Path:
    ffmpeg_binary = resolve_ffmpeg_binary()
    if not ffmpeg_binary:
        raise RuntimeError("未找到可用的 ffmpeg，无法执行音频回退提取")

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg_binary,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(target_sample_rate),
        str(wav_path),
    ]
    try:
        subprocess.run(command, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        message = stderr or "ffmpeg 音频提取失败"
        raise RuntimeError(message) from exc

    if not wav_path.exists() or wav_path.stat().st_size == 0:
        raise RuntimeError("ffmpeg 未生成有效音频文件")
    return wav_path


def media_to_wav(media_file: str | Path, wav_file: str | Path, target_sample_rate: int = 16000) -> Path:
    try:
        import av  # pyright: ignore[reportMissingImports]
    except ImportError:
        media_path = Path(media_file).resolve()
        wav_path = Path(wav_file).resolve()
        if not media_path.exists():
            raise FileNotFoundError(f"未找到输入文件: {media_path}")
        return extract_wav_with_ffmpeg(media_path, wav_path, target_sample_rate=target_sample_rate)

    media_path = Path(media_file).resolve()
    wav_path = Path(wav_file).resolve()
    if not media_path.exists():
        raise FileNotFoundError(f"未找到输入文件: {media_path}")

    try:
        container = av.open(str(media_path))
    except Exception as exc:
        raise RuntimeError(f"无法打开媒体文件: {media_path}") from exc

    if not container.streams.audio:
        container.close()
        raise RuntimeError("媒体中未检测到音频流")

    audio_stream = container.streams.audio[0]
    resampler = av.audio.resampler.AudioResampler(
        format="s16",
        layout="mono",
        rate=target_sample_rate,
    )
    pcm_chunks = []

    decode_error: Exception | None = None
    try:
        for frame in container.decode(audio=audio_stream.index):
            resampled = resampler.resample(frame)
            if resampled is None:
                continue

            frames = resampled if isinstance(resampled, list) else [resampled]
            for out_frame in frames:
                samples = out_frame.to_ndarray()
                if samples.ndim > 1:
                    samples = samples.reshape(-1)
                pcm_chunks.append(samples.astype(np.int16))

        flushed = resampler.resample(None)
        if flushed:
            frames = flushed if isinstance(flushed, list) else [flushed]
            for out_frame in frames:
                samples = out_frame.to_ndarray()
                if samples.ndim > 1:
                    samples = samples.reshape(-1)
                pcm_chunks.append(samples.astype(np.int16))
    except Exception as exc:
        decode_error = exc
    finally:
        container.close()

    if decode_error is not None or not pcm_chunks:
        try:
            return extract_wav_with_ffmpeg(media_path, wav_path, target_sample_rate=target_sample_rate)
        except Exception as ffmpeg_exc:
            if decode_error is not None:
                raise RuntimeError("音频解码失败") from ffmpeg_exc
            raise RuntimeError("未能从媒体中解码出音频数据") from ffmpeg_exc

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    audio_data = np.concatenate(pcm_chunks)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(target_sample_rate)
        wf.writeframes(audio_data.tobytes())

    return wav_path


def transcribe_wav_to_srt(
    audio_file: str | Path,
    subtitle_file: str | Path,
    model_name: str = "base",
    language: str | None = None,
    simplify_chinese: bool = True,
) -> Path:
    audio_path = Path(audio_file).resolve()
    subtitle_path = Path(subtitle_file).resolve()
    if not audio_path.exists():
        raise FileNotFoundError(f"未找到音频文件: {audio_path}")

    ensure_ffmpeg_in_path()
    model = load_whisper_model(model_name)
    transcribe_kwargs = {
        "fp16": False,
        "verbose": False,
    }
    if language:
        transcribe_kwargs["language"] = language
    result = model.transcribe(str(audio_path), **transcribe_kwargs)
    converter = None
    detected_language = str(result.get("language", "")).lower()
    if simplify_chinese and detected_language.startswith("zh"):
        try:
            import opencc
        except ImportError as exc:  # pragma: no cover - depends on local env
            raise RuntimeError("缺少依赖 opencc，请先安装 opencc") from exc
        converter = opencc.OpenCC("t2s")

    subtitle_path.parent.mkdir(parents=True, exist_ok=True)
    with subtitle_path.open("w", encoding="utf-8") as f:
        for index, segment in enumerate(result.get("segments", []), start=1):
            text = str(segment.get("text", "")).strip()
            if not text:
                continue
            if converter is not None:
                text = converter.convert(text)

            f.write(f"{index}\n")
            f.write(
                f"{format_srt_time(float(segment['start']))} --> {format_srt_time(float(segment['end']))}\n"
            )
            f.write(f"{text}\n\n")

    return subtitle_path


def video_to_wav(video_file: str | Path, wav_file: str | Path, target_sample_rate: int = 16000) -> bool:
    media_to_wav(video_file, wav_file, target_sample_rate=target_sample_rate)
    return True


def audio_to_subtitle(audio_file: str | Path, subtitle_file: str | Path) -> Path:
    return transcribe_wav_to_srt(audio_file, subtitle_file)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Voice 离线字幕生成")
    parser.add_argument("input", nargs="?", default="test01.mp4", help="输入媒体路径，支持视频或音频")
    parser.add_argument("--output", type=str, default="", help="输出 SRT 路径")
    parser.add_argument("--wav-output", type=str, default="", help="抽取后的 WAV 路径")
    parser.add_argument("--model", type=str, default="base", help="Whisper 模型名")
    parser.add_argument("--language", type=str, default="zh", help="Whisper 语言参数")
    parser.add_argument("--keep-wav", action="store_true", help="输入为视频时保留中间 WAV 文件")
    parser.add_argument("--no-simplify", action="store_true", help="关闭繁转简")
    return parser


def resolve_output_paths(input_path: Path, output_arg: str, wav_output_arg: str) -> tuple[Path, Path]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    srt_path = Path(output_arg).resolve() if output_arg else OUTPUTS_DIR / f"{input_path.stem}.srt"
    wav_path = Path(wav_output_arg).resolve() if wav_output_arg else OUTPUTS_DIR / f"{input_path.stem}.wav"
    return srt_path, wav_path


def cleanup_temp_wav(source_audio_path: Path, args: argparse.Namespace) -> None:
    should_delete = (
        source_audio_path.suffix.lower() == ".wav"
        and not args.keep_wav
        and not args.wav_output
        and source_audio_path.exists()
    )
    if should_delete:
        source_audio_path.unlink()


def run_pipeline(args: argparse.Namespace) -> Path:
    input_path = Path(args.input).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"未找到输入文件: {input_path}")

    srt_path, wav_path = resolve_output_paths(input_path, args.output, args.wav_output)
    source_audio_path = input_path
    temp_wav_created = False

    if input_path.suffix.lower() in VIDEO_EXTS:
        source_audio_path = media_to_wav(input_path, wav_path)
        temp_wav_created = True

    saved_srt = transcribe_wav_to_srt(
        source_audio_path,
        srt_path,
        model_name=args.model,
        language=args.language,
        simplify_chinese=not args.no_simplify,
    )

    if temp_wav_created:
        cleanup_temp_wav(source_audio_path, args)

    return saved_srt


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        print("开始处理...")
        saved_path = run_pipeline(args)
    except Exception as exc:
        print(f"处理失败: {exc}")
        raise SystemExit(1) from exc

    print(f"已保存: {saved_path}")


if __name__ == "__main__":
    main()
