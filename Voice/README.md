# Voice 模块（离线字幕链路）

1. 处理视频或音频并输出字幕

```bash
python Voice/voice_offline.py path/to/media.mp4
```

也可以直接使用原脚本：

```bash
python Voice/wav2srt.py path/to/media.mp4
```

默认结果会保存为：
- `Voice/outputs/媒体名.srt`

如果输入是视频，会先抽取音频，再做转写；默认中间 WAV 会自动清理。

## 常用参数

```bash
python Voice/voice_offline.py path/to/media.mp4 --output Voice/outputs/custom.srt --wav-output Voice/outputs/custom.wav --keep-wav
```

- `--output`：指定字幕输出路径
- `--wav-output`：指定中间 WAV 路径
- `--keep-wav`：保留中间 WAV
- `--model`：Whisper 模型名，默认 `base`
- `--language`：Whisper 语言参数，默认 `zh`
- `--no-simplify`：关闭繁转简
