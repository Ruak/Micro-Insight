# AU 模块（OpenFace 官方链路，Python 调用）

1. 准备模型资产（首次）  

```bash
python AU/setup/prepare_openface_assets.py
```

2. 构建 Python 桥接模块（首次）  

```bash
python AU/setup/build_openface_official_bridge.py build_ext --inplace
```

3. 运行实时 AU 推理  

```bash
python AU/openface_official_runtime.py
```

按 `q` 退出，结果会保存为：
- `AU/outputs/OPENFACE_OFFICIAL_AU_时间戳.csv`

4. 运行离线视频 AU 推理

```bash
python AU/openface_offline_video.py path/to/video.mp4
```

可选输出路径：

```bash
python AU/openface_offline_video.py path/to/video.mp4 --output AU/outputs/custom.csv
```

默认结果会保存为：
- `AU/outputs/OPENFACE_OFFLINE_视频名_时间戳.csv`

## 个人基线校准

在运行前，把用于“中性状态基线”的图片/视频放到目录：
- `AU/baseline_inputs/`

支持格式：
- 图片：`.jpg .jpeg .png .bmp .webp`
- 视频：`.mp4 .avi .mov .mkv .webm .m4v`

运行 `python AU/openface_official_runtime.py` 时会自动：
- 读取 `AU/baseline_inputs/` 的媒体；
- 计算每个 AU 的个人基线；
- 在输出 CSV 中新增 `AU*_delta`（当前平滑强度 - 个人基线）。

## 快速自检（可选）

```bash
python -c "import sys;sys.path.insert(0,r'c:\Users\huangdan\Desktop\VL\AU');import openface_official_bridge;print('ok')"
```

出现 `ok` 说明桥接模块可正常加载。

## 常见问题（仅保留关键）

- **`ImportError: DLL load failed`**  
  确认以下文件在 `AU/deps` 目录下：
  - `opencv_world410.dll`
  - `openblas.dll`
  - `libomp.dll`
  - `flang.dll`
  - `flangrti.dll`

- **找不到模型文件**  
  先执行：
  - `python AU/setup/prepare_openface_assets.py`

- **摄像头打不开**  
  关闭占用摄像头的软件后重试。
