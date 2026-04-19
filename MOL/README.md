# MOL 模块（实时识别链路，Python 调用）

1. 准备模型权重  

- 默认权重路径：`MOL/MOL_CASME2_GPU_bs4_CASME2_01_5cls.pth`

2. 运行实时识别  

```bash
python MOL/mol_official_runtime.py
```

按 `q` 退出，结果会保存为：
- `MOL/outputs/MOL_RT_时间戳.csv`

3. 运行离线视频识别

```bash
python MOL/mol_offline_video.py path/to/video.mp4
```

可选输出路径：

```bash
python MOL/mol_offline_video.py path/to/video.mp4 --output MOL/outputs/custom.csv
```

默认结果会保存为：
- `MOL/outputs/MOL_OFFLINE_视频名_时间戳.csv`

## 可选参数

```bash
python MOL/mol_official_runtime.py --model_path MOL_CASME2_GPU_bs4_CASME2_01_5cls.pth --device cpu --cls 5 --neighbor_num 4 --window_size 8 --input_size 128
```

- `--model_path`：模型文件（相对 `MOL/`）
- `--device`：`cpu` 或 `cuda:0`
- `--camera_id`：摄像头编号
- `--cls`：类别数
- `--neighbor_num`：图邻居数
- `--window_size`：时序窗口长度（默认 8 帧）
- `--input_size`：单帧输入尺寸（默认 128）
- `--labels`：逗号分隔标签名（例如：`--labels anger,disgust,fear,happy,surprise`）

## 当前保留内容（精简版）

- `mol_official_runtime.py`：实时识别主脚本（摄像头输入、滑窗推理、CSV 输出）
- `MOL_model.py`：MOL 主模型
- `modules/`：MOL 核心子模块（FlowNet/FCC/CCC/Conv_stack/LDM_predictor/MER_3dCNN）

## 常见问题

- **模型文件不存在**  
  确认 `--model_path` 指向 `MOL` 目录下实际权重文件。

- **摄像头打不开**  
  关闭占用摄像头的软件后重试，或切换 `--camera_id`。

- **显存不足或无 GPU**  
  使用 `--device cpu` 运行。
