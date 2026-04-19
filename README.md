# Micro-Insight

多模态行为复核工作台：后端（FastAPI + 分析流水线）与前端（React / Vite）的一体化仓库，可直接作为 GitHub 克隆与本地启动使用。

## 目录结构

| 路径 | 说明 |
|------|------|
| `apps/api/` | FastAPI 服务入口（`main.py`） |
| `apps/web/` | React + Vite 前端 |
| `pipeline/` | AU / MOL / 语音融合 / LLM 报告等编排逻辑 |
| `AU/` | OpenFace AU 推理依赖与资产 |
| `MOL/` | MOL 微表情模型与运行时 |
| `Voice/` | 语音提取与 Whisper 转写相关脚本、`ffmpeg` |
| `LLM/` | FACS 知识与报告侧辅助脚本 |
| `micro-insight-prototype/data/` | 知识库 JSON（前台「知识中枢」数据源之一） |

运行时会在仓库根目录下生成 `runtime_data/`（会话产物），已在 `.gitignore` 中忽略。

## Git 与 Git LFS

本仓库将大体积二进制（如 MOL 权重 `*.pth`、`Voice/ffmpeg.exe`、部分 `AU` 依赖 DLL）通过 **Git LFS** 管理，以符合 GitHub 单文件 100MB 限制。

克隆前请安装 [Git LFS](https://git-lfs.com) 并在本机执行一次：

```powershell
git lfs install
```

再克隆或拉取；若已克隆老版本，在仓库根目录执行 `git lfs pull` 以拉取大文件内容。没有 LFS 时，工作区里只会出现几字节的「指针」文件，程序无法运行。

## 环境要求

- **操作系统**：当前流水线在 Windows 下验证（AU 依赖目录下的 DLL / OpenFace bridge）。
- **Python**：建议 3.11+。
- **Node.js**：建议 18+（用于前端）。
- **可选**：NVIDIA GPU + CUDA（加速 PyTorch / MOL）；无 GPU 时会尝试 CPU（较慢）。
- **推理 API**：报告生成依赖兼容 OpenAI SDK 的 HTTP API（默认配置为 DeepSeek），需在环境中配置密钥。

## 后端启动

在项目根目录（即本 README 所在目录）打开终端：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r apps\api\requirements.txt
```

复制环境变量模板并填写密钥：

```powershell
copy .env.example .env
# 编辑 .env，至少设置 DEEPSEEK_API_KEY（或与所选服务商对应的密钥变量）
```

启动 API（监听 `8000`）：

```powershell
cd apps\api
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

健康检查（可选）：

```text
GET http://127.0.0.1:8000/api/health
```

## 前端启动

另开终端：

```powershell
cd apps\web
npm install
npm run dev
```

开发服务器默认 `http://127.0.0.1:5173`。`vite.config.ts` 已将 `/api` 代理到 `http://127.0.0.1:8000`，前后端同机开发时无需改 CORS。

生产构建：

```powershell
npm run build
```

产物在 `apps/web/dist/`，可由任意静态服务器或 nginx 托管；部署时需将 `/api` 反代到后端服务。

## 首次运行说明

- **Whisper**：语音转写首次运行会下载 `base` 模型（由 `Voice/wav2srt.py` 决定），需可访问外网。
- **分析任务**：完整管线会占用较多 CPU/GPU 与磁盘；会话数据写入根目录 `runtime_data/sessions/`。

## 常见问题

- **报告无法生成**：检查根目录 `.env` 中 `DEEPSEEK_API_KEY` 是否已设置，且网络可访问所配置的 `DEEPSEEK_BASE_URL`。
- **AU / 视频打不开**：确认使用本仓库自带的 `AU/`、`Voice/ffmpeg` 路径未改动；若在其它机器克隆，请保持相对目录结构不变。

## 许可证

第三方模型与数据集（OpenFace、MOL 权重等）受其各自许可证约束；使用本仓库前请自行确认合规性。
