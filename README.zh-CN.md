<div align="center">

# `cohere-asr-mlx`

**面向 Apple Silicon 的极简原生（MLX + Metal）Cohere Transcribe 2.0（`nano` 与 `2.0`）高速语音识别引擎**

[English](README.md) · [简体中文](README.zh-CN.md) · [技术评测报告](REPORT.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2B%20Metal-000000.svg)](https://github.com/ml-explore/mlx)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![Dependencies: 2](https://img.shields.io/badge/运行时依赖-mlx%20%2B%20numpy-10B981.svg)](pyproject.toml)

</div>

---

`cohere-asr-mlx` 是一套专为 Apple Silicon 打造的统一、轻量级语音识别推理引擎与单一命令行工具（`cohere-asr`），同时支持 **[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)**（456M）与 **[CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)**（2.1B）。

引擎直接基于 Apple MLX 与 5 个手写 Metal 融合计算核构建，**运行时彻底移除 PyTorch、Transformers、SciPy 与 FFmpeg 依赖**。在 Apple M5 上实现单并发 **135 倍实时**（`nano` BF16）、**91–101 倍实时**（`2.0` 量化），并在长音频下通过自动停顿切段与 GPU 并发批解码达到 **139–401 倍实时**。

<p align="center">
  <img src="assets/figures/pareto_frontier.png" alt="Apple M5 速度-精度帕累托前沿与中英双语识别表现" width="100%" />
</p>

## 核心特性

- **极简双依赖分发**：运行时仅依赖 `mlx` 与 `numpy`（全新虚拟环境共 4 个包：`cohere-asr-mlx`、`mlx`、`mlx-metal`、`numpy`），无需安装 PyTorch、Transformers、Tokenizers 或 FFmpeg。
- **一套引擎、单一命令、预设切换**：使用同一个 `cohere-asr` 命令与 `--preset` 参数，即可在 `nano`（456M）与 `2.0`（2.1B）的 BF16 / Q8 / Q8-Q6 / Q8-Q4 / Q4 配置间自由切换。
- **手写 Apple Metal 内核深度加速**：包含 5 个定制 Metal 内核（融合 FastConformer 下采样、分块 GLU+DWConv1d、批量 Cross-KV 归一化与融合 GPU Mel-STFT）及精简 2D 编译 GQA 解码器，`nano` BF16 实测达到 Apple M5 硬件理论光速上限（SOL）的 **73.3%**。
- **无损级精度 `2.0` 混合精度量化**：默认 2.1B 预设 `--preset 2.0`（`q8-q6`）相比 HF MPS 基线提速 **2.14 倍**（**91.2x RTFx**，**779 tok/s**），显存占用从 4.4 GB 降至 **2.23 GB**，与 BF16 保持 **100.0% top-1 logit 一致**，并支持本地原子化量化缓存，热启动仅需 **0.10 秒**。
- **长音频无感智能切段与自动并发**：直接传入任意格式音频（`.wav` / `.m4a` / `.mp3` / `.flac` / `.aac` / `.mp4`，通过系统自带 `afconvert` 与标准库 `wave` 解码）。`≤ 30s` 走零开销单句直通路径；`> 30s` 自动运行纯 NumPy 自适应底噪动态规划切段（只在真实句间停顿切分，**0 次切在句子中间**）并自动启用 GPU 并发批解码（**139x–401x RTFx**），对用户完全透明。

---

## 快速开始

### 环境要求

- **硬件**：Apple Silicon Mac（M1 / M2 / M3 / M4 / M5）
- **系统**：macOS 14+（非 WAV 格式自动调用系统内置 `/usr/bin/afconvert`）
- **Python**：3.11+

### 安装

推荐使用 [`uv`](https://docs.astral.sh/uv/) 一键安装独立命令行工具：

```bash
uv tool install git+https://github.com/ninehills/cohere-transcribe-2-0-nano
```

或使用 `pip` 安装：

```bash
pip install git+https://github.com/ninehills/cohere-transcribe-2-0-nano
```

本地源码安装：

```bash
git clone https://github.com/ninehills/cohere-transcribe-2-0-nano.git
cd cohere-transcribe-2-0-nano
uv tool install .
```

> 首次运行时会自动从 Hugging Face 下载模型权重（优先复用已有的 `~/.cache/huggingface/hub` 缓存，否则通过 Python 标准库 `urllib` 下载至 `~/.cache/cohere-asr/models`）。如需镜像或私有仓库鉴权，可直接设置 `HF_ENDPOINT` 或 `HF_TOKEN` 环境变量。

---

## 命令行用法

```bash
# 默认模式：Cohere Transcribe 2.0 Nano（456M BF16，135x 实时）
cohere-asr recording.wav

# 推荐高准确度模式：Cohere Transcribe 2.0（2.1B Q8-Q6 默认甜点，91x 实时，2.2 GB 内存）
cohere-asr --preset 2.0 meeting.m4a --stats

# 指定语种（en、zh、ja、fr 等），省略或传 auto 自动检测语种
cohere-asr --preset 2.0 --language zh lecture.mp3 --stats

# 干净文本输出（去除口语赘词）+ 结构化 JSONL 输出
cohere-asr --preset 2.0 --mode clean --json clip1.wav clip2.m4a

# 超长音频（播客、访谈、会议录音）：自动按句间停顿切段并自动 GPU 并发识别
cohere-asr --preset 2.0 podcast_1hr.mp3 --stats

# 查看所有可用预设与别名
cohere-asr --list-presets
```

### 参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `audio ...` | *(必填)* | 一个或多个音频文件路径（支持 `.wav`、`.m4a`、`.mp3`、`.flac`、`.aac`、`.mp4`）。 |
| `--preset` | `nano` | 模型预设名（`nano`、`nano-q8`、`2.0`、`2.0-bf16`、`2.0-q8`、`2.0-q8-q4`、`2.0-q4`）或本地模型目录路径。 |
| `--quant` | *(随预设)* | 手动覆盖权重量化模式：`bf16`、`q8`、`q8-q6`、`q8-q4` 或 `q4`。 |
| `--language` | `auto` | 语言代码（如 `zh`、`en`、`ja`），省略或传 `auto` 时自动识别语种。 |
| `--mode` | `verbatim` | 转写风格：`verbatim`（逐字原样保留）或 `clean`（清理口语停顿与重复）。 |
| `--max-new-tokens` | `256` | 单段音频最大生成 token 数。 |
| `--json` | `false` | 按行输出结构化 JSON（包含文本、时长、分阶段耗时、RTFx、切段数等）。 |
| `--stats` | `false` | 在 `stderr` 打印模型加载耗时、推理耗时、实时倍数（RTFx）与切段数。 |

---

## 模型预设一览

| 预设 | 基础模型 | 量化方案 | 运行显存 | 热加载 | 单句 RTFx | 英文 WER | 中文 CER | 适用场景 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `nano` *(默认)* | `2.0-nano` (456M) | BF16（无损） | 0.89 GB | 0.08 s | **135.2x** | 3.99% | 8.37% | 极致低延迟、轻量日常转写 |
| `nano-q8` | `2.0-nano` (456M) | Q8 | ~0.50 GB | 0.06 s | — | — | — | 极低内存占用场景 |
| **`2.0`** *(推荐)* | `2.0` (2.1B) | **Q8-Q6**（编码器 Q8 + 解码器 Q6） | 2.23 GB | 0.10 s | **91.2x** | **3.31%** | **5.95%** | **精度与速度最佳甜点**（`top-1 = 1.0`） |
| `2.0-bf16` | `2.0` (2.1B) | BF16（无损） | 4.26 GB | 0.38 s | 55.2x | 3.27% | 5.86% | 与官方权重严格一致的基准精度 |
| `2.0-q8` | `2.0` (2.1B) | Q8（编码器 Q8 + 解码器 Q8） | 2.27 GB | 0.10 s | 81.0x | **3.23%** | 5.93% | 保守高保真量化 |
| `2.0-q8-q4` | `2.0` (2.1B) | Q8-Q4（编码器 Q8 + 解码器 Q4） | 2.20 GB | 0.10 s | **101.4x** | 3.35% | 6.06% | 2.1B 最高解码吞吐（1,024 tok/s） |
| `2.0-q4` | `2.0` (2.1B) | Q4（编码器 Q4 + 解码器 Q4） | **1.28 GB** | **0.07 s** | 100.4x | 3.39% | 6.02% | 8 GB / 16 GB 内存 Mac 首选 |

> 量化模式会在首次加载时自动执行一次性权重量化，并原子化写入 `~/.cache/cohere-asr/quantized/` 缓存，后续启动仅需约 0.1 秒直接 mmap 加载。

---

## Python API 用法

```python
from cohere_asr_opt import CohereTranscribeEngine

# 加载任意预设（"nano"、"2.0"、"2.0-q8"、"2.0-q8-q4"、"2.0-q4"、"2.0-bf16"）
engine = CohereTranscribeEngine(preset="2.0")

# 直接识别任意时长与格式的音频文件（WAV / M4A / MP3 / FLAC 等）
result, duration_s = engine.transcribe_file("meeting.m4a", language="auto")
print(result.text)
print(f"音频时长: {duration_s:.1f}s | 推理耗时: {result.total_ms:.1f}ms | 切段数: {result.num_chunks}")

# 也可直接传入内存中的 16kHz float32 单声道 NumPy 数组
# result = engine.transcribe_waveform(waveform_f32, language="zh", transcript_mode="verbatim")
```

---

## 架构与性能评测

<p align="center">
  <img src="assets/figures/architecture.png" alt="统一 Apple Silicon MLX + Metal 推理架构图" width="100%" />
</p>

<p align="center">
  <img src="assets/figures/sol_and_scaling.png" alt="分阶段耗时拆解（对比硬件光速上限）与长音频自动并发加速" width="100%" />
</p>

### 单并发基准测试（Apple M5 10 核 GPU / 32 GB 统一内存）

在冻结的 Google FLEURS 中英双语 240 句评测集（`120 en_us` + `120 cmn_hans_cn`，共 43.4 分钟音频，贪心 `verbatim` 解码，单并发 `B=1`）上测得：

| 模型 / 后端 | 英文 WER | 中文 CER | 16 句 `top-1` 一致率 | 运行显存 | RTFx（实时倍数） | 解码速度 (tok/s) | 对比 HF MPS 加速 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nano` HF Transformers MPS `bf16` | 3.95% | 8.40% | 基准 | ~1.00 GB | 93.85x | 490 | 1.00x |
| **`nano` MLX `bf16`** *(本项目)* | **3.99%** | **8.37%** | **1.0000** | 0.89 GB | **135.20x** | **678** | **1.44x** |
| `2.0` HF Transformers MPS `bf16` | 3.31% | 5.86% | 基准 | ~4.40 GB | 42.66x | 285 | 1.00x |
| `2.0-bf16` MLX `bf16` | 3.27% | 5.86% | 1.0000 | 4.26 GB | 55.22x | 361 | 1.29x |
| `2.0-q8` MLX（`Enc Q8 + Dec Q8`） | **3.23%** | 5.93% | 1.0000 | 2.27 GB | 81.02x | 634 | 1.90x |
| **`2.0` MLX `q8-q6`** *(默认预设)* | **3.31%** | **5.95%** | **1.0000** | 2.23 GB | **91.16x** | **779** | **2.14x** |
| `2.0-q8-q4` MLX（`Enc Q8 + Dec Q4`） | 3.35% | 6.06% | 0.9971 | 2.20 GB | **101.40x** | **1,024** | **2.38x** |
| `2.0-q4` MLX（`Enc Q4 + Dec Q4`） | 3.39% | 6.02% | 0.9928 | **1.28 GB** | 100.42x | 1,025 | 2.35x |

### 长音频智能切段与自动 GPU 并发批解码

在真实 FLEURS 多句拼接长音频流（**149.5 秒英文** → 7 段；**205.8 秒中文** → 8 段）上测试：纯 NumPy 自适应底噪动态规划切段器处理 10 分钟音频仅耗时 `2.76 ms`，**100% 切点精准落在真实句间停顿处**（0 次切在句中，在 `-40 dB` 持续背景底噪下同样 100% 准确），并自动启用带精确 `cross_mask` 的 GPU 并发解码（`2.0` 最大批大小 `B=8`，`nano` 最大 `B=12`），与逐段串行解码保持 **8/8 token 完全一致**：

| 预设 | 测试长音频流 | 逐段串行 RTFx | 自动并发 GPU RTFx | 端到端 / 解码提速 | 长音频识别误差 |
| --- | --- | ---: | ---: | ---: | ---: |
| **`2.0`（`q8-q6`）** | 英文 149.5 s（7 段） | 102.4x (1.46 s) | **145.9x (1.03 s)** | **1.42x / 3.38x** | **1.80%–2.10%** WER |
| **`2.0`（`q8-q6`）** | 中文 205.8 s（8 段） | 92.4x (2.23 s) | **138.6x (1.49 s)** | **1.50x / 3.28x** | **4.54%–4.88%** CER |
| `2.0-q8-q4` | 英文 149.5 s（7 段） | 113.1x (1.32 s) | **152.3x (0.98 s)** | **1.35x / 3.03x** | **1.50%** WER |
| **`nano`（`bf16`）** | 英文 149.5 s（7 段） | 147.6x (1.01 s) | **400.6x (0.37 s)** | **2.71x / 5.14x** | 3.90% WER |
| **`nano`（`bf16`）** | 中文 205.8 s（8 段） | 128.5x (1.60 s) | **360.5x (0.57 s)** | **2.81x / 4.45x** | 7.91% CER |

完整的硬件微基准测试、第一性原理 Roofline / 光速上限（SOL）推导、逐轮 BF16 优化实验账本、已验证死路与混合精度量化分析，请参阅 **[技术工程报告 (`REPORT.md`)](REPORT.md)**。

---

## 复现评测与校验

如需运行完整的正确性校验与性能基准测试，可安装可选的 `eval` 依赖组：

```bash
uv sync --extra eval
.venv/bin/python sre/check/verify.py --skip-full-asr   # 快速 16 句 teacher-forced logit 一致性校验
.venv/bin/python sre/check/verify.py                   # 完整 240 句中英 WER/CER 校验
.venv/bin/python sre/bench/run.py --repeats 5          # 5 轮权威基准性能评测
```

---

## 致谢与开源协议

- **代码协议**：本项目代码采用 [MIT License](LICENSE) 开源。
- **模型权重**：[Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) 与 [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) 模型权重由 **Cohere Labs** 发布，遵循 Apache 2.0 协议。
- **底层框架**：基于 [Apple MLX](https://github.com/ml-explore/mlx) 构建。
