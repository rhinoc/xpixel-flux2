# xpixel-flux2

[![License: Code Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![License: Weights CC BY-SA 4.0](https://img.shields.io/badge/Weights-CC%20BY--SA%204.0-green.svg)](https://huggingface.co/rhinoc/xpixel-flux2)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-rhinoc%2Fxpixel--flux2-yellow.svg)](https://huggingface.co/rhinoc/xpixel-flux2)

[English](README.md) | 简体中文

基于 `FLUX.2-klein-4B` 训练的轻量级图生像素画 LoRA（仅 ~92 MB），可将照片、3D 渲染、二次元立绘、扁平矢量等任意输入转化为**严格 1× 真像素画**，并原生支持**干净透明通道（RGBA）**输出。

> [Xprite](https://xprite.cc) 生态项目 · [Hugging Face 权重仓](https://huggingface.co/rhinoc/xpixel-flux2) · [完整训练与踩坑博客](https://outtascope.com/zh/writing/flux2-pixel-art-lora/)

![不同题材、尺寸与透明通道的实测效果展示](assets/showcase.svg)

## 核心亮点

- **质量**
  - **1× 真像素输出**：将像素网格严格对齐到 FLUX.2 的 8× VAE / 16×16 DiT 物理晶格（块内纯度 `99.0%–100%`），配合中心裁边 `Exact Lattice Medoid` 还原，零 Mixel、零抗锯齿毛边。
  - **32px–64px 小尺寸同样硬朗**：采用 `16×`（`≤24px`）/ `8×`（`25–96px`）双尺度晶格与微特征（眼睛/高光）加权，支持无描边 / 自然细边 / 1px 深色描边三档切换。
  - **原生透明通道输出**：通过左右拼接（SBS）潜空间同步生成 RGB 与二值 Alpha，配合智能抠图去白边与前景色外溢，直接产出可进引擎的干净透明 PNG。
- **速度**
  - **RTX 3090 秒级出图**：Base LoRA 零样本挂载到官方 4 步蒸馏底座（`lora_scale=1.15`）+ 离线 128-token 提示词缓存（免加载 8 GB 文本编码器）+ 静态权重合并 + `KV@s1` 静态缓存，实测 32px **`0.30s`**、64px **`1.00s`**、64px 透明图 **`1.73s`**（相对最初 Base 10 步累计提速约 **6×**）。
  - **16GB Mac mini 本地可跑**：提供纯 Apple Silicon **MLX 4-bit** 后端，4B 模型体积压到仅 **`2.18 GB`**（峰值内存 `3.3–3.8 GB`，零 Swap），32px 约 **`3.4s`** 出图且画质与 3090 `bf16` 基本一致（`MAE 2–5/255`）。
- **协议**
  - 基于 **`Apache-2.0`** 底座 `FLUX.2-klein-4B` 构建；推理与训练代码采用 **Apache-2.0**，LoRA 权重采用 **CC BY-SA 4.0**，开源可商用、可低成本自托管。

## 快速上手

### 安装

```bash
# CUDA / CPU（PyTorch）
pip install "git+https://github.com/rhinoc/xpixel-flux2.git"

# Apple Silicon（M1–M4，启用 MLX 4-bit）
pip install "git+https://github.com/rhinoc/xpixel-flux2.git[mlx]"
```

### 命令行使用

```bash
# 一行命令转 64px 真像素 PNG（自动检测透明通道与 CUDA/MLX 后端）
xpixel input.png -o sprite_1x.png --size 64 --outline 2

# 32px + 1px 深色描边 + 8× 最近邻预览放大
xpixel input.png -o preview.png --size 32 --outline 3 --upscale 8

# 在 Mac 上显式使用 MLX 4-bit 后端
xpixel input.png -o sprite_1x.png --size 64 --backend mlx --bits 4
```

### Python 调用

```python
from PIL import Image
from xpixel.pipeline_torch import XPixelTorchPipeline

pipe = XPixelTorchPipeline()  # 自动从 Hugging Face 拉取 LoRA 与 56 MB 提示词缓存
res = pipe.pixelate(Image.open("input.png"), target_long=64, outline_mode=2)
res.image.save("output_1x.png")
print(f"{res.grid_w}x{res.grid_h}, purity={res.purity_rgb:.4f}, {res.elapsed_sec:.2f}s")
```

### 启动本地 HTTP 接口

```bash
python server/app.py --host 127.0.0.1 --port 7870
```

## 实测性能

### RTX 3090 推理提速演进（`bf16`，含完整编解码与还原）

| 优化阶段 | 计算量 | 32px 不透明 (`32×22`) | 64px 不透明 (`64×64`) | 64px 透明 (`50×64` SBS) | 综合提速 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 初始基线（Base 10 步 Full CFG） | `20 NFE` | `2.23s` | `~5.6s` | `~10.0s` | `1.0×` |
| + Base 5 步区间 CFG（零重训） | `8 NFE` | `0.96s` | `2.77s` | `4.42s` | **`2.4×`** |
| + 零样本挂载官方 4 步底座（`s=1.15`） | `4 NFE` | `0.57s` | `1.48s` | `2.47s` | **`4.0×`** |
| **+ 裁剪提示词 (`512→128`) + `KV@s1` 缓存** | **`4 NFE`** | **`0.30s`** | **`1.00s`** | **`1.73s`** | **`~6.0×`** |

### 不同硬件实测对比（`4 步 + txt=128 + KV@s1`）

| 硬件与精度 | 模型体积 | 峰值显存/内存 | 32px 不透明 | 32px 透明 SBS | 64px 不透明 | 64px 透明 SBS | 网格纯度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3090 24GB**（CUDA `bf16`） | `7.8 GB` | `~10.1 GB` | **`0.30s`** | **`1.13s`** | **`1.00s`** | **`1.73s`** | `99.0%–100%` |
| **Mac mini M4 16GB**（MLX `4-bit`，无缓存基线） | `2.18 GB` | `3.27 GB` | `7.66s` | `14.51s` | `27.14s` | `41.64s` | `99.3%–99.9%` |
| **Mac mini M4 16GB**（MLX `4-bit`，`+txt128+KV@s1`） | `2.18 GB` | `~3.8 GB` | **`3.43s`** | **`7.88s`** | **`19.1s`** *(DiT `15.2s`)* | *(DiT `26.7s`)* | `98.8%–100%` |

## 使用自有数据复现训练

本仓库不分发内部训练集，但完整公开了单卡 24GB 可复现的训练脚本（见 [`train/`](train/)）：

- [`train/train_lora.py`](train/train_lora.py)：单卡 24GB `FLUX.2-klein-base-4B` LoRA 训练主脚本（含双尺度晶格、SBS 透明训练、仅扰动输入 X 增强、冻结轻量 1× `Flux2PixelDecoder` 监督、自适应梯度检查点）。
- [`train/DATA_FORMAT.md`](train/DATA_FORMAT.md)：训练 JSONL 清单字段格式与对齐规范。
- [`train/preencode_prompts.py`](train/preencode_prompts.py)：离线预编码 30 条离散提示词（裁剪为 128 Token，约 56 MB）。
- [`train/export_mlx_q4.py`](train/export_mlx_q4.py)：合并 LoRA 并流式导出 2.18 GB Apple Silicon MLX 4-bit 独立权重。

## Xprite 生态

- **[Xprite](https://xprite.cc)** — 浏览器端像素画编辑器
- **[xprite-pixelate](https://github.com/rhinoc/xprite-pixelate)** — 纯算法零依赖 TypeScript + WASM 网格还原与像素化库（浏览器/Node 直跑）
- **xpixel-flux2** *（本仓库）* — 基于 `FLUX.2-klein-4B` 的 AI 语义像素化与原生透明精灵模型
- **[xprite-lighter](https://github.com/rhinoc/xprite-lighter)** / **[xprite-phase](https://github.com/rhinoc/xprite-phase)** — 像素画配套开源工具

## 开源协议

- 源码：[Apache-2.0](LICENSE)
- 底座模型：`black-forest-labs/FLUX.2-klein-4B`（Apache-2.0）
- [Hugging Face](https://huggingface.co/rhinoc/xpixel-flux2) 发布的训练权重：[CC BY-SA 4.0](MODEL_LICENSE.md)
