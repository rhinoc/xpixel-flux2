# xpixel-flux2

[![License: Code Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![License: Weights CC BY-SA 4.0](https://img.shields.io/badge/Weights-CC%20BY--SA%204.0-green.svg)](https://huggingface.co/rhinoc/xpixel-flux2)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-rhinoc%2Fxpixel--flux2-yellow.svg)](https://huggingface.co/rhinoc/xpixel-flux2)

English | [简体中文](README.zh-CN.md)

Turn any image—photos, 3D renders, anime illustrations, or flat vectors—into **true 1x native pixel art** with **native hard-edged transparent RGBA support**, powered by a lightweight LoRA (~92 MB) on `FLUX.2-klein-4B`.

> Part of the [Xprite](https://xprite.cc) ecosystem · [Weights on Hugging Face](https://huggingface.co/rhinoc/xpixel-flux2) · [Technical Write-up (ZH)](https://outtascope.com/writing/flux2-pixel-art-lora/)

![Showcase across subjects, sizes, and transparent RGBA sprites](assets/showcase.svg)

## Highlights

- **Quality**
  - **Strict 1x native pixel output**: Aligned to FLUX.2's physical 8x VAE / 16x16 DiT token lattice (`99.0%–100%` intra-block purity) with center-cropped bimodal L1-Medoid readout—zero mixels, zero anti-aliased edges.
  - **Crisp at 32px–64px**: Dual-scale lattice (`16x` for `<=24px`, `8x` for `25–96px`), micro-feature eye weighting, and 3 controllable outline modes (`lineless`, `natural thin`, `1px dark`).
  - **Native transparent RGBA**: Side-by-Side (SBS) joint `[RGB | Alpha]` latent generation with Smart Cutout Halo Defringe and outward foreground RGB bleed—outputs clean binary-alpha sprites without green-screen keying.
- **Speed**
  - **~1 second on RTX 3090**: Zero-shot mounting of our Base-trained LoRA onto the 4-step distilled `FLUX.2-klein-4B` (`lora_scale=1.15`), offline 128-token prompt cache (no 8 GB text encoder loaded), static LoRA weight merging, and `KV@s1` static token caching → **0.30s** (32px), **1.00s** (64px), **1.73s** (64px transparent SBS).
  - **Runs locally on a 16 GB Mac mini**: Pure Apple Silicon **MLX 4-bit** backend shrinks the 4B transformer to **2.18 GB** (~3.3–3.8 GB peak memory, zero swap), producing visually equivalent results (`MAE 2–5/255`) in **3.4s** at 32px.
- **License**
  - Built on **Apache-2.0** `FLUX.2-klein-4B`; code is **Apache-2.0**, weights are **CC BY-SA 4.0**—open-source, commercially usable, and cheap to self-host.

## Quick Start

### Install

```bash
# CUDA / CPU (PyTorch)
pip install "git+https://github.com/rhinoc/xpixel-flux2.git"

# Apple Silicon (M1–M4) with MLX 4-bit
pip install "git+https://github.com/rhinoc/xpixel-flux2.git[mlx]"
```

### CLI Usage

```bash
# Convert any image to a 64px true 1x pixel-art PNG (auto-detects transparent alpha & CUDA/MLX)
xpixel input.png -o sprite_1x.png --size 64 --outline 2

# 32px with crisp 1px dark outlines + 8x nearest preview upscale
xpixel input.png -o preview.png --size 32 --outline 3 --upscale 8

# Force Apple Silicon MLX 4-bit backend
xpixel input.png -o sprite_1x.png --size 64 --backend mlx --bits 4
```

### Python API

```python
from PIL import Image
from xpixel.pipeline_torch import XPixelTorchPipeline

pipe = XPixelTorchPipeline()  # auto-downloads LoRA + 56 MB prompt cache from Hugging Face
res = pipe.pixelate(Image.open("input.png"), target_long=64, outline_mode=2)
res.image.save("output_1x.png")
print(f"{res.grid_w}x{res.grid_h}, purity={res.purity_rgb:.4f}, {res.elapsed_sec:.2f}s")
```

### Local HTTP Server

```bash
python server/app.py --host 127.0.0.1 --port 7870
```

## Measured Performance

### RTX 3090 Optimization Progression (`bf16`, end-to-end)

| Stage | Compute | 32px RGB (`32×22`) | 64px RGB (`64×64`) | 64px Transparent (`50×64` SBS) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline (`Base 10-step Full CFG`) | `20 NFE` | `2.23s` | `~5.6s` | `~10.0s` | `1.0×` |
| + `Base 5-step Interval CFG` | `8 NFE` | `0.96s` | `2.77s` | `4.42s` | **`2.4×`** |
| + Zero-shot 4-step distilled backbone (`s=1.15`) | `4 NFE` | `0.57s` | `1.48s` | `2.47s` | **`4.0×`** |
| **+ Trimmed prompt (`512→128`) + `KV@s1` cache** | **`4 NFE`** | **`0.30s`** | **`1.00s`** | **`1.73s`** | **`~6.0×`** |

### Hardware Comparison (`4-step + txt=128 + KV@s1`)

| Hardware & Precision | Model Size | Peak Memory | 32px RGB | 32px SBS | 64px RGB | 64px SBS | Purity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3090 24 GB** (CUDA `bf16`) | `7.8 GB` | `~10.1 GB` | **`0.30s`** | **`1.13s`** | **`1.00s`** | **`1.73s`** | `99.0%–100%` |
| **Mac mini M4 16 GB** (MLX `4-bit`, baseline) | `2.18 GB` | `3.27 GB` | `7.66s` | `14.51s` | `27.14s` | `41.64s` | `99.3%–99.9%` |
| **Mac mini M4 16 GB** (MLX `4-bit`, `+txt128+KV@s1`) | `2.18 GB` | `~3.8 GB` | **`3.43s`** | **`7.88s`** | **`19.1s`** *(DiT `15.2s`)* | *(DiT `26.7s`)* | `98.8%–100%` |

## Training Your Own LoRA

The training dataset is not redistributed, but the full training pipeline is included in [`train/`](train/):

- [`train/train_lora.py`](train/train_lora.py): Single-GPU (24 GB) `FLUX.2-klein-base-4B` LoRA trainer with dual-scale lattice, SBS RGBA, input-only jitter, frozen 1x `Flux2PixelDecoder` supervision, and adaptive gradient checkpointing.
- [`train/DATA_FORMAT.md`](train/DATA_FORMAT.md): JSONL manifest schema and dataset invariants.
- [`train/preencode_prompts.py`](train/preencode_prompts.py): Pre-encode the 30 discrete prompts into a 56 MB cache.
- [`train/export_mlx_q4.py`](train/export_mlx_q4.py): Merge LoRA and export a standalone 2.18 GB MLX 4-bit checkpoint.

## Xprite Ecosystem

- **[Xprite](https://xprite.cc)** — Browser-based pixel art editor
- **[xprite-pixelate](https://github.com/rhinoc/xprite-pixelate)** — Pure algorithmic TypeScript + WASM pixel grid recovery & image pixelation (zero dependencies, runs in browsers)
- **xpixel-flux2** *(this repo)* — AI semantic pixel-art & transparent RGBA sprite generation on `FLUX.2-klein-4B`
- **[xprite-lighter](https://github.com/rhinoc/xprite-lighter)** / **[xprite-phase](https://github.com/rhinoc/xprite-phase)** — Companion pixel-art tooling

## License

- Code: [Apache-2.0](LICENSE)
- Base model: `black-forest-labs/FLUX.2-klein-4B` (Apache-2.0)
- Trained weights on [Hugging Face](https://huggingface.co/rhinoc/xpixel-flux2): [CC BY-SA 4.0](MODEL_LICENSE.md)
