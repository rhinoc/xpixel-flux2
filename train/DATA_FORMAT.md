# Training Data Format (`DATA_FORMAT.md`)

`xpixel-flux2` does **not** redistribute its internal training dataset, but you can train your own
FLUX.2 pixel-art LoRA on a single 24 GB GPU using any paired `(input X, native 1x pixel art Y)` dataset.

## JSONL Manifest Schema

Each line in `train.jsonl` describes one paired training sample:

```json
{
  "x_path": "images/x/sword_photo.png",
  "y_path": "images/y/sword_32x32.png",
  "transparent": true,
  "outline_mode": 2,
  "topic": "item"
}
```

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `x_path` | `string` | Yes | Path (relative to `--data-root`) to the high-res input image `X` (photo, 3D render, anime, vector, etc.). |
| `y_path` | `string` | Yes | Path to the ground-truth **native 1x** pixel-art PNG `Y` (strictly `grid_w × grid_h`, binary alpha `0`/`255` if transparent). |
| `transparent` | `bool` | No | `true` for transparent sprites trained with Side-by-Side (SBS) `[RGB \| Alpha]` joint latents (default: auto-detected from `Y` alpha). |
| `outline_mode` | `int` | No | `1` = lineless, `2` = natural thin shading/edge, `3` = crisp 1px dark outline (default: `2`). |
| `topic` | `string` | No | Optional category tag (`"portrait"`, `"character"`, `"item"`, `"scene"`, etc.). `"portrait"` / `"character"` automatically enable micro-feature eye saliency weighting. |

## Core Training Invariants (What Makes True 1x Pixel Art Work)

1. **Dual-Scale Integer Lattice**: Upscale `Y` strictly by `NEAREST` with `scale=16` for `<= 24px` sprites (1 logical pixel = 1 DiT token) and `scale=8` for `25..96px` sprites (1 logical pixel = 1 VAE latent cell).
2. **Symmetric Transparent Matte**: Bleed opaque foreground RGB outward by 1 logical pixel on `Y` before compositing onto `NEUTRAL_MATTE = (128, 128, 128)`, and run `clean_x_rgba_for_matte` on `X`.
3. **Input-Only Jitter**: Apply sub-cell shift (`< 0.5` cell), slight `±1.5%` scale jitter, and mild morphology dilation/erosion to **`X` only** while keeping `Y` 100% locked to the integer lattice.
4. **Pure Flow Matching + Proxy 1x PixelDecoder Supervision**: Train on `FLUX.2-klein-base-4B` with velocity MSE + frozen lightweight `Flux2PixelDecoder` 1x pixel/OKLab supervision (75% of steps) + periodic official-VAE intra-block flatness loss (30% of low-sigma steps), then mount zero-shot onto `FLUX.2-klein-4B` at `lora_scale=1.15` for 4-step inference.
