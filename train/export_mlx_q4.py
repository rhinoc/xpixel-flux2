#!/usr/bin/env python3
"""Export pre-quantized Apple Silicon MLX 4-bit (or 8-bit) FLUX.2-klein-4B + XPixel LoRA weights (~2.18 GB)."""
from __future__ import annotations

import argparse
import pathlib

import mlx.core as mx
from huggingface_hub import hf_hub_download

from xpixel.mlx_flux2_klein import MLXFlux2KleinTransformer


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge LoRA and export pre-quantized MLX safetensors for instant Mac loading.")
    ap.add_argument("--lora", type=pathlib.Path, required=True, help="Path to LoRA .safetensors")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output MLX quantized .safetensors path")
    ap.add_argument("--lora-scale", type=float, default=1.15)
    ap.add_argument("--bits", type=int, choices=(4, 8), default=4)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--transformer-safetensors", type=pathlib.Path, default=None)
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    trans_sf = args.transformer_safetensors
    if trans_sf is None:
        trans_sf = pathlib.Path(
            hf_hub_download(
                "black-forest-labs/FLUX.2-klein-4B",
                "transformer/diffusion_pytorch_model.safetensors",
                local_files_only=args.local_files_only,
            )
        )

    print(f"Streaming merge + {args.bits}-bit quantization (scale={args.lora_scale})...")
    tr = MLXFlux2KleinTransformer.load_from_diffusers_streaming(
        trans_sf,
        lora_safetensors=args.lora,
        lora_scale=args.lora_scale,
        bits=args.bits,
        group_size=args.group_size,
        dtype=mx.bfloat16,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tr.save_quantized(args.out, bits=args.bits, group_size=args.group_size)
    gb = args.out.stat().st_size / 1e9
    print(f"Saved MLX {args.bits}-bit weights -> {args.out} ({gb:.2f} GB)")


if __name__ == "__main__":
    main()
