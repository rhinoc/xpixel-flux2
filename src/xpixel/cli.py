"""Command-line interface for XPixel FLUX.2: `xpixel input.png -o out.png --size 64`."""
from __future__ import annotations

import argparse
import pathlib
import platform
import sys

from PIL import Image


def _pick_backend(requested: str) -> str:
    if requested != "auto":
        return requested
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        try:
            import mlx.core  # noqa: F401

            return "mlx"
        except ImportError:
            pass
    return "torch"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="xpixel",
        description="Convert any image into true 1x native pixel art (with native transparent RGBA support).",
    )
    ap.add_argument("input", type=pathlib.Path, help="Input image path (PNG/JPG/WEBP)")
    ap.add_argument("-o", "--output", type=pathlib.Path, required=True, help="Output 1x pixel-art PNG path")
    ap.add_argument("--size", type=int, default=64, help="Target long side in native pixels (12..96, default: 64)")
    ap.add_argument("--outline", type=int, choices=(1, 2, 3), default=2, help="1=lineless, 2=natural thin, 3=crisp 1px dark (default: 2)")
    ap.add_argument("--transparent", choices=("auto", "rgba", "rgb"), default="auto", help="Alpha mode (default: auto)")
    ap.add_argument("--pixel-perfect", action="store_true", help="Apply eye-safe L-corner double-pixel outline cleanup")
    ap.add_argument("--upscale", type=int, default=1, help="Optional integer NEAREST upscale for preview saving (default: 1 = native 1x)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42)")
    ap.add_argument("--backend", choices=("auto", "torch", "mlx"), default="auto", help="Inference backend (default: auto)")
    ap.add_argument("--bits", type=int, choices=(4, 8), default=4, help="MLX quantization bits on Apple Silicon (default: 4)")
    ap.add_argument("--no-kv-cache", action="store_true", help="Disable static KV@s1 caching")
    ap.add_argument("--hf-repo", default="rhinoc/xpixel-flux2", help="Hugging Face repo hosting LoRA & prompt cache")
    ap.add_argument("--lora", type=pathlib.Path, default=None, help="Optional local LoRA .safetensors path")
    ap.add_argument("--prompt-cache", type=pathlib.Path, default=None, help="Optional local prompt_cache_128.pt path")
    ap.add_argument("--mlx-weights", type=pathlib.Path, default=None, help="Optional pre-quantized MLX .safetensors path")
    ap.add_argument("--lora-scale", type=float, default=1.15, help="LoRA merge scale on 4-step backbone (default: 1.15)")
    ap.add_argument("--local-files-only", action="store_true", help="Never contact Hugging Face Hub")
    args = ap.parse_args(argv)

    if not args.input.is_file():
        print(f"Error: input file not found: {args.input}", file=sys.stderr)
        return 1

    backend = _pick_backend(args.backend)
    print(f"[xpixel] backend={backend} | size={args.size} | outline={args.outline} | transparent={args.transparent}", flush=True)

    if backend == "mlx":
        from xpixel.pipeline_mlx import XPixelMLXPipeline

        pipe = XPixelMLXPipeline(
            bits=args.bits,
            hf_repo=args.hf_repo,
            quantized_mlx_path=args.mlx_weights,
            lora_path=args.lora,
            prompt_cache_path=args.prompt_cache,
            lora_scale=args.lora_scale,
            local_files_only=args.local_files_only,
        )
    else:
        from xpixel.pipeline_torch import XPixelTorchPipeline

        pipe = XPixelTorchPipeline(
            hf_repo=args.hf_repo,
            lora_path=args.lora,
            prompt_cache_path=args.prompt_cache,
            lora_scale=args.lora_scale,
            local_files_only=args.local_files_only,
        )

    im = Image.open(args.input).convert("RGBA")
    res = pipe.pixelate(
        im,
        target_long=args.size,
        outline_mode=args.outline,
        transparent=args.transparent,
        pixel_perfect=args.pixel_perfect,
        use_kv_cache=not args.no_kv_cache,
        seed=args.seed,
    )

    out_im = res.image
    if args.upscale > 1:
        out_im = out_im.resize((out_im.width * args.upscale, out_im.height * args.upscale), Image.Resampling.NEAREST)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_im.save(args.output, format="PNG")
    print(
        f"[xpixel] saved {args.output} ({res.grid_w}x{res.grid_h}, {'RGBA' if res.is_sbs else 'RGB'}, "
        f"purity={res.purity_rgb:.4f}, {res.elapsed_sec:.2f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
