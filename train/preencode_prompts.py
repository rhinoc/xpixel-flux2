#!/usr/bin/env python3
"""Pre-encode all 30 discrete color-agnostic prompts (trimmed to 128 tokens, ~56 MB) using Qwen3-4B."""
from __future__ import annotations

import argparse
import pathlib

import torch
from diffusers import Flux2KleinPipeline

from xpixel.prompts import all_discrete_prompts


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-encode discrete XPixel prompts so inference needs no text encoder.")
    ap.add_argument("--model-id", default="black-forest-labs/FLUX.2-klein-4B")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("prompt_cache_128.pt"))
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--include-monochrome", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    pipe = Flux2KleinPipeline.from_pretrained(args.model_id, torch_dtype=torch.bfloat16)
    pipe.text_encoder.to(args.device)

    prompts = all_discrete_prompts(include_monochrome=args.include_monochrome)
    cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        for pr in prompts:
            pe, pi = pipe.encode_prompt(prompt=pr, device=args.device, num_images_per_prompt=1)
            pe = pe[:, : args.max_tokens, :].to("cpu", dtype=torch.bfloat16).contiguous()
            pi = (pi[:, : args.max_tokens, :] if pi.ndim == 3 else pi[: args.max_tokens, :]).cpu().contiguous()
            cache[pr] = (pe, pi)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, str(args.out))
    mb = args.out.stat().st_size / 1048576
    print(f"Saved {len(cache)} prompts ({args.max_tokens} tokens each) -> {args.out} ({mb:.1f} MB)")


if __name__ == "__main__":
    main()
