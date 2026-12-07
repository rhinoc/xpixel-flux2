"""Discrete color-agnostic prompt templates and pre-encoded prompt cache loader."""
from __future__ import annotations

import pathlib
from typing import Any


def build_pixel_prompt(
    grid_w: int,
    grid_h: int,
    scale: int,
    outline_mode: int = 2,
    dither_mode: int = 1,
    sbs_rgba: bool = False,
    monochrome: bool = False,
) -> str:
    """Build deterministic color-agnostic prompt matching the pre-encoded prompt cache."""
    outl_txt = {
        1: "lineless soft-shaded pixel art with no dark outlines",
        2: "clean natural pixel shading with thin single-pixel edge definition",
        3: "crisp continuous 1-pixel thin pixel-perfect dark outlines with no double-pixel corners",
    }.get(outline_mode, "clean natural pixel shading with thin single-pixel edge definition")
    dith_txt = {
        1: "flat solid pixel color clusters without dithering",
        2: "subtle clean pixel dithering",
        3: "retro ordered dithering",
    }.get(dither_mode, "flat solid pixel color clusters without dithering")

    long_side = max(grid_w, grid_h)
    if long_side <= 18:
        sz_label = "16px ultra-compact retro"
    elif long_side <= 24:
        sz_label = "24px chunky retro"
    elif long_side <= 32:
        sz_label = "32px retro"
    elif long_side <= 48:
        sz_label = "48px"
    else:
        sz_label = "64px"

    if monochrome:
        head = (
            f"Convert this exact grayscale image into monochrome black-and-white ink {sz_label} pixel art "
            f"({scale}x integer pixel blocks, no grid lines). Preserve exact monochrome brightness and contrast. "
        )
    else:
        head = (
            f"Convert this exact image into authentic hand-drawn {sz_label} pixel art "
            f"({scale}x integer pixel blocks, no grid lines). "
            f"Strictly preserve the exact original colors, brightness, contrast, lighting, and background. "
        )
    base = head + f"Use {outl_txt}, {dith_txt}, clean limited pixel palette, sharp crisp pixel edges, zero blur, zero anti-aliasing."
    if sbs_rgba:
        return (
            base
            + " Side-by-side native RGBA sprite sheet: left half is vivid foreground pixel art on neutral gray matte; "
            + "right half is its exact aligned 1-bit white-on-black alpha silhouette mask."
        )
    return base


def all_discrete_prompts(include_monochrome: bool = False) -> list[str]:
    """Return all unique discrete prompts (30 color prompts, or 60 with monochrome)."""
    prompts: set[str] = set()
    monos = (False, True) if include_monochrome else (False,)
    for sz, sc in ((16, 16), (24, 16), (32, 8), (48, 8), (64, 8)):
        for outl in (1, 2, 3):
            for sbs in (False, True):
                for mono in monos:
                    prompts.add(build_pixel_prompt(sz, sz, sc, outl, 1, sbs_rgba=sbs, monochrome=mono))
    return sorted(prompts)


def load_prompt_cache(path: str | pathlib.Path) -> dict[str, tuple[Any, Any]]:
    import torch

    return torch.load(str(path), map_location="cpu", weights_only=True)
