"""XPixel FLUX.2: True 1x Pixel Art & Transparent RGBA Sprite Generation."""
from __future__ import annotations

from xpixel.lattice import (
    compute_base_sigmas,
    compute_klein_4step_sigmas,
    plan_lattice_grid,
    recover_exact_lattice_medoid,
)
from xpixel.preprocess import NEUTRAL_MATTE, clean_x_rgba_for_matte
from xpixel.prompts import build_pixel_prompt

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "NEUTRAL_MATTE",
    "build_pixel_prompt",
    "clean_x_rgba_for_matte",
    "compute_base_sigmas",
    "compute_klein_4step_sigmas",
    "plan_lattice_grid",
    "recover_exact_lattice_medoid",
]
