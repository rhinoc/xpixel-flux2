"""Transparent RGBA preprocessing: Smart Cutout Halo Defringe, RGB Bleed, and Neutral Matte."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

NEUTRAL_MATTE: tuple[int, int, int] = (128, 128, 128)


def bleed_rgb_outward_np(rgb_u8: np.ndarray, solid_mask: np.ndarray, iters: int = 4) -> np.ndarray:
    """Fast vectorized nearest-foreground RGB diffusion (eliminates semi-transparent dark/gray halos)."""
    if not solid_mask.any() or solid_mask.all():
        return rgb_u8
    rgb = rgb_u8.astype(np.float32).copy()
    known = solid_mask.copy()
    for _ in range(iters):
        if known.all():
            break
        p_rgb = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
        p_k = np.pad(known.astype(np.float32), ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
        s_rgb = (
            p_rgb[:-2, 1:-1] * p_k[:-2, 1:-1, None]
            + p_rgb[2:, 1:-1] * p_k[2:, 1:-1, None]
            + p_rgb[1:-1, :-2] * p_k[1:-1, :-2, None]
            + p_rgb[1:-1, 2:] * p_k[1:-1, 2:, None]
        )
        cnt = p_k[:-2, 1:-1] + p_k[2:, 1:-1] + p_k[1:-1, :-2] + p_k[1:-1, 2:]
        fill = (~known) & (cnt > 0)
        if not fill.any():
            break
        rgb[fill] = s_rgb[fill] / cnt[fill, None]
        known[fill] = True
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def clean_x_rgba_for_matte(
    im_rgba: Image.Image,
    out_w: int,
    out_h: int,
    scale: int,
    alpha_override: Image.Image | None = None,
    matte: tuple[int, int, int] = NEUTRAL_MATTE,
) -> tuple[Image.Image, Image.Image]:
    """De-fringe and resize transparent input X cleanly onto neutral matte.

    1. Smart Cutout Halo Defringe (high-res cutouts >= 128px): strips 1-2px bright low-saturation
       white/gray cutout fringes along dark borders without touching genuine white features.
    2. Outward foreground RGB bleed BEFORE LANCZOS resize so background matte never leaks into edges.
    3. Composites bled RGB onto `matte` using a 0.5-cell dilated crisp mask while keeping the exact
       smooth resized alpha silhouette in `x_alpha_l_out`.
    """
    rgba = im_rgba.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)
    a_src = np.asarray(alpha_override.convert("L"), dtype=np.uint8) if alpha_override is not None else arr[..., 3]
    if a_src.shape[:2] != arr.shape[:2]:
        a_src = np.asarray(
            Image.fromarray(a_src, "L").resize((rgba.width, rgba.height), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )

    rgb_src = arr[..., :3].copy()
    a_src = a_src.copy()

    if min(rgba.width, rgba.height) >= 128:
        erode_px = max(1, min(2, int(round(max(rgba.width, rgba.height) / 300.0))))
        fg_u8 = np.where(a_src >= 220, 255, 0).astype(np.uint8)
        interior = (
            np.asarray(
                Image.fromarray(fg_u8, "L").filter(ImageFilter.MinFilter(erode_px * 2 + 1)),
                dtype=np.uint8,
            )
            >= 128
        )
        if int(interior.sum()) >= 64:
            ring = (fg_u8 >= 128) & (~interior)
            inner_rgb = bleed_rgb_outward_np(rgb_src, interior, iters=erode_px + 2)
            lum_r = 0.299 * rgb_src[..., 0] + 0.587 * rgb_src[..., 1] + 0.114 * rgb_src[..., 2]
            lum_i = 0.299 * inner_rgb[..., 0] + 0.587 * inner_rgb[..., 1] + 0.114 * inner_rgb[..., 2]
            sat_r = rgb_src.max(axis=-1).astype(np.float32) - rgb_src.min(axis=-1).astype(np.float32)
            is_halo = ring & ((lum_r - lum_i) > 35.0) & (sat_r < 55.0)
            if is_halo.any():
                a_src = np.where(is_halo, 0, a_src).astype(np.uint8)
                rgb_src = np.where(is_halo[..., None], inner_rgb, rgb_src).astype(np.uint8)

    solid = a_src >= 220
    if int(solid.sum()) < 16:
        solid = a_src >= 128
    n_iter = max(4, min(10, int(round(max(rgba.width, rgba.height) / max(1, max(out_w, out_h)) * (scale // 2) + 2))))
    bled_rgb_src = bleed_rgb_outward_np(rgb_src, solid, iters=n_iter)

    rgb_res = Image.fromarray(bled_rgb_src, "RGB").resize((out_w, out_h), Image.Resampling.LANCZOS)
    alp_res_l = Image.fromarray(a_src, "L").resize((out_w, out_h), Image.Resampling.LANCZOS)

    a_res_np = np.asarray(alp_res_l, dtype=np.uint8)
    fg_bin = Image.fromarray(np.where(a_res_np >= 96, 255, 0).astype(np.uint8), "L")
    k_dil = max(3, (scale // 2) * 2 + 1)
    fg_dil = fg_bin.filter(ImageFilter.MaxFilter(size=k_dil))

    rgb_res_np = np.asarray(rgb_res, dtype=np.uint8)
    rgb_res_bled = bleed_rgb_outward_np(rgb_res_np, a_res_np >= 160, iters=max(4, scale // 2 + 1))

    fg_dil_m = (np.asarray(fg_dil, dtype=np.uint8) >= 128)[..., None]
    matte_arr = np.full((out_h, out_w, 3), matte, dtype=np.uint8)
    x_rgb_arr = np.where(fg_dil_m, rgb_res_bled, matte_arr)
    return Image.fromarray(x_rgb_arr, "RGB"), alp_res_l
