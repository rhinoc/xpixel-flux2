"""Dual-scale integer lattice planning, Exact Lattice Medoid readout, and sigma schedules."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image


def plan_lattice_grid(
    orig_w: int,
    orig_h: int,
    target_long: int = 64,
    max_long: int = 96,
) -> tuple[int, int, int, int, int]:
    """Dual-scale integer lattice aligned to FLUX.2's 8x VAE and 16x16 DiT tokens.

    - target_long <= 24: scale = 16 (1 logical pixel = 1 exact 16x16 DiT token, step=1, min_short=8)
    - target_long >= 25: scale = 8  (1 logical pixel = 1x1 VAE latent cell, step=2, min_short=12, area <= 96*64)

    Returns (grid_w, grid_h, scale, out_w, out_h).
    """
    tl = max(12, min(max_long, int(target_long)))
    if tl <= 24:
        scale = 16
        min_short = 8
        if orig_h >= orig_w:
            gh = max(12, min(24, tl))
            gw = max(min_short, min(24, int(round(gh * orig_w / float(orig_h)))))
        else:
            gw = max(12, min(24, tl))
            gh = max(min_short, min(24, int(round(gw * orig_h / float(orig_w)))))
        return gw, gh, scale, gw * scale, gh * scale

    scale = 8
    step = 2
    min_short = 12
    if orig_h >= orig_w:
        gh = max(26, min(max_long, ((tl + 1) // step) * step))
        gw = max(min_short, min(max_long, int(round((gh * orig_w / float(orig_h)) / step)) * step))
    else:
        gw = max(26, min(max_long, ((tl + 1) // step) * step))
        gh = max(min_short, min(max_long, int(round((gw * orig_h / float(orig_w)) / step)) * step))
    while gw * gh > 96 * 64 and max(gw, gh) > 64:
        if gw >= gh:
            gw -= 2
        else:
            gh -= 2
    return gw, gh, scale, gw * scale, gh * scale


def recover_exact_lattice_medoid(
    im_rgb: Image.Image,
    grid_w: int,
    grid_h: int,
    scale: int,
    std_thresh: float = 8.0,
) -> tuple[Image.Image, float]:
    """Recover strict 1x native pixel grid using center-cropped bimodal L1-medoid readout.

    Crops the outer 1/4 border of every `scale x scale` block (avoiding continuous VAE seam
    anti-aliasing), uses median on flat blocks, and resolves rare high-variance bimodal boundary
    blocks with center-weighted 2-means + L1-medoid so 50/50 edges never average into gray noise.

    Returns (native_1x_rgb_image, intra_block_purity).
    """
    arr = np.asarray(im_rgb.convert("RGB"), dtype=np.uint8)
    expected_h, expected_w = grid_h * scale, grid_w * scale
    if arr.shape[0] != expected_h or arr.shape[1] != expected_w:
        arr = np.asarray(
            im_rgb.convert("RGB").resize((expected_w, expected_h), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )

    margin = max(1, scale // 4)
    blocks = arr.reshape(grid_h, scale, grid_w, scale, 3)
    inner = blocks[:, margin : scale - margin, :, margin : scale - margin, :]
    m = inner.shape[1]
    inner_flat = inner.transpose(0, 2, 1, 3, 4).reshape(grid_h, grid_w, m * m, 3)

    std_per_cell = inner_flat.astype(np.float32).std(axis=2).max(axis=-1)
    purity = float((std_per_cell <= 6.0).mean())
    out = np.median(inner_flat, axis=2).astype(np.uint8)

    yy, xx = np.indices((m, m))
    c0_pos = (m - 1) / 2.0
    dist2_center = ((yy - c0_pos) ** 2 + (xx - c0_pos) ** 2).reshape(-1)
    center_w = np.exp(-dist2_center / max(1.0, (m / 2.0) ** 2)).astype(np.float32)

    high_var_ys, high_var_xs = np.where(std_per_cell > std_thresh)
    for y, x in zip(high_var_ys, high_var_xs):
        pts = inner_flat[y, x].astype(np.float32)
        mean_rgb = pts.mean(axis=0)
        axis = int(np.argmax(pts.var(axis=0)))
        mask = pts[:, axis] >= mean_rgb[axis]
        if mask.all() or (~mask).all():
            continue
        for _ in range(3):
            c1 = pts[mask].mean(axis=0)
            c0 = pts[~mask].mean(axis=0)
            d1 = np.abs(pts - c1).sum(axis=1)
            d0 = np.abs(pts - c0).sum(axis=1)
            new_mask = d1 < d0
            if new_mask.all() or (~new_mask).all() or np.array_equal(new_mask, mask):
                break
            mask = new_mask
        w1 = float(center_w[mask].sum())
        w0 = float(center_w[~mask].sum())
        chosen = pts[mask] if w1 >= w0 else pts[~mask]
        dists = np.abs(chosen[:, None, :] - chosen[None, :, :]).sum(axis=2).sum(axis=1)
        medoid = chosen[int(np.argmin(dists))]
        out[y, x] = np.clip(np.round(medoid), 0, 255).astype(np.uint8)

    return Image.fromarray(out, "RGB"), round(purity, 4)


def clean_pixel_perfect_outlines_safe(
    im_rgba: Image.Image,
    transparent: bool = False,
    dark_lum: float = 64.0,
) -> Image.Image:
    """Eye-safe Aseprite-style L-corner cleaner for 1px dark outlines.

    Protects tiny isolated dark eye/pupil clusters (<= 6px) from erosion.
    """
    arr = np.asarray(im_rgba.convert("RGBA"), dtype=np.uint8).copy()
    h, w = arr.shape[:2]
    if h < 16 or w < 16:
        return im_rgba

    fg0 = (arr[..., 3] >= 128) if transparent else np.ones((h, w), dtype=bool)
    lum0 = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    dark0 = fg0 & (lum0 < dark_lum)
    protected = np.zeros((h, w), dtype=bool)
    visited = np.zeros((h, w), dtype=bool)
    dys = (-1, -1, -1, 0, 0, 1, 1, 1)
    dxs = (-1, 0, 1, -1, 1, -1, 0, 1)
    ys_d, xs_d = np.where(dark0)
    for sy, sx in zip(ys_d, xs_d):
        sy, sx = int(sy), int(sx)
        if visited[sy, sx]:
            continue
        stack = [(sy, sx)]
        comp = []
        visited[sy, sx] = True
        while stack:
            cy, cx = stack.pop()
            comp.append((cy, cx))
            for dy, dx in zip(dys, dxs):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and dark0[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        if len(comp) <= 6:
            for cy, cx in comp:
                protected[cy, cx] = True

    for _pass in range(2):
        fg = (arr[..., 3] >= 128) if transparent else np.ones((h, w), dtype=bool)
        lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        dark = fg & (lum < dark_lum)
        d = dark
        up, dn, lt, rt = d[:-2, 1:-1], d[2:, 1:-1], d[1:-1, :-2], d[1:-1, 2:]
        ul, ur, dl, dr = d[:-2, :-2], d[:-2, 2:], d[2:, :-2], d[2:, 2:]
        c = d[1:-1, 1:-1] & (~protected[1:-1, 1:-1])
        cand_mask = c & (
            (up & lt & (~dn) & (~rt) & (~dr))
            | (up & rt & (~dn) & (~lt) & (~dl))
            | (dn & lt & (~up) & (~rt) & (~ur))
            | (dn & rt & (~up) & (~lt) & (~ul))
        )
        ys, xs = np.where(cand_mask)
        if len(ys) == 0:
            break
        for yi, xi in zip(ys + 1, xs + 1):
            y, x = int(yi), int(xi)
            if protected[y, x]:
                continue
            u_, d_, l_, r_ = dark[y - 1, x], dark[y + 1, x], dark[y, x - 1], dark[y, x + 1]
            ul_, ur_, dl_, dr_ = dark[y - 1, x - 1], dark[y - 1, x + 1], dark[y + 1, x - 1], dark[y + 1, x + 1]
            if u_ and l_ and (not d_) and (not r_) and (not dr_):
                n1, n2, nd = (y + 1, x), (y, x + 1), (y + 1, x + 1)
            elif u_ and r_ and (not d_) and (not l_) and (not dl_):
                n1, n2, nd = (y + 1, x), (y, x - 1), (y + 1, x - 1)
            elif d_ and l_ and (not u_) and (not r_) and (not ur_):
                n1, n2, nd = (y - 1, x), (y, x + 1), (y - 1, x + 1)
            elif d_ and r_ and (not u_) and (not l_) and (not ul_):
                n1, n2, nd = (y - 1, x), (y, x - 1), (y - 1, x - 1)
            else:
                continue

            if transparent and (arr[n1[0], n1[1], 3] < 128) and (arr[n2[0], n2[1], 3] < 128):
                arr[y, x] = (0, 0, 0, 0)
            else:
                opts = [arr[ny, nx] for (ny, nx) in (n1, n2) if (not transparent or arr[ny, nx, 3] >= 128)]
                if not opts:
                    arr[y, x] = (0, 0, 0, 0)
                elif len(opts) == 2 and (not transparent or arr[nd[0], nd[1], 3] >= 128):
                    d0 = np.abs(opts[0][:3].astype(np.float32) - arr[nd[0], nd[1], :3].astype(np.float32)).sum()
                    d1 = np.abs(opts[1][:3].astype(np.float32) - arr[nd[0], nd[1], :3].astype(np.float32)).sum()
                    arr[y, x] = opts[0] if d0 <= d1 else opts[1]
                else:
                    arr[y, x] = opts[0]
            dark[y, x] = False

    return Image.fromarray(arr, "RGBA")


def compute_klein_4step_sigmas(seq_len: int) -> list[float]:
    """Official FLUX.2-klein-4B 4-step shifted sigma schedule (returns 4 non-zero sigmas)."""
    mu = 0.5 + ((max(256, min(4096, seq_len)) - 256.0) / (4096.0 - 256.0)) * (1.15 - 0.5)
    raw = [1.0, 0.75, 0.50, 0.25]
    emu = math.exp(mu)
    shifted = []
    for s in raw:
        if s >= 1.0 - 1e-6:
            shifted.append(1.0)
        else:
            shifted.append(emu / (emu + (1.0 / s - 1.0)))
    return shifted


def compute_base_sigmas(image_seq_len: int, num_steps: int) -> list[float]:
    """Official FLUX.2 empirical-mu shifted flow-matching sigma schedule for base-4B (includes trailing 0.0)."""
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        mu = float(a2 * image_seq_len + b2)
    else:
        m_200 = a2 * image_seq_len + b2
        m_10 = a1 * image_seq_len + b1
        a = (m_200 - m_10) / 190.0
        b = m_200 - 200.0 * a
        mu = float(a * num_steps + b)
    ts = np.linspace(1.0, 1.0 / num_steps, num_steps, dtype=np.float64)
    exp_mu = math.exp(mu)
    return [float(exp_mu / (exp_mu + (1.0 / t - 1.0))) for t in ts] + [0.0]
