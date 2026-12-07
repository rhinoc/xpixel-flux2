#!/usr/bin/env python3
"""Clean standalone FLUX.2-klein-base-4B Pixel-Art Edit LoRA trainer (single 24 GB GPU).

Implements the exact v8.5 training recipe:
  1. Pure Flow Matching velocity prediction on FLUX.2-klein-base-4B (100 LoRA layers, rank=32)
  2. Dual-scale integer lattice (scale=16 for <=24px, scale=8 for 25..96px) + SBS [RGB | Alpha] transparent training
  3. Input-Only Jitter on X (sub-cell shift, +/-1.5% scale, mild morphology) while Y stays strictly 1px locked
  4. Offline pre-encoded Qwen3-4B prompt cache (text encoder freed before training, saving ~8 GB VRAM)
  5. Optional frozen lightweight 1x Flux2PixelDecoder supervision + periodic official-VAE intra-block flatness loss
  6. Adaptive gradient checkpointing (OFF for n_out <= 1024 for ~25-30% faster throughput, ON for large SBS samples)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import Flux2KleinPipeline
from diffusers.utils import logging as diffusers_logging
from PIL import Image, ImageFilter
from safetensors.torch import save_file

from xpixel.kv_cache import (
    DEFAULT_FLUX2_LORA_SUFFIXES,
    decode_vae_flux2,
    encode_vae_flux2,
    pack_latents,
    pil_to_neg1_1,
    prepare_ids,
    unpack_latents,
)
from xpixel.lattice import compute_klein_4step_sigmas, plan_lattice_grid
from xpixel.pixel_decoder import Flux2PixelDecoder, load_pixel_decoder
from xpixel.preprocess import NEUTRAL_MATTE, bleed_rgb_outward_np, clean_x_rgba_for_matte
from xpixel.prompts import all_discrete_prompts, build_pixel_prompt


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 32, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / float(rank)
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_A = nn.Linear(base.in_features, rank, bias=False, device=dev, dtype=torch.float32)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False, device=dev, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self._base_dtype = dt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = self.lora_B(self.lora_A(x.float())) * self.scale
        return base_out + delta.to(base_out.dtype)


def inject_lora(transformer: nn.Module, rank: int = 32, alpha: float = 32.0) -> list[str]:
    targets = [
        (name, mod)
        for name, mod in transformer.named_modules()
        if isinstance(mod, nn.Linear)
        and ("transformer_blocks." in name or "single_transformer_blocks." in name)
        and name.endswith(DEFAULT_FLUX2_LORA_SUFFIXES)
    ]
    for full_name, lin in targets:
        parts = full_name.split(".")
        parent = transformer
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], LoRALinear(lin, rank=rank, alpha=alpha))
    return [t[0] for t in targets]


def save_lora(transformer: nn.Module, path: pathlib.Path, rank: int = 32) -> None:
    sd = {}
    for name, mod in transformer.named_modules():
        if isinstance(mod, LoRALinear):
            sd[f"transformer.{name}.lora_A.weight"] = mod.lora_A.weight.detach().cpu().to(torch.bfloat16)
            sd[f"transformer.{name}.lora_B.weight"] = mod.lora_B.weight.detach().cpu().to(torch.bfloat16)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(path), metadata={"rank": str(rank), "lora_alpha": str(rank), "format": "diffusers_peft_comfyui"})


def apply_input_jitter(
    x_rgb: Image.Image,
    x_alp: Image.Image | None,
    scale: int,
    rng: random.Random,
    p_jitter: float = 0.65,
) -> tuple[Image.Image, Image.Image | None]:
    if rng.random() >= p_jitter:
        return x_rgb, x_alp
    ow, oh = x_rgb.size
    out_rgb, out_alp = x_rgb, x_alp

    if rng.random() < 0.35:
        fx = rng.uniform(0.985, 1.015)
        fy = fx if rng.random() < 0.70 else rng.uniform(0.985, 1.015)
        nw, nh = max(16, int(round(ow * fx))), max(16, int(round(oh * fy)))

        def _scale_center(im: Image.Image) -> Image.Image:
            arr = np.asarray(im.resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.uint8)
            if nw >= ow:
                sx0 = (nw - ow) // 2
                arr = arr[:, sx0 : sx0 + ow]
            else:
                pl = (ow - nw) // 2
                arr = np.pad(arr, ((0, 0), (pl, ow - nw - pl), (0, 0)), mode="edge")
            if nh >= oh:
                sy0 = (nh - oh) // 2
                arr = arr[sy0 : sy0 + oh, :]
            else:
                pt = (oh - nh) // 2
                arr = np.pad(arr, ((pt, oh - nh - pt), (0, 0), (0, 0)), mode="edge")
            return Image.fromarray(arr, "RGB")

        out_rgb = _scale_center(out_rgb)
        if out_alp is not None:
            out_alp = _scale_center(out_alp)

    if rng.random() < 0.85:
        max_s = 3 if scale == 8 else 4
        dx, dy = rng.randint(-max_s, max_s), rng.randint(-max_s, max_s)
        if dx != 0 or dy != 0:
            def _shift(im: Image.Image) -> Image.Image:
                padded = np.pad(np.asarray(im, dtype=np.uint8), ((max_s, max_s), (max_s, max_s), (0, 0)), mode="edge")
                return Image.fromarray(padded[max_s - dy : max_s - dy + oh, max_s - dx : max_s - dx + ow], "RGB")

            out_rgb = _shift(out_rgb)
            if out_alp is not None:
                out_alp = _shift(out_alp)

    if rng.random() < (0.42 if scale == 8 else 0.15):
        if rng.random() < 0.65:
            filt = out_rgb.filter(ImageFilter.MinFilter(3))
            ab = rng.uniform(0.40, 1.00) if scale == 8 else rng.uniform(0.25, 0.55)
        else:
            filt = out_rgb.filter(ImageFilter.MaxFilter(3))
            ab = rng.uniform(0.35, 0.80) if scale == 8 else rng.uniform(0.20, 0.45)
        out_rgb = Image.blend(out_rgb, filt, ab)

    return out_rgb, out_alp


def prepare_pair(row: dict, data_root: pathlib.Path, rng: random.Random, sbs_prob: float) -> tuple:
    x_im = Image.open(data_root / row["x_path"]).convert("RGBA")
    y_im = Image.open(data_root / row["y_path"]).convert("RGBA")
    y_arr = np.asarray(y_im, dtype=np.uint8)
    has_alpha = bool(row.get("transparent", (y_arr[..., 3] < 245).any()))
    gw, gh, sc, ow, oh = plan_lattice_grid(y_im.width, y_im.height, target_long=max(y_im.width, y_im.height))
    y_im = y_im.resize((gw, gh), Image.Resampling.NEAREST)
    y_arr = np.asarray(y_im, dtype=np.uint8)

    is_sbs = has_alpha and (rng.random() < sbs_prob)
    outline_mode = int(row.get("outline_mode", 2))
    prompt = build_pixel_prompt(gw, gh, sc, outline_mode=outline_mode, dither_mode=1, sbs_rgba=is_sbs)

    if is_sbs:
        fg = y_arr[..., 3] >= 128
        y_bled = bleed_rgb_outward_np(y_arr[..., :3], fg, iters=1)
        fg_dil = np.asarray(
            Image.fromarray((fg.astype(np.uint8) * 255), "L").filter(ImageFilter.MaxFilter(3)), dtype=np.uint8
        ) >= 128
        matte = np.full((gh, gw, 3), NEUTRAL_MATTE, dtype=np.uint8)
        y_rgb_1x = Image.fromarray(np.where(fg_dil[..., None], y_bled, matte), "RGB")
        y_alp_1x = Image.fromarray(np.where(fg, 255, 0).astype(np.uint8), "L").convert("RGB")
        y_rgb = y_rgb_1x.resize((ow, oh), Image.Resampling.NEAREST)
        y_alp = y_alp_1x.resize((ow, oh), Image.Resampling.NEAREST)
        x_rgb, x_alp_l = clean_x_rgba_for_matte(x_im, ow, oh, sc, matte=NEUTRAL_MATTE)
        x_alp = x_alp_l.convert("RGB")
    else:
        bg_col = (255, 255, 255, 255)
        y_rgb = Image.alpha_composite(Image.new("RGBA", (gw, gh), bg_col), y_im).convert("RGB").resize((ow, oh), Image.Resampling.NEAREST)
        x_rgb = Image.alpha_composite(Image.new("RGBA", x_im.size, bg_col), x_im).convert("RGB").resize((ow, oh), Image.Resampling.LANCZOS)
        y_alp = x_alp = None

    return x_rgb, x_alp, y_rgb, y_alp, prompt, gw, gh, sc, is_sbs


def intra_block_flatness_loss(dec_neg1_1: torch.Tensor, scale: int) -> torch.Tensor:
    img = (dec_neg1_1.float() + 1.0) * 0.5
    b, c, h, w = img.shape
    gh, gw = h // scale, w // scale
    blocks = img.view(b, c, gh, scale, gw, scale)
    m = max(1, scale // 4)
    inner = blocks[:, :, :, m : scale - m, :, m : scale - m]
    mean = inner.mean(dim=(3, 5), keepdim=True)
    return ((inner - mean) ** 2).mean()


def main() -> None:
    ap = argparse.ArgumentParser(description="Train XPixel FLUX.2-klein-base-4B pixel-art LoRA.")
    ap.add_argument("--train-jsonl", type=pathlib.Path, required=True)
    ap.add_argument("--data-root", type=pathlib.Path, default=pathlib.Path("."))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("runs/xpixel_lora"))
    ap.add_argument("--model-id", default="black-forest-labs/FLUX.2-klein-base-4B")
    ap.add_argument("--pixel-decoder", type=pathlib.Path, default=None, help="Optional frozen Flux2PixelDecoder .pt")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--sbs-prob", type=float, default=0.40)
    ap.add_argument("--jitter-prob", type=float, default=0.65)
    ap.add_argument("--flat-w", type=float, default=3.5)
    ap.add_argument("--pixdec-w", type=float, default=0.95)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    diffusers_logging.set_verbosity_error()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    rows = [json.loads(l) for l in args.train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert rows, f"Empty training manifest: {args.train_jsonl}"

    pixdec = None
    if args.pixel_decoder is not None and args.pixel_decoder.is_file():
        pixdec, _ = load_pixel_decoder(str(args.pixel_decoder), device=dev)
        pixdec.eval().requires_grad_(False)

    pipe = Flux2KleinPipeline.from_pretrained(args.model_id, torch_dtype=torch.bfloat16)
    pipe.text_encoder.to(dev)
    prompt_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        for pr in [""] + all_discrete_prompts(include_monochrome=False):
            pe, pi = pipe.encode_prompt(prompt=pr, device=dev, num_images_per_prompt=1)
            prompt_cache[pr] = (pe.cpu(), pi.cpu())
    transformer, vae = pipe.transformer, pipe.vae
    del pipe.text_encoder, pipe.tokenizer, pipe
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    vae.to(dev, dtype=torch.bfloat16).eval().requires_grad_(False)
    transformer.to(dev, dtype=torch.bfloat16)
    replaced = inject_lora(transformer, rank=args.rank, alpha=float(args.rank))
    params = [p for m in transformer.modules() if isinstance(m, LoRALinear) for p in (m.lora_A.weight, m.lora_B.weight)]
    print(f"[xpixel-train] {len(rows)} samples | {len(replaced)} LoRA layers (r={args.rank}) | steps={args.steps}", flush=True)

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.99))
    warmup = 50
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup if s < warmup else 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )
    neg_e, neg_i = prompt_cache[""]
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        lv_acc = 0.0
        for _ in range(args.grad_accum):
            row = rng.choice(rows)
            x_rgb, x_alp, y_rgb, y_alp, prompt, gw, gh, sc, is_sbs = prepare_pair(row, args.data_root, rng, args.sbs_prob)
            x_rgb, x_alp = apply_input_jitter(x_rgb, x_alp, sc, rng, p_jitter=args.jitter_prob)

            with torch.no_grad():
                y_t = pil_to_neg1_1(y_rgb).to(dev)
                x_t = pil_to_neg1_1(x_rgb).to(dev)
                y_lat, x_lat = encode_vae_flux2(vae, y_t), encode_vae_flux2(vae, x_t)
                lh, lw = y_lat.shape[2], y_lat.shape[3]
                y_01_1x = F.avg_pool2d(((y_t.float() + 1.0) * 0.5).clamp(0.0, 1.0), kernel_size=sc, stride=sc)

                if is_sbs and y_alp is not None and x_alp is not None:
                    ya_t, xa_t = pil_to_neg1_1(y_alp).to(dev), pil_to_neg1_1(x_alp).to(dev)
                    ya_lat, xa_lat = encode_vae_flux2(vae, ya_t), encode_vae_flux2(vae, xa_t)
                    fg_1x = (F.avg_pool2d(((ya_t[:, :1].float() + 1.0) * 0.5).clamp(0.0, 1.0), kernel_size=sc, stride=sc) >= 0.5).float()
                    x0_all = pack_latents(torch.cat([y_lat, ya_lat], dim=3))
                    cond_all = pack_latents(torch.cat([x_lat, xa_lat], dim=3))
                    w_lat = 2 * lw
                else:
                    ya_lat = fg_1x = None
                    x0_all, cond_all, w_lat = pack_latents(y_lat), pack_latents(x_lat), lw

                n_out = lh * w_lat
                comb_ids = torch.cat([prepare_ids(1, lh, w_lat, 0, dev), prepare_ids(1, lh, w_lat, 10, dev)], dim=1)
                u_s = rng.random()
                if u_s < 0.18:
                    s_val = 1.0
                elif u_s < 0.40:
                    s_val = rng.choice(compute_klein_4step_sigmas(n_out)[1:])
                else:
                    s_val = float(torch.sigmoid(torch.randn((1,))).clamp(0.02, 0.99).item())
                eps = torch.randn_like(x0_all)
                z_t = (1.0 - s_val) * x0_all + s_val * eps
                v_tgt = (eps - x0_all).float()

            if s_val < 0.995 and rng.random() < 0.10:
                pe, pi = neg_e.to(dev, dtype=torch.bfloat16), neg_i.to(dev)
            else:
                pe, pi = prompt_cache[prompt][0].to(dev, dtype=torch.bfloat16), prompt_cache[prompt][1].to(dev)

            # Adaptive gradient checkpointing
            if n_out > 1024 or (is_sbs and n_out > 768):
                transformer.enable_gradient_checkpointing()
            else:
                transformer.disable_gradient_checkpointing()

            inp = torch.cat([z_t, cond_all], dim=1).to(torch.bfloat16)
            ts = torch.tensor([s_val], device=dev, dtype=torch.bfloat16)
            v_tok = transformer(
                hidden_states=inp, timestep=ts, guidance=None,
                encoder_hidden_states=pe, txt_ids=pi, img_ids=comb_ids, return_dict=False,
            )[0][:, :n_out].float()

            loss = F.mse_loss(v_tok, v_tgt)
            x0h4 = unpack_latents(z_t.float() - s_val * v_tok, lh, w_lat)
            x0h_r = x0h4[:, :, :, :lw] if is_sbs else x0h4
            x0h_a = x0h4[:, :, :, lw:] if is_sbs else None

            if pixdec is not None and 0.04 <= s_val <= 0.85:
                zr32 = Flux2PixelDecoder.prep_latent(x0h_r, vae.bn)
                za32 = Flux2PixelDecoder.prep_latent(x0h_a, vae.bn) if x0h_a is not None else None
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16):
                    pd_r, pd_a = pixdec(zr32, scale=sc, z_alp_32=za32)
                pd_rgb_01 = ((pd_r.float() + 1.0) * 0.5).clamp(0.0, 1.0)
                l_pd = F.l1_loss(pd_rgb_01, y_01_1x)
                if is_sbs and pd_a is not None and fg_1x is not None:
                    l_pd = l_pd + 0.5 * F.binary_cross_entropy_with_logits(pd_a.float(), fg_1x)
                loss = loss + args.pixdec_w * max(0.15, min(1.0, (0.88 - s_val) / 0.68)) * l_pd

            if args.flat_w > 0.0 and 0.05 <= s_val <= 0.62 and rng.random() < 0.30:
                dec_r = decode_vae_flux2(vae, x0h_r.to(vae.dtype))
                loss = loss + args.flat_w * (2.2 if sc == 16 else 1.0) * intra_block_flatness_loss(dec_r, sc)

            (loss / args.grad_accum).backward()
            lv_acc += float(loss.item())

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        if step % 25 == 0 or step == 1:
            print(f"[step {step:4d}/{args.steps}] loss={lv_acc/args.grad_accum:.4f} lr={sched.get_last_lr()[0]:.2e} ({(time.perf_counter()-t0)/60:.1f}m)", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save_lora(transformer, args.out / f"xpixel_flux2_step_{step:05d}.safetensors")


if __name__ == "__main__":
    main()
