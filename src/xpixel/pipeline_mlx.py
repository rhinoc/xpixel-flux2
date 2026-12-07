"""Apple Silicon MLX 4-bit inference pipeline for XPixel FLUX.2 (runs cleanly in ~3.3-3.8 GB on 16GB Macs)."""
from __future__ import annotations

import pathlib
import time

import mlx.core as mx
import numpy as np
import torch
from diffusers import AutoencoderKLFlux2
from diffusers.utils import logging as diffusers_logging
from huggingface_hub import hf_hub_download
from PIL import Image

from xpixel.kv_cache import (
    decode_vae_flux2,
    encode_vae_flux2,
    neg1_1_to_pil,
    pack_latents,
    pil_to_neg1_1,
    prepare_ids,
    unpack_latents,
)
from xpixel.lattice import (
    clean_pixel_perfect_outlines_safe,
    compute_klein_4step_sigmas,
    plan_lattice_grid,
    recover_exact_lattice_medoid,
)
from xpixel.mlx_flux2_klein import MLXFlux2KleinTransformer, compute_flux2_rope
from xpixel.pipeline_torch import DEFAULT_HF_REPO, DEFAULT_LORA_FILENAME, DEFAULT_PROMPT_CACHE_FILENAME, PixelateResult
from xpixel.preprocess import NEUTRAL_MATTE, clean_x_rgba_for_matte
from xpixel.prompts import build_pixel_prompt, load_prompt_cache

DEFAULT_MLX_Q4_FILENAME = "mlx_4bit_v8_5_1.safetensors"


class XPixelMLXPipeline:
    def __init__(
        self,
        bits: int = 4,
        hf_repo: str = DEFAULT_HF_REPO,
        quantized_mlx_path: str | pathlib.Path | None = None,
        lora_path: str | pathlib.Path | None = None,
        prompt_cache_path: str | pathlib.Path | None = None,
        lora_scale: float = 1.15,
        local_files_only: bool = False,
    ) -> None:
        diffusers_logging.set_verbosity_error()
        self.bits = bits
        self.vae_dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

        if prompt_cache_path is None:
            prompt_cache_path = hf_hub_download(hf_repo, DEFAULT_PROMPT_CACHE_FILENAME, local_files_only=local_files_only)
        self.prompt_cache = load_prompt_cache(prompt_cache_path)

        self.vae = AutoencoderKLFlux2.from_pretrained(
            "black-forest-labs/FLUX.2-klein-4B",
            subfolder="vae",
            torch_dtype=torch.bfloat16,
            local_files_only=local_files_only,
        ).to(self.vae_dev).eval()

        # Auto-fetch pre-quantized 2.18 GB 4-bit MLX checkpoint when using default LoRA & scale
        if (
            quantized_mlx_path is None
            and bits == 4
            and lora_path is None
            and abs(float(lora_scale) - 1.15) < 1e-6
        ):
            try:
                quantized_mlx_path = hf_hub_download(
                    hf_repo, DEFAULT_MLX_Q4_FILENAME, local_files_only=local_files_only
                )
            except Exception:
                quantized_mlx_path = None

        if quantized_mlx_path is not None and pathlib.Path(quantized_mlx_path).is_file():
            self.transformer = MLXFlux2KleinTransformer.load_quantized(quantized_mlx_path, bits=bits, group_size=64)
        else:
            if lora_path is None:
                lora_path = hf_hub_download(hf_repo, DEFAULT_LORA_FILENAME, local_files_only=local_files_only)
            trans_sf = hf_hub_download(
                "black-forest-labs/FLUX.2-klein-4B",
                "transformer/diffusion_pytorch_model.safetensors",
                local_files_only=local_files_only,
            )
            self.transformer = MLXFlux2KleinTransformer.load_from_diffusers_streaming(
                trans_sf, lora_safetensors=lora_path, lora_scale=lora_scale, bits=bits, group_size=64, dtype=mx.bfloat16
            )

    def pixelate(
        self,
        image: Image.Image,
        target_long: int = 64,
        outline_mode: int = 2,
        transparent: str = "auto",
        pixel_perfect: bool = False,
        use_kv_cache: bool = True,
        seed: int = 42,
    ) -> PixelateResult:
        t0 = time.perf_counter()
        im = image.convert("RGBA")
        a_np = np.asarray(im.split()[-1], dtype=np.uint8)
        has_alpha = bool((a_np < 245).any())
        is_sbs = True if transparent == "rgba" else (False if transparent == "rgb" else has_alpha)

        gw, gh, sc, ow, oh = plan_lattice_grid(im.width, im.height, target_long=target_long, max_long=96)
        prompt = build_pixel_prompt(gw, gh, sc, outline_mode=outline_mode, dither_mode=1, sbs_rgba=is_sbs)
        p_e_pt, p_i_pt = self.prompt_cache[prompt]
        txt_len = min(128, p_e_pt.shape[1])
        p_e_pt = p_e_pt[:, :txt_len, :]
        p_i_pt = p_i_pt[:, :txt_len, :] if p_i_pt.ndim == 3 else p_i_pt[:txt_len, :]
        lh, lw = oh // 16, ow // 16

        with torch.no_grad():
            if is_sbs:
                x_rgb_im, x_alp_l = clean_x_rgba_for_matte(im, ow, oh, sc, matte=NEUTRAL_MATTE)
                x_both = torch.cat([pil_to_neg1_1(x_rgb_im), pil_to_neg1_1(x_alp_l.convert("RGB"))], dim=0).to(self.vae_dev)
                l_both = encode_vae_flux2(self.vae, x_both)
                cond_pt = pack_latents(torch.cat([l_both[:1], l_both[1:]], dim=3))
                w_lat = 2 * lw
            else:
                if has_alpha:
                    wbg = Image.new("RGBA", im.size, (255, 255, 255, 255))
                    x_rgb_im = Image.alpha_composite(wbg, im).convert("RGB").resize((ow, oh), Image.Resampling.LANCZOS)
                else:
                    x_rgb_im = im.convert("RGB").resize((ow, oh), Image.Resampling.LANCZOS)
                cond_pt = pack_latents(encode_vae_flux2(self.vae, pil_to_neg1_1(x_rgb_im).to(self.vae_dev)))
                w_lat = lw

        n_out = lh * w_lat
        img_ids_pt = torch.cat(
            [
                prepare_ids(1, lh, w_lat, t_coord=0, device=torch.device("cpu")),
                prepare_ids(1, lh, w_lat, t_coord=10, device=torch.device("cpu")),
            ],
            dim=1,
        )
        txt_ids_np = p_i_pt[0].numpy() if p_i_pt.ndim == 3 else p_i_pt.numpy()
        rcos, rsin = compute_flux2_rope(np.concatenate([txt_ids_np, img_ids_pt[0].numpy()], axis=0))
        rcos_out, rsin_out = rcos[txt_len : txt_len + n_out], rsin[txt_len : txt_len + n_out]

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        z = mx.array(torch.randn((1, n_out, 128), generator=gen, dtype=torch.float32).numpy(), dtype=mx.float32)
        cond_mx = mx.array(cond_pt.detach().cpu().float().numpy()).astype(mx.bfloat16)
        pe_mx = mx.array(p_e_pt.detach().cpu().float().numpy()).astype(mx.bfloat16)
        sigmas = compute_klein_4step_sigmas(n_out) + [0.0]

        kv_cache = None
        for i in range(len(sigmas) - 1):
            s_cur, s_nxt = sigmas[i], sigmas[i + 1]
            ts = mx.array([s_cur], dtype=mx.bfloat16)
            if use_kv_cache and kv_cache is not None:
                v_pred = self.transformer.forward_cached(z.astype(mx.bfloat16), ts, rcos_out, rsin_out, kv_cache).astype(mx.float32)
            elif use_kv_cache and i == 1:
                inp = mx.concatenate([z.astype(mx.bfloat16), cond_mx], axis=1)
                v_full, kv_cache = self.transformer(inp, pe_mx, ts, rcos, rsin, extract_n_out=n_out)
                v_pred = v_full[:, :n_out, :].astype(mx.float32)
            else:
                inp = mx.concatenate([z.astype(mx.bfloat16), cond_mx], axis=1)
                v_pred = self.transformer(inp, pe_mx, ts, rcos, rsin)[:, :n_out, :].astype(mx.float32)
            z = z + (s_nxt - s_cur) * v_pred
            mx.eval(z)

        z_np = np.array(z)
        del kv_cache, cond_mx, pe_mx, z
        mx.clear_cache()

        z4 = unpack_latents(torch.from_numpy(z_np).to(self.vae_dev), lh, w_lat)
        with torch.no_grad():
            if is_sbs:
                z_both = torch.cat([z4[:, :, :, :lw], z4[:, :, :, lw:]], dim=0).to(self.vae.dtype)
                d_both = decode_vae_flux2(self.vae, z_both)
                px_rgb, pur_rgb = recover_exact_lattice_medoid(neg1_1_to_pil(d_both[:1]), gw, gh, sc)
                px_alp, pur_alp = recover_exact_lattice_medoid(neg1_1_to_pil(d_both[1:]), gw, gh, sc)
                alp_bin = np.where(np.asarray(px_alp.convert("L")) >= 128, 255, 0).astype(np.uint8)
                out = px_rgb.convert("RGBA")
                out.putalpha(Image.fromarray(alp_bin, "L"))
            else:
                d_rgb = decode_vae_flux2(self.vae, z4.to(self.vae.dtype))
                px_rgb, pur_rgb = recover_exact_lattice_medoid(neg1_1_to_pil(d_rgb), gw, gh, sc)
                pur_alp = 1.0
                out = px_rgb.convert("RGBA")

        if pixel_perfect:
            out = clean_pixel_perfect_outlines_safe(out, transparent=is_sbs)

        return PixelateResult(
            image=out,
            grid_w=gw,
            grid_h=gh,
            scale=sc,
            is_sbs=is_sbs,
            purity_rgb=float(pur_rgb),
            purity_alpha=float(pur_alp),
            elapsed_sec=round(time.perf_counter() - t0, 3),
        )
