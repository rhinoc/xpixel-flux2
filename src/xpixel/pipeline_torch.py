"""PyTorch CUDA/MPS/CPU inference pipeline for XPixel FLUX.2.

Defaults to the verified fast production recipe:
  - Backbone: black-forest-labs/FLUX.2-klein-4B (Apache-2.0, 4-step distilled)
  - LoRA:     v8.5.1 merged losslessly into nn.Linear at scale=1.15
  - Speedups: pre-encoded 128-token prompt cache (no Qwen3-4B loaded) + static KV cache @ step 1 (KV@s1)
  - Readout:  Official VAE + Exact Lattice Medoid -> strict 1x native pixel art RGBA
"""
from __future__ import annotations

import dataclasses
import pathlib
import time

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel
from diffusers.utils import logging as diffusers_logging
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file

from xpixel.kv_cache import (
    DEFAULT_FLUX2_LORA_SUFFIXES,
    decode_vae_flux2,
    encode_vae_flux2,
    flux2_forward_cached_static_kv,
    flux2_forward_extract_static_kv,
    neg1_1_to_pil,
    pack_latents,
    pil_to_neg1_1,
    prepare_ids,
    unpack_latents,
)
from xpixel.lattice import (
    clean_pixel_perfect_outlines_safe,
    compute_base_sigmas,
    compute_klein_4step_sigmas,
    plan_lattice_grid,
    recover_exact_lattice_medoid,
)
from xpixel.preprocess import NEUTRAL_MATTE, clean_x_rgba_for_matte
from xpixel.prompts import build_pixel_prompt, load_prompt_cache

DEFAULT_HF_REPO = "rhinoc/xpixel-flux2"
DEFAULT_LORA_FILENAME = "flux2_pixel_lora_v8_5_1.safetensors"
DEFAULT_PROMPT_CACHE_FILENAME = "prompt_cache_128.pt"


@dataclasses.dataclass
class PixelateResult:
    image: Image.Image
    grid_w: int
    grid_h: int
    scale: int
    is_sbs: bool
    purity_rgb: float
    purity_alpha: float
    elapsed_sec: float


class XPixelTorchPipeline:
    def __init__(
        self,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
        backbone_mode: str = "fast4",
        hf_repo: str = DEFAULT_HF_REPO,
        lora_path: str | pathlib.Path | None = None,
        prompt_cache_path: str | pathlib.Path | None = None,
        uncond_cache_path: str | pathlib.Path | None = None,
        lora_scale: float | None = None,
        local_files_only: bool = False,
    ) -> None:
        diffusers_logging.set_verbosity_error()
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.dtype = dtype if self.device.type != "cpu" else torch.float32
        self.backbone_mode = "base5" if backbone_mode in ("base5", "base10") else "fast4"
        self.lora_scale = (1.15 if self.backbone_mode == "fast4" else 1.0) if lora_scale is None else float(lora_scale)

        if lora_path is None:
            lora_path = hf_hub_download(hf_repo, DEFAULT_LORA_FILENAME, local_files_only=local_files_only)
        if prompt_cache_path is None:
            prompt_cache_path = hf_hub_download(hf_repo, DEFAULT_PROMPT_CACHE_FILENAME, local_files_only=local_files_only)

        self.prompt_cache = load_prompt_cache(prompt_cache_path)
        self.uncond_cache = None
        if uncond_cache_path is not None and pathlib.Path(uncond_cache_path).is_file():
            ud = torch.load(str(uncond_cache_path), map_location="cpu", weights_only=True)
            self.uncond_cache = (ud["pe"], ud["pi"])

        base_repo = (
            "black-forest-labs/FLUX.2-klein-base-4B"
            if self.backbone_mode == "base5"
            else "black-forest-labs/FLUX.2-klein-4B"
        )
        self.vae = AutoencoderKLFlux2.from_pretrained(
            "black-forest-labs/FLUX.2-klein-4B",
            subfolder="vae",
            torch_dtype=self.dtype,
            local_files_only=local_files_only,
        ).to(self.device).eval()

        tr = Flux2Transformer2DModel.from_pretrained(
            base_repo,
            subfolder="transformer",
            torch_dtype=self.dtype,
            local_files_only=local_files_only,
        )
        self._merge_lora_inplace(tr, str(lora_path), self.lora_scale)
        self.transformer = tr.to(self.device).eval()

    @staticmethod
    def _merge_lora_inplace(tr: Flux2Transformer2DModel, lora_path: str, scale: float) -> int:
        sd = load_file(lora_path, device="cpu")
        # Normalize standard diffusers/ComfyUI `transformer.` prefix while remaining compatible with bare keys
        norm_sd = {(k[len("transformer.") :] if k.startswith("transformer.") else k): v for k, v in sd.items()}
        merged = 0
        with torch.no_grad():
            for name, mod in tr.named_modules():
                if not (isinstance(mod, torch.nn.Linear) and any(name.endswith(s) for s in DEFAULT_FLUX2_LORA_SUFFIXES)):
                    continue
                ka, kb = f"{name}.lora_A.weight", f"{name}.lora_B.weight"
                if ka in norm_sd and kb in norm_sd:
                    w = mod.weight.data.float() + float(scale) * (norm_sd[kb].float() @ norm_sd[ka].float())
                    mod.weight.data.copy_(w.to(mod.weight.dtype))
                    merged += 1
        if merged == 0:
            raise RuntimeError(f"No compatible FLUX.2 LoRA layers found in {lora_path}")
        return merged

    @torch.no_grad()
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
        if prompt not in self.prompt_cache:
            raise KeyError(f"Prompt missing from cache: {prompt[:80]}...")
        p_e, p_i = self.prompt_cache[prompt]
        p_e = p_e.to(self.device, dtype=self.dtype)
        p_i = p_i.to(self.device)
        lh, lw = oh // 16, ow // 16

        if is_sbs:
            x_rgb_im, x_alp_l = clean_x_rgba_for_matte(im, ow, oh, sc, matte=NEUTRAL_MATTE)
            x_both = torch.cat([pil_to_neg1_1(x_rgb_im), pil_to_neg1_1(x_alp_l.convert("RGB"))], dim=0).to(self.device)
            l_both = encode_vae_flux2(self.vae, x_both)
            cond = pack_latents(torch.cat([l_both[:1], l_both[1:]], dim=3)).to(self.dtype)
            w_lat = 2 * lw
        else:
            if has_alpha:
                wbg = Image.new("RGBA", im.size, (255, 255, 255, 255))
                x_rgb_im = Image.alpha_composite(wbg, im).convert("RGB").resize((ow, oh), Image.Resampling.LANCZOS)
            else:
                x_rgb_im = im.convert("RGB").resize((ow, oh), Image.Resampling.LANCZOS)
            cond = pack_latents(encode_vae_flux2(self.vae, pil_to_neg1_1(x_rgb_im).to(self.device))).to(self.dtype)
            w_lat = lw

        n_out = lh * w_lat
        comb_ids = torch.cat(
            [
                prepare_ids(1, lh, w_lat, t_coord=0, device=self.device),
                prepare_ids(1, lh, w_lat, t_coord=10, device=self.device),
            ],
            dim=1,
        )
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        z = torch.randn((1, n_out, 128), generator=gen, dtype=torch.float32).to(self.device)

        if self.backbone_mode == "base5":
            sigmas = compute_base_sigmas(n_out, num_steps=5)
            cfg_scale = 4.0 if self.uncond_cache is not None else 1.0
            cfg_steps = {0, 1, 2} if cfg_scale > 1.0 else set()
            u_e = self.uncond_cache[0].to(self.device, dtype=self.dtype) if self.uncond_cache is not None else None
            u_i = self.uncond_cache[1].to(self.device) if self.uncond_cache is not None else None
            use_kv_s1 = False
        else:
            sigmas = compute_klein_4step_sigmas(n_out) + [0.0]
            cfg_scale = 1.0
            cfg_steps = set()
            u_e = u_i = None
            if p_e.shape[1] > 128:
                p_e = p_e[:, :128, :]
                p_i = p_i[:, :128, :] if p_i.ndim == 3 else p_i[:128, :]
            use_kv_s1 = bool(use_kv_cache)

        use_batched_cfg = u_e is not None and cfg_scale > 1.0 and len(cfg_steps) > 0
        if use_batched_cfg:
            pe_2 = torch.cat([p_e, u_e[:, : p_e.shape[1], :]], dim=0)
            u_i_s = u_i[:, : p_e.shape[1], :] if u_i.ndim == 3 else u_i[: p_e.shape[1], :]
            pi_2 = torch.cat([p_i, u_i_s], dim=0) if p_i.ndim == 3 else p_i
            ids_2 = comb_ids.expand(2, -1, -1) if comb_ids.ndim == 3 else comb_ids

        amp_ctx = (
            torch.amp.autocast(device_type=self.device.type, dtype=self.dtype)
            if self.device.type in ("cuda", "mps")
            else torch.no_grad()
        )
        kv_cache = None
        out_rope = None
        with amp_ctx:
            for i in range(len(sigmas) - 1):
                s_cur, s_nxt = sigmas[i], sigmas[i + 1]
                if use_batched_cfg and (i in cfg_steps):
                    inp = torch.cat([z.to(self.dtype), cond], dim=1)
                    ts2 = torch.tensor([s_cur, s_cur], device=self.device, dtype=self.dtype)
                    v2 = self.transformer(
                        hidden_states=inp.expand(2, -1, -1),
                        timestep=ts2,
                        guidance=None,
                        encoder_hidden_states=pe_2,
                        txt_ids=pi_2,
                        img_ids=ids_2,
                        return_dict=False,
                    )[0][:, :n_out].float()
                    v_pred = v2[1:2] + cfg_scale * (v2[0:1] - v2[1:2])
                elif use_kv_s1 and kv_cache is not None:
                    ts = torch.tensor([s_cur], device=self.device, dtype=self.dtype)
                    v_pred = flux2_forward_cached_static_kv(
                        self.transformer, z.to(self.dtype), ts, out_rope, kv_cache
                    ).float()
                elif use_kv_s1 and i == 1:
                    inp = torch.cat([z.to(self.dtype), cond], dim=1)
                    ts = torch.tensor([s_cur], device=self.device, dtype=self.dtype)
                    v_out, kv_cache, out_rope = flux2_forward_extract_static_kv(
                        self.transformer, inp, p_e, ts, comb_ids, p_i, n_out=n_out
                    )
                    v_pred = v_out.float()
                else:
                    inp = torch.cat([z.to(self.dtype), cond], dim=1)
                    ts = torch.tensor([s_cur], device=self.device, dtype=self.dtype)
                    v_pred = self.transformer(
                        hidden_states=inp,
                        timestep=ts,
                        guidance=None,
                        encoder_hidden_states=p_e,
                        txt_ids=p_i,
                        img_ids=comb_ids,
                        return_dict=False,
                    )[0][:, :n_out].float()
                z = z + (s_nxt - s_cur) * v_pred

        z4 = unpack_latents(z, lh, w_lat)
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

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()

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
