"""PyTorch FLUX.2 latent helpers and Static Token KV Cache (KV@s1) forward functions."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import Flux2Transformer2DModel
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers.transformer_flux2 import Flux2Modulation

DEFAULT_FLUX2_LORA_SUFFIXES: tuple[str, ...] = (
    ".attn.to_q",
    ".attn.to_k",
    ".attn.to_v",
    ".attn.to_out.0",
    ".attn.add_q_proj",
    ".attn.add_k_proj",
    ".attn.add_v_proj",
    ".attn.to_add_out",
    ".attn.to_qkv_mlp_proj",
    ".attn.to_out",
    ".ff.linear_in",
    ".ff.linear_out",
    ".ff_context.linear_in",
    ".ff_context.linear_out",
)


def pil_to_neg1_1(im: Image.Image) -> torch.Tensor:
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def neg1_1_to_pil(t: torch.Tensor) -> Image.Image:
    arr = ((t[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr, "RGB")


def patchify_latents(latents: torch.Tensor) -> torch.Tensor:
    b, c, h, w = latents.shape
    latents = latents.view(b, c, h // 2, 2, w // 2, 2)
    latents = latents.permute(0, 1, 3, 5, 2, 4)
    return latents.reshape(b, c * 4, h // 2, w // 2)


def unpatchify_latents(latents: torch.Tensor) -> torch.Tensor:
    b, c, h, w = latents.shape
    latents = latents.reshape(b, c // 4, 2, 2, h, w)
    latents = latents.permute(0, 1, 4, 2, 5, 3)
    return latents.reshape(b, c // 4, h * 2, w * 2)


def pack_latents(latents: torch.Tensor) -> torch.Tensor:
    b, c, h, w = latents.shape
    return latents.reshape(b, c, h * w).permute(0, 2, 1).contiguous()


def unpack_latents(tokens: torch.Tensor, h: int, w: int) -> torch.Tensor:
    b, _n, c = tokens.shape
    return tokens.permute(0, 2, 1).reshape(b, c, h, w).contiguous()


def prepare_ids(b: int, h: int, w: int, t_coord: int, device: torch.device) -> torch.Tensor:
    t = torch.tensor([t_coord], device=device, dtype=torch.long)
    ys = torch.arange(h, device=device, dtype=torch.long)
    xs = torch.arange(w, device=device, dtype=torch.long)
    l_axis = torch.arange(1, device=device, dtype=torch.long)
    ids = torch.cartesian_prod(t, ys, xs, l_axis)
    return ids.unsqueeze(0).expand(b, -1, -1).contiguous()


@torch.no_grad()
def encode_vae_flux2(vae, img_neg1_1: torch.Tensor) -> torch.Tensor:
    enc = vae.encode(img_neg1_1.to(device=vae.device, dtype=vae.dtype)).latent_dist.mode()
    lat = patchify_latents(enc)
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(lat.device, lat.dtype)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(lat.device, lat.dtype)
    return (lat - mean) / std


def decode_vae_flux2(vae, lat_bn: torch.Tensor) -> torch.Tensor:
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(lat_bn.device, lat_bn.dtype)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(lat_bn.device, lat_bn.dtype)
    lat = unpatchify_latents(lat_bn * std + mean)
    return vae.decode(lat).sample


def flux2_forward_extract_static_kv(
    tr: Flux2Transformer2DModel,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    img_ids: torch.Tensor,
    txt_ids: torch.Tensor,
    n_out: int,
) -> tuple[torch.Tensor, dict[str, list[tuple[torch.Tensor, torch.Tensor]]], tuple[torch.Tensor, torch.Tensor]]:
    """Standard full bidirectional Flux2 forward pass that caches static [txt, cond_img] K/V per block."""
    s_txt = encoder_hidden_states.shape[1]
    t_scaled = timestep.to(hidden_states.dtype) * 1000
    temb = tr.time_guidance_embed(t_scaled, None)
    mod_i = tr.double_stream_modulation_img(temb)
    mod_t = tr.double_stream_modulation_txt(temb)
    mod_s = tr.single_stream_modulation(temb)

    h = tr.x_embedder(hidden_states)
    c = tr.context_embedder(encoder_hidden_states)

    img_ids_2d = img_ids[0] if img_ids.ndim == 3 else img_ids
    txt_ids_2d = txt_ids[0] if txt_ids.ndim == 3 else txt_ids
    img_rope = tr.pos_embed(img_ids_2d)
    txt_rope = tr.pos_embed(txt_ids_2d)
    concat_rope = (
        torch.cat([txt_rope[0], img_rope[0]], dim=0),
        torch.cat([txt_rope[1], img_rope[1]], dim=0),
    )
    out_rope = (img_rope[0][:n_out], img_rope[1][:n_out])

    kv_double: list[tuple[torch.Tensor, torch.Tensor]] = []
    kv_single: list[tuple[torch.Tensor, torch.Tensor]] = []

    (shift_msa, scale_msa, gate_msa), (shift_mlp, scale_mlp, gate_mlp) = Flux2Modulation.split(mod_i, 2)
    (c_shift_msa, c_scale_msa, c_gate_msa), (c_shift_mlp, c_scale_mlp, c_gate_mlp) = Flux2Modulation.split(mod_t, 2)

    for blk in tr.transformer_blocks:
        attn = blk.attn
        hd = attn.head_dim
        norm_h = blk.norm1(h) * (1 + scale_msa) + shift_msa
        norm_c = blk.norm1_context(c) * (1 + c_scale_msa) + c_shift_msa

        q = attn.norm_q(attn.to_q(norm_h).unflatten(-1, (-1, hd)).transpose(1, 2))
        k = attn.norm_k(attn.to_k(norm_h).unflatten(-1, (-1, hd)).transpose(1, 2))
        v = attn.to_v(norm_h).unflatten(-1, (-1, hd)).transpose(1, 2)

        cq = attn.norm_added_q(attn.add_q_proj(norm_c).unflatten(-1, (-1, hd)).transpose(1, 2))
        ck = attn.norm_added_k(attn.add_k_proj(norm_c).unflatten(-1, (-1, hd)).transpose(1, 2))
        cv = attn.add_v_proj(norm_c).unflatten(-1, (-1, hd)).transpose(1, 2)

        q_all = apply_rotary_emb(torch.cat([cq, q], dim=2), concat_rope, sequence_dim=2)
        k_all = apply_rotary_emb(torch.cat([ck, k], dim=2), concat_rope, sequence_dim=2)
        v_all = torch.cat([cv, v], dim=2)

        k_st = torch.cat([k_all[:, :, :s_txt, :], k_all[:, :, s_txt + n_out :, :]], dim=2)
        v_st = torch.cat([v_all[:, :, :s_txt, :], v_all[:, :, s_txt + n_out :, :]], dim=2)
        kv_double.append((k_st, v_st))

        attn_all = F.scaled_dot_product_attention(q_all, k_all, v_all).transpose(1, 2).flatten(2, 3).to(q_all.dtype)
        ctx_attn = attn.to_add_out(attn_all[:, :s_txt])
        img_attn = attn.to_out[0](attn_all[:, s_txt:])

        h = h + gate_msa * img_attn
        h = h + gate_mlp * blk.ff(blk.norm2(h) * (1 + scale_mlp) + shift_mlp)
        c = c + c_gate_msa * ctx_attn
        c = c + c_gate_mlp * blk.ff_context(blk.norm2_context(c) * (1 + c_scale_mlp) + c_shift_mlp)

    h = torch.cat([c, h], dim=1)
    s_shift, s_scale, s_gate = Flux2Modulation.split(mod_s, 1)[0]

    for blk in tr.single_transformer_blocks:
        attn = blk.attn
        hd = attn.head_dim
        qkv_dim = 3 * attn.inner_dim
        norm_h = blk.norm(h) * (1 + s_scale) + s_shift
        proj = attn.to_qkv_mlp_proj(norm_h)
        qkv, mlp_in = proj[..., :qkv_dim], proj[..., qkv_dim:]
        q, k, v = qkv.chunk(3, dim=-1)
        q = apply_rotary_emb(attn.norm_q(q.unflatten(-1, (-1, hd)).transpose(1, 2)), concat_rope, sequence_dim=2)
        k = apply_rotary_emb(attn.norm_k(k.unflatten(-1, (-1, hd)).transpose(1, 2)), concat_rope, sequence_dim=2)
        v = v.unflatten(-1, (-1, hd)).transpose(1, 2)

        k_st = torch.cat([k[:, :, :s_txt, :], k[:, :, s_txt + n_out :, :]], dim=2)
        v_st = torch.cat([v[:, :, :s_txt, :], v[:, :, s_txt + n_out :, :]], dim=2)
        kv_single.append((k_st, v_st))

        attn_out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2, 3).to(q.dtype)
        mlp_out = attn.mlp_act_fn(mlp_in)
        h = h + s_gate * attn.to_out(torch.cat([attn_out, mlp_out], dim=-1))

    h_out = h[:, s_txt : s_txt + n_out, :]
    h_out = tr.norm_out(h_out, temb)
    return tr.proj_out(h_out), {"double": kv_double, "single": kv_single}, out_rope


def flux2_forward_cached_static_kv(
    tr: Flux2Transformer2DModel,
    z_out: torch.Tensor,
    timestep: torch.Tensor,
    out_rope: tuple[torch.Tensor, torch.Tensor],
    kv_cache: dict[str, list[tuple[torch.Tensor, torch.Tensor]]],
) -> torch.Tensor:
    """Fast cached step: ONLY runs noisy `z_out` tokens through all 25 layers using cached [txt, cond_img] K/V."""
    t_scaled = timestep.to(z_out.dtype) * 1000
    temb = tr.time_guidance_embed(t_scaled, None)
    mod_i = tr.double_stream_modulation_img(temb)
    mod_s = tr.single_stream_modulation(temb)

    h = tr.x_embedder(z_out)
    (shift_msa, scale_msa, gate_msa), (shift_mlp, scale_mlp, gate_mlp) = Flux2Modulation.split(mod_i, 2)

    for blk, (k_st, v_st) in zip(tr.transformer_blocks, kv_cache["double"]):
        attn = blk.attn
        hd = attn.head_dim
        norm_h = blk.norm1(h) * (1 + scale_msa) + shift_msa
        q = apply_rotary_emb(attn.norm_q(attn.to_q(norm_h).unflatten(-1, (-1, hd)).transpose(1, 2)), out_rope, sequence_dim=2)
        k = apply_rotary_emb(attn.norm_k(attn.to_k(norm_h).unflatten(-1, (-1, hd)).transpose(1, 2)), out_rope, sequence_dim=2)
        v = attn.to_v(norm_h).unflatten(-1, (-1, hd)).transpose(1, 2)

        k_full = torch.cat([k_st, k], dim=2)
        v_full = torch.cat([v_st, v], dim=2)
        attn_out = F.scaled_dot_product_attention(q, k_full, v_full).transpose(1, 2).flatten(2, 3).to(q.dtype)
        h = h + gate_msa * attn.to_out[0](attn_out)
        h = h + gate_mlp * blk.ff(blk.norm2(h) * (1 + scale_mlp) + shift_mlp)

    s_shift, s_scale, s_gate = Flux2Modulation.split(mod_s, 1)[0]
    for blk, (k_st, v_st) in zip(tr.single_transformer_blocks, kv_cache["single"]):
        attn = blk.attn
        hd = attn.head_dim
        qkv_dim = 3 * attn.inner_dim
        norm_h = blk.norm(h) * (1 + s_scale) + s_shift
        proj = attn.to_qkv_mlp_proj(norm_h)
        qkv, mlp_in = proj[..., :qkv_dim], proj[..., qkv_dim:]
        q, k, v = qkv.chunk(3, dim=-1)
        q = apply_rotary_emb(attn.norm_q(q.unflatten(-1, (-1, hd)).transpose(1, 2)), out_rope, sequence_dim=2)
        k = apply_rotary_emb(attn.norm_k(k.unflatten(-1, (-1, hd)).transpose(1, 2)), out_rope, sequence_dim=2)
        v = v.unflatten(-1, (-1, hd)).transpose(1, 2)

        k_full = torch.cat([k_st, k], dim=2)
        v_full = torch.cat([v_st, v], dim=2)
        attn_out = F.scaled_dot_product_attention(q, k_full, v_full).transpose(1, 2).flatten(2, 3).to(q.dtype)
        mlp_out = attn.mlp_act_fn(mlp_in)
        h = h + s_gate * attn.to_out(torch.cat([attn_out, mlp_out], dim=-1))

    h = tr.norm_out(h, temb)
    return tr.proj_out(h)
