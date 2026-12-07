"""Pure Apple Silicon MLX implementation of FLUX.2-klein-4B Transformer with 4-bit/8-bit quantization and KV@s1."""
from __future__ import annotations

import math
import pathlib
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors import safe_open


def _get_timestep_embedding(timesteps: mx.array, embedding_dim: int = 256, max_period: float = 10000.0) -> mx.array:
    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * mx.arange(0, half_dim, dtype=mx.float32) / float(half_dim)
    args = timesteps.astype(mx.float32)[:, None] * mx.exp(exponent)[None, :]
    return mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)


def compute_flux2_rope(
    ids: np.ndarray,
    axes_dim: tuple[int, ...] = (32, 32, 32, 32),
    theta: float = 2000.0,
) -> tuple[mx.array, mx.array]:
    if ids.ndim == 3:
        ids = ids[0]
    pos = ids.astype(np.float64)
    cos_list, sin_list = [], []
    for i, dim in enumerate(axes_dim):
        freqs = 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float64) / float(dim)))
        angles = pos[:, i : i + 1] * freqs[None, :]
        cos_list.append(np.repeat(np.cos(angles), 2, axis=-1))
        sin_list.append(np.repeat(np.sin(angles), 2, axis=-1))
    return (
        mx.array(np.concatenate(cos_list, axis=-1).astype(np.float32)),
        mx.array(np.concatenate(sin_list, axis=-1).astype(np.float32)),
    )


def apply_flux2_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    orig_dtype = x.dtype
    xf = x.astype(mx.float32)
    b, h, seq, d = xf.shape
    pairs = xf.reshape(b, h, seq, d // 2, 2)
    x_rot = mx.stack([-pairs[..., 1], pairs[..., 0]], axis=-1).reshape(b, h, seq, d)
    return (xf * c + x_rot * s).astype(orig_dtype)


def swiglu(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return nn.silu(x[..., :half]) * x[..., half:]


def layer_norm_no_affine(x: mx.array, eps: float = 1e-6) -> mx.array:
    return mx.fast.layer_norm(x, weight=None, bias=None, eps=eps)


class MLXLinearOrQuant(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.weight = mx.zeros((out_dim, in_dim), dtype=mx.bfloat16)
        self.scales: mx.array | None = None
        self.biases: mx.array | None = None
        self.bits: int = 16
        self.group_size: int = 64

    def set_weight(self, w_bf16: mx.array, bits: int = 16, group_size: int = 64) -> None:
        if bits in (4, 8) and (w_bf16.shape[1] % group_size == 0) and (w_bf16.shape[0] * w_bf16.shape[1] >= 262144):
            wq, sc, bi = mx.quantize(w_bf16, group_size=group_size, bits=bits)
            self.weight, self.scales, self.biases = wq, sc, bi
            self.bits, self.group_size = bits, group_size
        else:
            self.weight, self.scales, self.biases = w_bf16, None, None
            self.bits = 16

    def __call__(self, x: mx.array) -> mx.array:
        if self.bits in (4, 8):
            return mx.quantized_matmul(
                x, self.weight, scales=self.scales, biases=self.biases,
                transpose=True, group_size=self.group_size, bits=self.bits,
            )
        return x @ self.weight.T


class MLXFlux2DoubleBlock(nn.Module):
    def __init__(self, dim: int = 3072, num_heads: int = 24, head_dim: int = 128, mlp_ratio: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.eps = eps
        mlp_hidden = int(dim * mlp_ratio)

        self.to_q = MLXLinearOrQuant(dim, dim)
        self.to_k = MLXLinearOrQuant(dim, dim)
        self.to_v = MLXLinearOrQuant(dim, dim)
        self.to_out = MLXLinearOrQuant(dim, dim)
        self.norm_q_w = mx.ones((head_dim,), dtype=mx.bfloat16)
        self.norm_k_w = mx.ones((head_dim,), dtype=mx.bfloat16)

        self.add_q_proj = MLXLinearOrQuant(dim, dim)
        self.add_k_proj = MLXLinearOrQuant(dim, dim)
        self.add_v_proj = MLXLinearOrQuant(dim, dim)
        self.to_add_out = MLXLinearOrQuant(dim, dim)
        self.norm_added_q_w = mx.ones((head_dim,), dtype=mx.bfloat16)
        self.norm_added_k_w = mx.ones((head_dim,), dtype=mx.bfloat16)

        self.ff_in = MLXLinearOrQuant(dim, mlp_hidden * 2)
        self.ff_out = MLXLinearOrQuant(mlp_hidden, dim)
        self.ff_ctx_in = MLXLinearOrQuant(dim, mlp_hidden * 2)
        self.ff_ctx_out = MLXLinearOrQuant(mlp_hidden, dim)

    def __call__(self, hidden_states, encoder_hidden_states, mod_img, mod_txt, rope_cos, rope_sin, extract_n_out=None):
        b, s_img, d = hidden_states.shape
        s_txt = encoder_hidden_states.shape[1]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mx.split(mod_img[:, None, :], 6, axis=-1)
        c_shift_msa, c_scale_msa, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = mx.split(mod_txt[:, None, :], 6, axis=-1)

        norm_h = layer_norm_no_affine(hidden_states, self.eps) * (1.0 + scale_msa) + shift_msa
        norm_c = layer_norm_no_affine(encoder_hidden_states, self.eps) * (1.0 + c_scale_msa) + c_shift_msa

        q = mx.fast.rms_norm(self.to_q(norm_h).reshape(b, s_img, self.num_heads, self.head_dim).transpose(0, 2, 1, 3), self.norm_q_w, self.eps)
        k = mx.fast.rms_norm(self.to_k(norm_h).reshape(b, s_img, self.num_heads, self.head_dim).transpose(0, 2, 1, 3), self.norm_k_w, self.eps)
        v = self.to_v(norm_h).reshape(b, s_img, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        cq = mx.fast.rms_norm(self.add_q_proj(norm_c).reshape(b, s_txt, self.num_heads, self.head_dim).transpose(0, 2, 1, 3), self.norm_added_q_w, self.eps)
        ck = mx.fast.rms_norm(self.add_k_proj(norm_c).reshape(b, s_txt, self.num_heads, self.head_dim).transpose(0, 2, 1, 3), self.norm_added_k_w, self.eps)
        cv = self.add_v_proj(norm_c).reshape(b, s_txt, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        q_all = apply_flux2_rope(mx.concatenate([cq, q], axis=2), rope_cos, rope_sin)
        k_all = apply_flux2_rope(mx.concatenate([ck, k], axis=2), rope_cos, rope_sin)
        v_all = mx.concatenate([cv, v], axis=2)

        kv_static = None
        if extract_n_out is not None:
            kv_static = (
                mx.concatenate([k_all[:, :, :s_txt, :], k_all[:, :, s_txt + extract_n_out :, :]], axis=2),
                mx.concatenate([v_all[:, :, :s_txt, :], v_all[:, :, s_txt + extract_n_out :, :]], axis=2),
            )

        attn_all = mx.fast.scaled_dot_product_attention(q_all, k_all, v_all, scale=self.scale).transpose(0, 2, 1, 3).reshape(b, s_txt + s_img, d)
        hidden_states = hidden_states + gate_msa * self.to_out(attn_all[:, s_txt:, :])
        hidden_states = hidden_states + gate_mlp * self.ff_out(swiglu(self.ff_in(layer_norm_no_affine(hidden_states, self.eps) * (1.0 + scale_mlp) + shift_mlp)))
        encoder_hidden_states = encoder_hidden_states + c_gate_msa * self.to_add_out(attn_all[:, :s_txt, :])
        encoder_hidden_states = encoder_hidden_states + c_gate_mlp * self.ff_ctx_out(swiglu(self.ff_ctx_in(layer_norm_no_affine(encoder_hidden_states, self.eps) * (1.0 + c_scale_mlp) + c_shift_mlp)))
        if kv_static is not None:
            return encoder_hidden_states, hidden_states, kv_static
        return encoder_hidden_states, hidden_states

    def forward_cached(self, h_out, mod_img, rope_cos_out, rope_sin_out, kv_static):
        b, n_out, d = h_out.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mx.split(mod_img[:, None, :], 6, axis=-1)
        norm_h = layer_norm_no_affine(h_out, self.eps) * (1.0 + scale_msa) + shift_msa
        q = apply_flux2_rope(mx.fast.rms_norm(self.to_q(norm_h).reshape(b, n_out, self.num_heads, self.head_dim).transpose(0, 2, 1, 3), self.norm_q_w, self.eps), rope_cos_out, rope_sin_out)
        k = apply_flux2_rope(mx.fast.rms_norm(self.to_k(norm_h).reshape(b, n_out, self.num_heads, self.head_dim).transpose(0, 2, 1, 3), self.norm_k_w, self.eps), rope_cos_out, rope_sin_out)
        v = self.to_v(norm_h).reshape(b, n_out, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        k_st, v_st = kv_static
        attn_out = mx.fast.scaled_dot_product_attention(q, mx.concatenate([k_st, k], axis=2), mx.concatenate([v_st, v], axis=2), scale=self.scale)
        h_out = h_out + gate_msa * self.to_out(attn_out.transpose(0, 2, 1, 3).reshape(b, n_out, d))
        return h_out + gate_mlp * self.ff_out(swiglu(self.ff_in(layer_norm_no_affine(h_out, self.eps) * (1.0 + scale_mlp) + shift_mlp)))


class MLXFlux2SingleBlock(nn.Module):
    def __init__(self, dim: int = 3072, num_heads: int = 24, head_dim: int = 128, mlp_ratio: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.eps = eps
        self.mlp_hidden = int(dim * mlp_ratio)

        self.to_qkv_mlp_proj = MLXLinearOrQuant(dim, dim * 3 + self.mlp_hidden * 2)
        self.norm_q_w = mx.ones((head_dim,), dtype=mx.bfloat16)
        self.norm_k_w = mx.ones((head_dim,), dtype=mx.bfloat16)
        self.to_out = MLXLinearOrQuant(dim + self.mlp_hidden, dim)

    def __call__(self, hidden_states, mod_single, rope_cos, rope_sin, extract_span=None):
        b, seq, d = hidden_states.shape
        shift, scale, gate = mx.split(mod_single[:, None, :], 3, axis=-1)
        proj = self.to_qkv_mlp_proj(layer_norm_no_affine(hidden_states, self.eps) * (1.0 + scale) + shift)
        q, k, v = mx.split(proj[..., : 3 * d], 3, axis=-1)
        q = apply_flux2_rope(mx.fast.rms_norm(q.reshape(b, seq, self.num_heads, self.head_dim).transpose(0, 2, 1, 3), self.norm_q_w, self.eps), rope_cos, rope_sin)
        k = apply_flux2_rope(mx.fast.rms_norm(k.reshape(b, seq, self.num_heads, self.head_dim).transpose(0, 2, 1, 3), self.norm_k_w, self.eps), rope_cos, rope_sin)
        v = v.reshape(b, seq, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        kv_static = None
        if extract_span is not None:
            s_txt, n_out = extract_span
            kv_static = (
                mx.concatenate([k[:, :, :s_txt, :], k[:, :, s_txt + n_out :, :]], axis=2),
                mx.concatenate([v[:, :, :s_txt, :], v[:, :, s_txt + n_out :, :]], axis=2),
            )

        attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale).transpose(0, 2, 1, 3).reshape(b, seq, d)
        res = hidden_states + gate * self.to_out(mx.concatenate([attn_out, swiglu(proj[..., 3 * d :])], axis=-1))
        if kv_static is not None:
            return res, kv_static
        return res

    def forward_cached(self, h_out, mod_single, rope_cos_out, rope_sin_out, kv_static):
        b, n_out, d = h_out.shape
        shift, scale, gate = mx.split(mod_single[:, None, :], 3, axis=-1)
        proj = self.to_qkv_mlp_proj(layer_norm_no_affine(h_out, self.eps) * (1.0 + scale) + shift)
        q, k, v = mx.split(proj[..., : 3 * d], 3, axis=-1)
        q = apply_flux2_rope(mx.fast.rms_norm(q.reshape(b, n_out, self.num_heads, self.head_dim).transpose(0, 2, 1, 3), self.norm_q_w, self.eps), rope_cos_out, rope_sin_out)
        k = apply_flux2_rope(mx.fast.rms_norm(k.reshape(b, n_out, self.num_heads, self.head_dim).transpose(0, 2, 1, 3), self.norm_k_w, self.eps), rope_cos_out, rope_sin_out)
        v = v.reshape(b, n_out, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        k_st, v_st = kv_static
        attn_out = mx.fast.scaled_dot_product_attention(q, mx.concatenate([k_st, k], axis=2), mx.concatenate([v_st, v], axis=2), scale=self.scale).transpose(0, 2, 1, 3).reshape(b, n_out, d)
        return h_out + gate * self.to_out(mx.concatenate([attn_out, swiglu(proj[..., 3 * d :])], axis=-1))


class MLXFlux2KleinTransformer(nn.Module):
    def __init__(self, in_channels: int = 128, joint_attention_dim: int = 7680, num_layers: int = 5, num_single_layers: int = 20, num_heads: int = 24, head_dim: int = 128, mlp_ratio: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = num_heads * head_dim
        self.eps = eps
        self.time_lin1 = MLXLinearOrQuant(256, self.dim)
        self.time_lin2 = MLXLinearOrQuant(self.dim, self.dim)
        self.mod_img = MLXLinearOrQuant(self.dim, self.dim * 6)
        self.mod_txt = MLXLinearOrQuant(self.dim, self.dim * 6)
        self.mod_single = MLXLinearOrQuant(self.dim, self.dim * 3)
        self.x_embedder = MLXLinearOrQuant(in_channels, self.dim)
        self.context_embedder = MLXLinearOrQuant(joint_attention_dim, self.dim)
        self.double_blocks = [MLXFlux2DoubleBlock(self.dim, num_heads, head_dim, mlp_ratio, eps) for _ in range(num_layers)]
        self.single_blocks = [MLXFlux2SingleBlock(self.dim, num_heads, head_dim, mlp_ratio, eps) for _ in range(num_single_layers)]
        self.norm_out_lin = MLXLinearOrQuant(self.dim, self.dim * 2)
        self.proj_out = MLXLinearOrQuant(self.dim, in_channels)

    def __call__(self, hidden_states, encoder_hidden_states, timestep, rope_cos, rope_sin, extract_n_out=None):
        num_txt = encoder_hidden_states.shape[1]
        t_emb_in = _get_timestep_embedding(timestep * 1000.0, 256).astype(hidden_states.dtype)
        temb_silu = nn.silu(self.time_lin2(nn.silu(self.time_lin1(t_emb_in))))
        mod_i, mod_t, mod_s = self.mod_img(temb_silu), self.mod_txt(temb_silu), self.mod_single(temb_silu)
        h, c = self.x_embedder(hidden_states), self.context_embedder(encoder_hidden_states)

        kv_double, kv_single = [], []
        for blk in self.double_blocks:
            if extract_n_out is not None:
                c, h, kv_st = blk(h, c, mod_i, mod_t, rope_cos, rope_sin, extract_n_out=extract_n_out)
                kv_double.append(kv_st)
                mx.eval(c, h, kv_st)
            else:
                c, h = blk(h, c, mod_i, mod_t, rope_cos, rope_sin)

        h = mx.concatenate([c, h], axis=1)
        for idx, blk in enumerate(self.single_blocks):
            if extract_n_out is not None:
                h, kv_st = blk(h, mod_s, rope_cos, rope_sin, extract_span=(num_txt, extract_n_out))
                kv_single.append(kv_st)
                if (idx + 1) % 4 == 0:
                    mx.eval(h, kv_single[-4:])
            else:
                h = blk(h, mod_s, rope_cos, rope_sin)

        h = h[:, num_txt:, :]
        scale_out, shift_out = mx.split(self.norm_out_lin(temb_silu), 2, axis=-1)
        out = self.proj_out(layer_norm_no_affine(h, self.eps) * (1.0 + scale_out[:, None, :]) + shift_out[:, None, :])
        if extract_n_out is not None:
            return out, {"double": kv_double, "single": kv_single}
        return out

    def forward_cached(self, z_out, timestep, rope_cos_out, rope_sin_out, kv_cache):
        t_emb_in = _get_timestep_embedding(timestep * 1000.0, 256).astype(z_out.dtype)
        temb_silu = nn.silu(self.time_lin2(nn.silu(self.time_lin1(t_emb_in))))
        mod_i, mod_s = self.mod_img(temb_silu), self.mod_single(temb_silu)
        h = self.x_embedder(z_out)
        for blk, kv_st in zip(self.double_blocks, kv_cache["double"]):
            h = blk.forward_cached(h, mod_i, rope_cos_out, rope_sin_out, kv_st)
        for blk, kv_st in zip(self.single_blocks, kv_cache["single"]):
            h = blk.forward_cached(h, mod_s, rope_cos_out, rope_sin_out, kv_st)
        scale_out, shift_out = mx.split(self.norm_out_lin(temb_silu), 2, axis=-1)
        return self.proj_out(layer_norm_no_affine(h, self.eps) * (1.0 + scale_out[:, None, :]) + shift_out[:, None, :])

    def _iter_linear_slots(self):
        yield "time_lin1", self.time_lin1
        yield "time_lin2", self.time_lin2
        yield "mod_img", self.mod_img
        yield "mod_txt", self.mod_txt
        yield "mod_single", self.mod_single
        yield "x_embedder", self.x_embedder
        yield "context_embedder", self.context_embedder
        yield "norm_out_lin", self.norm_out_lin
        yield "proj_out", self.proj_out
        for i, b in enumerate(self.double_blocks):
            for nm in ("to_q", "to_k", "to_v", "to_out", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out", "ff_in", "ff_out", "ff_ctx_in", "ff_ctx_out"):
                yield f"double.{i}.{nm}", getattr(b, nm)
        for i, b in enumerate(self.single_blocks):
            yield f"single.{i}.to_qkv_mlp_proj", b.to_qkv_mlp_proj
            yield f"single.{i}.to_out", b.to_out

    def save_quantized(self, path: str | pathlib.Path, bits: int = 4, group_size: int = 64) -> None:
        """Save pre-quantized MLX weights (~2.18 GB for 4-bit) for instant <1s startup on Apple Silicon."""
        tensors: dict[str, mx.array] = {}
        for name, lin in self._iter_linear_slots():
            tensors[f"{name}.weight"] = lin.weight
            if lin.scales is not None and lin.biases is not None:
                tensors[f"{name}.scales"] = lin.scales
                tensors[f"{name}.biases"] = lin.biases
        for i, b in enumerate(self.double_blocks):
            for nm in ("norm_q_w", "norm_k_w", "norm_added_q_w", "norm_added_k_w"):
                tensors[f"double.{i}.{nm}"] = getattr(b, nm)
        for i, b in enumerate(self.single_blocks):
            tensors[f"single.{i}.norm_q_w"] = b.norm_q_w
            tensors[f"single.{i}.norm_k_w"] = b.norm_k_w
        mx.save_safetensors(str(path), tensors, metadata={"bits": str(bits), "group_size": str(group_size)})

    @classmethod
    def load_quantized(cls, path: str | pathlib.Path, bits: int = 4, group_size: int = 64) -> "MLXFlux2KleinTransformer":
        model = cls()
        loaded = mx.load(str(path))
        for name, lin in model._iter_linear_slots():
            lin.weight = loaded[f"{name}.weight"]
            if f"{name}.scales" in loaded:
                lin.scales = loaded[f"{name}.scales"]
                lin.biases = loaded[f"{name}.biases"]
                lin.bits = bits
                lin.group_size = group_size
            else:
                lin.scales = lin.biases = None
                lin.bits = 16
        for i, b in enumerate(model.double_blocks):
            for nm in ("norm_q_w", "norm_k_w", "norm_added_q_w", "norm_added_k_w"):
                setattr(b, nm, loaded[f"double.{i}.{nm}"])
        for i, b in enumerate(model.single_blocks):
            b.norm_q_w = loaded[f"single.{i}.norm_q_w"]
            b.norm_k_w = loaded[f"single.{i}.norm_k_w"]
        mx.eval(model.parameters())
        return model

    @classmethod
    def load_from_diffusers_streaming(
        cls,
        transformer_safetensors: str | pathlib.Path,
        lora_safetensors: str | pathlib.Path | None = None,
        lora_scale: float = 1.15,
        bits: int = 4,
        group_size: int = 64,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> "MLXFlux2KleinTransformer":
        import torch

        model = cls()
        lora_sd: dict[str, Any] = {}
        if lora_safetensors is not None:
            with safe_open(str(lora_safetensors), framework="pt", device="cpu") as lf:
                for k in lf.keys():
                    nk = k[len("transformer.") :] if k.startswith("transformer.") else k
                    lora_sd[nk] = lf.get_tensor(k)

        def _get_w(f, key: str) -> mx.array:
            w_pt = f.get_tensor(key)
            if lora_sd and key.endswith(".weight"):
                prefix = key[:-7]
                ka, kb = f"{prefix}.lora_A.weight", f"{prefix}.lora_B.weight"
                if ka in lora_sd and kb in lora_sd:
                    w_pt = (w_pt.float() + float(lora_scale) * (lora_sd[kb].float() @ lora_sd[ka].float())).to(torch.bfloat16)
            w_mx = mx.array(w_pt.contiguous().view(torch.uint16).numpy()).view(mx.bfloat16)
            return w_mx if dtype == mx.bfloat16 else w_mx.astype(dtype)

        with safe_open(str(transformer_safetensors), framework="pt", device="cpu") as f:
            model.time_lin1.set_weight(_get_w(f, "time_guidance_embed.timestep_embedder.linear_1.weight"), bits, group_size)
            model.time_lin2.set_weight(_get_w(f, "time_guidance_embed.timestep_embedder.linear_2.weight"), bits, group_size)
            model.mod_img.set_weight(_get_w(f, "double_stream_modulation_img.linear.weight"), bits, group_size)
            model.mod_txt.set_weight(_get_w(f, "double_stream_modulation_txt.linear.weight"), bits, group_size)
            model.mod_single.set_weight(_get_w(f, "single_stream_modulation.linear.weight"), bits, group_size)
            model.x_embedder.set_weight(_get_w(f, "x_embedder.weight"), bits, group_size)
            model.context_embedder.set_weight(_get_w(f, "context_embedder.weight"), bits, group_size)
            model.norm_out_lin.set_weight(_get_w(f, "norm_out.linear.weight"), bits, group_size)
            model.proj_out.set_weight(_get_w(f, "proj_out.weight"), bits, group_size)

            for i, blk in enumerate(model.double_blocks):
                p = f"transformer_blocks.{i}"
                blk.to_q.set_weight(_get_w(f, f"{p}.attn.to_q.weight"), bits, group_size)
                blk.to_k.set_weight(_get_w(f, f"{p}.attn.to_k.weight"), bits, group_size)
                blk.to_v.set_weight(_get_w(f, f"{p}.attn.to_v.weight"), bits, group_size)
                blk.to_out.set_weight(_get_w(f, f"{p}.attn.to_out.0.weight"), bits, group_size)
                blk.norm_q_w = _get_w(f, f"{p}.attn.norm_q.weight")
                blk.norm_k_w = _get_w(f, f"{p}.attn.norm_k.weight")
                blk.add_q_proj.set_weight(_get_w(f, f"{p}.attn.add_q_proj.weight"), bits, group_size)
                blk.add_k_proj.set_weight(_get_w(f, f"{p}.attn.add_k_proj.weight"), bits, group_size)
                blk.add_v_proj.set_weight(_get_w(f, f"{p}.attn.add_v_proj.weight"), bits, group_size)
                blk.to_add_out.set_weight(_get_w(f, f"{p}.attn.to_add_out.weight"), bits, group_size)
                blk.norm_added_q_w = _get_w(f, f"{p}.attn.norm_added_q.weight")
                blk.norm_added_k_w = _get_w(f, f"{p}.attn.norm_added_k.weight")
                blk.ff_in.set_weight(_get_w(f, f"{p}.ff.linear_in.weight"), bits, group_size)
                blk.ff_out.set_weight(_get_w(f, f"{p}.ff.linear_out.weight"), bits, group_size)
                blk.ff_ctx_in.set_weight(_get_w(f, f"{p}.ff_context.linear_in.weight"), bits, group_size)
                blk.ff_ctx_out.set_weight(_get_w(f, f"{p}.ff_context.linear_out.weight"), bits, group_size)
                mx.eval(blk.parameters())

            for i, blk in enumerate(model.single_blocks):
                p = f"single_transformer_blocks.{i}"
                blk.to_qkv_mlp_proj.set_weight(_get_w(f, f"{p}.attn.to_qkv_mlp_proj.weight"), bits, group_size)
                blk.norm_q_w = _get_w(f, f"{p}.attn.norm_q.weight")
                blk.norm_k_w = _get_w(f, f"{p}.attn.norm_k.weight")
                blk.to_out.set_weight(_get_w(f, f"{p}.attn.to_out.weight"), bits, group_size)
                mx.eval(blk.parameters())

        mx.eval(model.parameters())
        return model
