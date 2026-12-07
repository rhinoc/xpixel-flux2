"""Direct 1x Native Pixel-Art Proxy Decoder for FLUX.2 AutoencoderKLFlux2 latents (~4.5M params)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalContextGate(nn.Module):
    """Global mean+std FiLM gate to invert AutoencoderKLFlux2's GroupNorm + mid_block self-attention."""

    def __init__(self, ch: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(32, ch // reduction)
        self.mlp = nn.Sequential(
            nn.Linear(ch * 2, mid),
            nn.SiLU(),
            nn.Linear(mid, ch * 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(2, 3))
        std = torch.sqrt(x.var(dim=(2, 3), unbiased=False).clamp(min=1e-5))
        gamma, beta = self.mlp(torch.cat([mean, std], dim=1)).chunk(2, dim=1)
        return x * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]


class PixelResBlock(nn.Module):
    def __init__(self, ch: int, groups: int = 16, cond_dim: int = 64) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, ch)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, padding_mode="replicate")
        self.norm2 = nn.GroupNorm(groups, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, padding_mode="replicate")
        self.global_gate = GlobalContextGate(ch, reduction=4)
        self.film = nn.Linear(cond_dim, ch * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        gamma, beta = self.film(c).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = self.global_gate(h)
        h = self.conv2(F.silu(h))
        return x + h


class Flux2PixelDecoder(nn.Module):
    """Direct 1x native pixel-art decoder from AutoencoderKLFlux2 latents (~4.5M params, ~1.2ms on 3090)."""

    def __init__(
        self,
        in_ch: int = 32,
        hidden_ch: int = 160,
        n_blocks: int = 6,
        cond_dim: int = 64,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.hidden_ch = hidden_ch
        self.n_blocks = n_blocks
        self.cond_dim = cond_dim

        self.rgb_in = nn.Conv2d(in_ch, hidden_ch, 3, padding=1, padding_mode="replicate")
        self.alp_in = nn.Conv2d(in_ch, hidden_ch // 2, 3, padding=1, padding_mode="replicate")
        self.fuse_sbs = nn.Conv2d(hidden_ch + hidden_ch // 2, hidden_ch, 1)
        nn.init.zeros_(self.fuse_sbs.weight)
        with torch.no_grad():
            for i in range(hidden_ch):
                self.fuse_sbs.weight[i, i, 0, 0] = 1.0
        nn.init.zeros_(self.fuse_sbs.bias)

        self.scale_emb = nn.Embedding(2, cond_dim)
        self.sbs_emb = nn.Embedding(2, cond_dim)
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

        self.blocks = nn.ModuleList([PixelResBlock(hidden_ch, 16, cond_dim) for _ in range(n_blocks)])
        self.down_16x = nn.Conv2d(hidden_ch, hidden_ch, kernel_size=2, stride=2, padding=0)
        self.blocks_16x = nn.ModuleList([PixelResBlock(hidden_ch, 16, cond_dim) for _ in range(2)])

        self.norm_out = nn.GroupNorm(16, hidden_ch)
        self.rgb_head = nn.Sequential(
            nn.Conv2d(hidden_ch, hidden_ch // 2, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(hidden_ch // 2, 3, 1),
        )
        self.alp_head = nn.Sequential(
            nn.Conv2d(hidden_ch, hidden_ch // 2, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(hidden_ch // 2, 1, 1),
        )

    @staticmethod
    def prep_latent(z_bn: torch.Tensor, vae_bn: nn.BatchNorm2d, eps: float = 1e-4) -> torch.Tensor:
        mean = vae_bn.running_mean.view(1, -1, 1, 1).to(device=z_bn.device, dtype=z_bn.dtype)
        std = torch.sqrt(vae_bn.running_var.view(1, -1, 1, 1).to(device=z_bn.device, dtype=z_bn.dtype) + eps)
        z_raw_128 = z_bn * std + mean
        b, c, h, w = z_raw_128.shape
        z_32 = z_raw_128.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)
        return z_32 / 1.78

    def forward(
        self,
        z_rgb_32: torch.Tensor,
        scale: int = 8,
        z_alp_32: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        b, dev = z_rgb_32.shape[0], z_rgb_32.device
        is_16x = scale == 16
        is_sbs = z_alp_32 is not None

        c = self.cond_mlp(
            self.scale_emb(torch.full((b,), 1 if is_16x else 0, device=dev, dtype=torch.long))
            + self.sbs_emb(torch.full((b,), 1 if is_sbs else 0, device=dev, dtype=torch.long))
        )
        h = self.rgb_in(z_rgb_32)
        if is_sbs:
            h = self.fuse_sbs(torch.cat([h, self.alp_in(z_alp_32)], dim=1))
        for blk in self.blocks:
            h = blk(h, c)
        if is_16x:
            h = self.down_16x(h)
            for blk in self.blocks_16x:
                h = blk(h, c)
        h = F.silu(self.norm_out(h))
        rgb_neg1_1 = self.rgb_head(h)
        alp_logits = self.alp_head(h) if is_sbs else None
        return rgb_neg1_1, alp_logits


def save_pixel_decoder(model: Flux2PixelDecoder, path: str, meta: dict | None = None) -> None:
    payload = {
        "config": {
            "in_ch": model.in_ch,
            "hidden_ch": model.hidden_ch,
            "n_blocks": model.n_blocks,
            "cond_dim": model.cond_dim,
        },
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": meta or {},
    }
    torch.save(payload, path)


def load_pixel_decoder(path: str, device: torch.device | str = "cpu") -> tuple[Flux2PixelDecoder, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = Flux2PixelDecoder(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device), ckpt.get("meta", {})
