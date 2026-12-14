from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from time_rcd._core.ts_encoder_bi_bias import RMSNorm, RotaryEmbedding
from .blindspot import CausalRoPEBlock


class ClassificationSideBranch(nn.Module):
    """Capacity-matched (~6.38M) full-bidirectional classification-only side branch (P2-cls ablation).

    Reuses the exact same Pre-RMSNorm RoPE Transformer block as BlindSpotCounterfactualBranch
    with full bidirectional self-attention (no blind-spot restriction) and a point-level binary
    classification head trained purely with cross-entropy loss L_c.
    """

    def __init__(
        self,
        patch_size: int = 16,
        d_model: int = 256,
        num_layers: int = 8,
        num_heads: int = 4,
        ff_mult: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.patch_size = int(patch_size)
        self.d_model = int(d_model)
        self.head_dim = self.d_model // int(num_heads)
        self.embed = nn.Linear(self.patch_size, self.d_model)
        self.rope = RotaryEmbedding(self.head_dim)
        self.blocks = nn.ModuleList([
            CausalRoPEBlock(self.d_model, int(num_heads), self.d_model * int(ff_mult), dropout=dropout)
            for _ in range(int(num_layers))
        ])
        self.final_norm = RMSNorm(self.d_model)
        self.head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.d_model, self.patch_size * 2),
        )

    @staticmethod
    def _build_bidirectional_mask(patch_valid: torch.Tensor) -> torch.Tensor:
        # patch_valid: (B, N) bool -> valid queries attend to all valid keys; invalid rows attend only to self.
        b, n = patch_valid.shape
        device = patch_valid.device
        eye = torch.eye(n, dtype=torch.bool, device=device).unsqueeze(0)
        key_valid = patch_valid.unsqueeze(1).expand(b, n, n)
        mask = torch.where(patch_valid.unsqueeze(-1), key_valid, eye.expand(b, n, n))
        return mask.unsqueeze(1)  # (B, 1, N, N)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, C) or (B, T) normalized observed sequence
            valid: (B, T) bool mask (True = valid time step, False = padding)
        Returns:
            logits: (B, T, 2) point-level binary anomaly logits (averaged over channels if C > 1)
        """
        if x.ndim == 2:
            x = x.unsqueeze(-1)
        if x.ndim != 3 or valid.ndim != 2 or valid.shape != x.shape[:2]:
            raise ValueError(f"Expected x=(B,T,C) and valid=(B,T), got {tuple(x.shape)} and {tuple(valid.shape)}")

        b, seq_len, c = x.shape
        valid_bool = valid.bool()
        x_clean = x.masked_fill(~valid_bool.unsqueeze(-1), 0.0)

        p = self.patch_size
        padded_len = math.ceil(seq_len / p) * p
        if padded_len > seq_len:
            pad_amt = padded_len - seq_len
            x_clean = F.pad(x_clean, (0, 0, 0, pad_amt), value=0.0)
            valid_pad = F.pad(valid_bool, (0, pad_amt), value=False)
        else:
            valid_pad = valid_bool

        num_patches = padded_len // p
        patches = x_clean.view(b, num_patches, p, c).permute(0, 3, 1, 2).contiguous().view(b * c, num_patches, p)
        patch_valid = valid_pad.view(b, num_patches, p).any(dim=-1)
        patch_valid_bc = patch_valid.unsqueeze(1).expand(b, c, num_patches).reshape(b * c, num_patches)

        h = self.embed(patches) * patch_valid_bc.unsqueeze(-1).to(patches.dtype)
        freqs = self.rope(num_patches).to(device=patches.device, dtype=patches.dtype)
        attn_mask = self._build_bidirectional_mask(patch_valid_bc)
        for block in self.blocks:
            h = block(h, freqs, attn_mask, patch_valid_bc)
        h = self.final_norm(h) * patch_valid_bc.unsqueeze(-1).to(patches.dtype)

        raw = self.head(h)  # (BC, N, P*2)
        logits = raw.view(b, c, num_patches, p, 2).permute(0, 2, 3, 1, 4).contiguous()
        logits = logits.view(b, padded_len, c, 2)[:, :seq_len, :, :].mean(dim=-2)  # (B, T, 2)
        return logits


def compute_side_cls_loss(logits: torch.Tensor, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor | int]:
    valid = batch["valid"].bool()
    y = batch["y"].long()
    denom = int(valid.sum().item())
    if denom == 0:
        loss = logits.sum() * 0.0
    else:
        loss = F.cross_entropy(logits[valid], y[valid])
    return {"total": loss, "denominator": denom}
