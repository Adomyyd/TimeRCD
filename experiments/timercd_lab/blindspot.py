from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from time_rcd._core.ts_encoder_bi_bias import RMSNorm, RotaryEmbedding
from .losses import NORMAL_REFERENCE_CONFLICT_ATOL, normal_reference_conflict_mask


def _apply_rope(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to (B, H, N, D_h)."""
    # freqs: (N, D_h // 2)
    b, h, n, dh = x.shape
    x_pair = x.view(b, h, n, dh // 2, 2)
    cos = freqs.cos().view(1, 1, n, dh // 2)
    sin = freqs.sin().view(1, 1, n, dh // 2)
    out0 = x_pair[..., 0] * cos - x_pair[..., 1] * sin
    out1 = x_pair[..., 0] * sin + x_pair[..., 1] * cos
    return torch.stack((out0, out1), dim=-1).view(b, h, n, dh)


class CausalRoPEBlock(nn.Module):
    """Pre-RMSNorm causal Transformer block using PyTorch SDPA."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
        head_dim = d_model // num_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim={head_dim} must be even for RoPE")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dropout = float(dropout)

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop1 = nn.Dropout(self.dropout)

        self.norm2 = RMSNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)
        self.drop2 = nn.Dropout(self.dropout)

    def forward(
        self,
        x: torch.Tensor,
        freqs: torch.Tensor,
        attn_mask: torch.Tensor,
        patch_valid: torch.Tensor,
    ) -> torch.Tensor:
        # x: (B, N, D), freqs: (N, head_dim // 2), attn_mask: (B, 1, N, N) bool, patch_valid: (B, N) bool
        b, n, d = x.shape
        h_in = self.norm1(x)
        qkv = self.qkv(h_in).view(b, n, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, N, Dh)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        q = _apply_rope(q, freqs)
        k = _apply_rope(k, freqs)

        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, n, d)
        x = x + self.drop1(self.out_proj(attn_out))

        ff_out = self.ff2(self.drop2(F.gelu(self.ff1(self.norm2(x)))))
        x = x + self.drop2(ff_out)
        # Keep invalid padded positions strictly zeroed so no noise or gradient leaks.
        return x * patch_valid.unsqueeze(-1).to(x.dtype)


class CausalPatchEncoder(nn.Module):
    """Strictly causal 1D patch Transformer encoder: S[q] depends ONLY on valid patches k <= q."""

    def __init__(
        self,
        patch_size: int = 16,
        d_model: int = 256,
        num_layers: int = 3,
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

    @staticmethod
    def _build_causal_mask(patch_valid: torch.Tensor) -> torch.Tensor:
        # patch_valid: (B, N) bool
        b, n = patch_valid.shape
        device = patch_valid.device
        tril = torch.ones((n, n), dtype=torch.bool, device=device).tril()  # k <= q
        eye = torch.eye(n, dtype=torch.bool, device=device)
        # Valid keys k <= q, PLUS self-diagonal on invalid rows so softmax never sees an all-False row.
        # Because invalid keys have patch_valid[b, k] == False, no valid row ever attends to them.
        key_valid = patch_valid.unsqueeze(1)  # (B, 1, N)
        mask = tril.unsqueeze(0) & key_valid  # (B, N, N)
        mask = mask | (eye.unsqueeze(0) & (~patch_valid).unsqueeze(-1))
        return mask.unsqueeze(1)  # (B, 1, N, N)

    def forward(self, patches: torch.Tensor, patch_valid: torch.Tensor) -> torch.Tensor:
        # patches: (B, N, P), patch_valid: (B, N) bool
        b, n, _ = patches.shape
        x = self.embed(patches) * patch_valid.unsqueeze(-1).to(patches.dtype)
        freqs = self.rope(n).to(device=patches.device, dtype=patches.dtype)
        attn_mask = self._build_causal_mask(patch_valid)
        for block in self.blocks:
            x = block(x, freqs, attn_mask, patch_valid)
        x = self.final_norm(x) * patch_valid.unsqueeze(-1).to(patches.dtype)
        return x


class SingleLayerBlindCrossFusion(nn.Module):
    """Strictly 1-layer zero-leakage cross-attention from boundary query to left/right causal states.

    NEVER stack two of these layers; a single layer preserves zero leakage because:
      - query[q] depends only on {0..q-1-r} U {q+1+r..N-1}
      - left keys/values S_fwd[k] for k <= q-1-r depend only on {0..q-1-r}
      - right keys/values S_bwd[k] for k >= q+1+r depend only on {q+1+r..N-1}
    """

    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.dropout = float(dropout)
        self.q_in = nn.Linear(2 * self.d_model + 2, self.d_model)
        self.norm_q = RMSNorm(self.d_model)
        self.norm_kv = RMSNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim)

    def forward(
        self,
        g_ctx: torch.Tensor,
        s_fwd: torch.Tensor,
        s_bwd: torch.Tensor,
        patch_valid: torch.Tensor,
        radius: int,
    ) -> torch.Tensor:
        # g_ctx: (B, N, 2D+2), s_fwd/s_bwd: (B, N, D), patch_valid: (B, N)
        b, n, _ = s_fwd.shape
        device = s_fwd.device
        q_base = self.q_in(g_ctx)
        q = self.q_proj(self.norm_q(q_base)).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

        freqs = self.rope(n).to(device=device, dtype=s_fwd.dtype)
        q = _apply_rope(q, freqs)

        kv_src = torch.cat([s_fwd, s_bwd], dim=1)  # (B, 2N, D)
        kv_norm = self.norm_kv(kv_src)
        k_all = self.k_proj(kv_norm).view(b, 2 * n, self.num_heads, self.head_dim).transpose(1, 2)
        v_all = self.v_proj(kv_norm).view(b, 2 * n, self.num_heads, self.head_dim).transpose(1, 2)

        k_fwd = _apply_rope(k_all[:, :, :n, :], freqs)
        k_bwd = _apply_rope(k_all[:, :, n:, :], freqs)
        k_cat = torch.cat([k_fwd, k_bwd], dim=2)  # (B, H, 2N, Dh)

        idx = torch.arange(n, device=device)
        left_ok = (idx[None, :] <= (idx[:, None] - 1 - radius)) & patch_valid[:, None, :]   # (B, N, N)
        right_ok = (idx[None, :] >= (idx[:, None] + 1 + radius)) & patch_valid[:, None, :] # (B, N, N)
        mask = torch.cat([left_ok, right_ok], dim=-1)  # (B, N, 2N)

        # Handle rows with zero available context (e.g. ultra-short sequences N <= 2r + 1)
        has_any = mask.any(dim=-1, keepdim=True)  # (B, N, 1)
        safe_mask = mask.clone()
        # Temporarily allow key 0 on completely empty rows, then zero out attn output via has_any!
        empty_rows = ~has_any.squeeze(-1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True

        attn_out = F.scaled_dot_product_attention(
            q, k_cat, v_all,
            attn_mask=safe_mask.unsqueeze(1),
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, n, self.d_model)
        attn_out = attn_out * has_any.to(attn_out.dtype)
        return q_base + self.out_proj(attn_out)


class BlindSpotCounterfactualBranch(nn.Module):
    """Single-pass 1D shifted causal/anti-causal blind-spot counterfactual normal estimator.

    Guarantees strict J-invariance at patch granularity:
      d(mu_hat^(r)[patch q]) / d(X[patch q-r .. q+r]) == 0 identically.
    """

    def __init__(
        self,
        patch_size: int = 16,
        d_model: int = 256,
        num_layers: int = 3,
        num_heads: int = 4,
        ff_mult: int = 4,
        dropout: float = 0.1,
        radii: Sequence[int] = (0,),
        share_direction_weights: bool = True,
        heteroscedastic: bool = False,
        top_cross_fusion: bool = False,
        var_min: float = 1e-3,
        var_max: float = 1e2,
    ):
        super().__init__()
        self.patch_size = int(patch_size)
        self.d_model = int(d_model)
        self.radii = tuple(int(r) for r in radii)
        if not self.radii or any(r < 0 for r in self.radii):
            raise ValueError(f"radii must be non-empty non-negative ints, got {self.radii}")
        self.share_direction_weights = bool(share_direction_weights)
        self.heteroscedastic = bool(heteroscedastic)
        self.top_cross_fusion = bool(top_cross_fusion)
        self.var_min = float(var_min)
        self.var_max = float(var_max)

        self.fwd_encoder = CausalPatchEncoder(
            patch_size=self.patch_size,
            d_model=self.d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            ff_mult=ff_mult,
            dropout=dropout,
        )
        if self.share_direction_weights:
            self.bwd_encoder = None
        else:
            self.bwd_encoder = CausalPatchEncoder(
                patch_size=self.patch_size,
                d_model=self.d_model,
                num_layers=num_layers,
                num_heads=num_heads,
                ff_mult=ff_mult,
                dropout=dropout,
            )

        self.e_left = nn.Parameter(torch.zeros(1, 1, self.d_model))
        self.e_right = nn.Parameter(torch.zeros(1, 1, self.d_model))

        out_channels = self.patch_size * (2 if self.heteroscedastic else 1)
        self.cross_fusions = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        head_in = self.d_model if self.top_cross_fusion else (2 * self.d_model + 2)
        hidden = self.d_model * 2
        for r in self.radii:
            key = f"r{r}"
            if self.top_cross_fusion:
                self.cross_fusions[key] = SingleLayerBlindCrossFusion(
                    d_model=self.d_model, num_heads=num_heads, dropout=dropout
                )
            self.heads[key] = nn.Sequential(
                nn.Linear(head_in, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, out_channels),
            )

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.e_left, std=0.02)
        nn.init.normal_(self.e_right, std=0.02)
        for module in self.heads.values():
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_normal_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def _encode_both_directions(
        self, patches: torch.Tensor, patch_valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # patches: (BC, N, P), patch_valid: (BC, N) bool
        # CRITICAL: When sharing weights across directions, flip BOTH patch axis (dim=1)
        # AND intra-patch time axis (dim=2) so local waveform continuity is preserved!
        patches_bwd = patches.flip(dims=[1, 2])
        valid_bwd = patch_valid.flip(dims=[1])

        if self.share_direction_weights:
            cat_patches = torch.cat([patches, patches_bwd], dim=0)
            cat_valid = torch.cat([patch_valid, valid_bwd], dim=0)
            cat_out = self.fwd_encoder(cat_patches, cat_valid)
            s_fwd, s_bwd_rev = cat_out.chunk(2, dim=0)
        else:
            s_fwd = self.fwd_encoder(patches, patch_valid)
            s_bwd_rev = self.bwd_encoder(patches_bwd, valid_bwd)

        s_bwd = s_bwd_rev.flip(dims=[1])
        return s_fwd, s_bwd

    def _shift_context(
        self,
        s_fwd: torch.Tensor,
        s_bwd: torch.Tensor,
        patch_valid: torch.Tensor,
        radius: int,
    ) -> torch.Tensor:
        # s_fwd, s_bwd: (BC, N, D), patch_valid: (BC, N) bool
        bc, n, d = s_fwd.shape
        shift = 1 + radius
        device = s_fwd.device
        dtype = s_fwd.dtype

        # Left context: s_fwd[:, q - shift] if q >= shift and patch_valid[:, q - shift]
        g_left = self.e_left.expand(bc, n, d).to(dtype).clone()
        a_left = torch.zeros((bc, n, 1), device=device, dtype=dtype)
        if shift < n:
            src_valid = patch_valid[:, : n - shift]  # (BC, N - shift)
            src_feat = s_fwd[:, : n - shift, :]
            g_left[:, shift:, :] = torch.where(
                src_valid.unsqueeze(-1), src_feat, self.e_left.expand(bc, n - shift, d).to(dtype)
            )
            a_left[:, shift:, 0] = src_valid.to(dtype)

        # Right context: s_bwd[:, q + shift] if q + shift < N and patch_valid[:, q + shift]
        g_right = self.e_right.expand(bc, n, d).to(dtype).clone()
        a_right = torch.zeros((bc, n, 1), device=device, dtype=dtype)
        if shift < n:
            src_valid = patch_valid[:, shift:]  # (BC, N - shift)
            src_feat = s_bwd[:, shift:, :]
            g_right[:, : n - shift, :] = torch.where(
                src_valid.unsqueeze(-1), src_feat, self.e_right.expand(bc, n - shift, d).to(dtype)
            )
            a_right[:, : n - shift, 0] = src_valid.to(dtype)

        return torch.cat([g_left, g_right, a_left, a_right], dim=-1)  # (BC, N, 2D+2)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> dict[str, dict[int, torch.Tensor]]:
        """
        Args:
            x: (B, T, C) or (B, T) normalized observed sequence
            valid: (B, T) bool mask (True = valid time step, False = padding)
        Returns:
            dict with:
              'mu': {r: Tensor(B, T, C)}
              'var': {r: Tensor(B, T, C)} (only when heteroscedastic=True)
        """
        if x.ndim == 2:
            x = x.unsqueeze(-1)
        if x.ndim != 3 or valid.ndim != 2 or valid.shape != x.shape[:2]:
            raise ValueError(f"Expected x=(B,T,C) and valid=(B,T), got {tuple(x.shape)} and {tuple(valid.shape)}")

        b, seq_len, c = x.shape
        valid_bool = valid.bool()
        # Zero out invalid points BEFORE patching so padded garbage never enters any encoder.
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
        # Channel-independent layout: (B*C, N, P)
        patches = x_clean.view(b, num_patches, p, c).permute(0, 3, 1, 2).contiguous().view(b * c, num_patches, p)
        patch_valid = valid_pad.view(b, num_patches, p).any(dim=-1)  # (B, N)
        patch_valid_bc = patch_valid.unsqueeze(1).expand(b, c, num_patches).reshape(b * c, num_patches)

        s_fwd, s_bwd = self._encode_both_directions(patches, patch_valid_bc)

        mu_out: dict[int, torch.Tensor] = {}
        var_out: dict[int, torch.Tensor] = {}
        for r in self.radii:
            key = f"r{r}"
            g_ctx = self._shift_context(s_fwd, s_bwd, patch_valid_bc, radius=r)
            if self.top_cross_fusion:
                feat = self.cross_fusions[key](g_ctx, s_fwd, s_bwd, patch_valid_bc, radius=r)
            else:
                feat = g_ctx
            raw = self.heads[key](feat)  # (BC, N, P or 2P)
            if self.heteroscedastic:
                mu_p, rho_p = raw.chunk(2, dim=-1)
                mu_seq = mu_p.view(b, c, num_patches, p).permute(0, 2, 3, 1).contiguous().view(b, padded_len, c)
                rho_seq = rho_p.view(b, c, num_patches, p).permute(0, 2, 3, 1).contiguous().view(b, padded_len, c)
                var_seq = (F.softplus(rho_seq) + self.var_min).clamp(min=self.var_min, max=self.var_max)
                mu_out[r] = mu_seq[:, :seq_len, :]
                var_out[r] = var_seq[:, :seq_len, :]
            else:
                mu_seq = raw.view(b, c, num_patches, p).permute(0, 2, 3, 1).contiguous().view(b, padded_len, c)
                mu_out[r] = mu_seq[:, :seq_len, :]

        result: dict[str, dict[int, torch.Tensor]] = {"mu": mu_out}
        if self.heteroscedastic:
            result["var"] = var_out
        return result


def compute_blindspot_loss(
    output: dict[str, dict[int, torch.Tensor]],
    batch: dict[str, torch.Tensor],
    *,
    conflict_atol: float | None = NORMAL_REFERENCE_CONFLICT_ATOL,
    target_key: str = "x0",
    beta_nll: float | None = None,
) -> dict[str, torch.Tensor | int]:
    """Conflict-cleaned blind-spot loss over 100% of non-conflict valid points with fixed denominator |V|."""
    valid = batch["valid"].bool()
    target = batch[target_key]
    if target.ndim == 2:
        target = target.unsqueeze(-1)

    if target_key == "x0" and conflict_atol is not None:
        conflict = normal_reference_conflict_mask(batch, valid, conflict_atol)
        active = valid & ~conflict
        filtered_count = int(conflict.sum().item())
    else:
        active = valid
        filtered_count = 0

    denom = int(valid.sum().item())
    active_count = int(active.sum().item())
    features = target.size(-1)

    mu_map = output["mu"]
    var_map = output.get("var")
    total = target.new_zeros(())
    per_radius: dict[int, torch.Tensor] = {}

    for r, mu in mu_map.items():
        if denom == 0 or active_count == 0:
            loss_r = mu.sum() * 0.0
        else:
            sq_err = (mu - target).square()
            if var_map is not None and beta_nll is not None:
                var = var_map[r]
                nll = 0.5 * (sq_err / var + torch.log(var))
                if beta_nll > 0.0:
                    nll = var.detach().pow(float(beta_nll)) * nll
                loss_r = nll[active].sum() / (denom * features)
            else:
                loss_r = sq_err[active].sum() / (denom * features)
        per_radius[r] = loss_r
        total = total + loss_r

    return {
        "total": total,
        "per_radius": per_radius,
        "active_count": active_count,
        "filtered_count": filtered_count,
        "denominator": denom,
    }
