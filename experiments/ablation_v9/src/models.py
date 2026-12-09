from __future__ import annotations
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from time_rcd._core.ts_encoder_bi_bias import RMSNorm, TimeSeriesEncoder
from .losses import NORMAL_REFERENCE_VARIANTS

FINAL_NORM_MODES = {"none", "rms_post_proj", "log_rms_post_proj", "rms_pre_proj"}
ANOMALY_HEAD_MODES = {"standard", "radial_angular"}
SUBLAYER_NORM_MODES = {"none", "peri_ln"}


class LogRMSNorm(nn.Module):
    """Sublinear radial-preserving RMSNorm: scale * (x / rms(x)) * log(1 + rms(x)).

    Compresses extreme OOD activation blow-up logarithmically while preserving
    monotonic radial magnitude ordering for point spikes and breaking scale
    invariance on upstream residual layers.
    """

    def __init__(self, dim: int, eps: float = 1e-8):
        super().__init__()
        self.eps = float(eps)
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        rms = torch.sqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x_f / rms) * torch.log1p(rms) * self.scale.float()
        return out.to(orig_dtype)


class PostNormSublayer(nn.Module):
    """Wrap a Transformer sublayer (self_attn or mlp) with output-side RMSNorm (Peri-LN)."""

    def __init__(self, sublayer: nn.Module, norm: nn.Module):
        super().__init__()
        self.sublayer = sublayer
        self.norm = norm

    def forward(self, *args, **kwargs) -> torch.Tensor:
        return self.norm(self.sublayer(*args, **kwargs))


class PreNormLinear(nn.Module):
    """Apply normalization immediately before an existing Linear projection."""

    def __init__(self, norm: nn.Module, linear: nn.Linear):
        super().__init__()
        self.norm = norm
        self.linear = linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.norm(x))


class RadialAngularAnomalyHead(nn.Module):
    """Decoupled radial-angular anomaly head: [RMSNorm(h_t), r_tilde_t] -> MLP.

    r_tilde_t = log(rms(h_t)) - mean_V(log(rms(h))), where V is the set of
    valid (unmasked, non-padding) timesteps in the window. Zero tunable
    hyperparameters, strictly invariant to global positive rescaling,
    identically zero on constant-norm windows, and isolated from padding.
    """

    def __init__(self, d_proj: int, dropout: float, eps: float = 1e-8):
        super().__init__()
        self.eps = float(eps)
        self.angular_norm = RMSNorm(d_proj, eps=self.eps)
        self.mlp = nn.Sequential(
            nn.Linear(d_proj + 1, d_proj // 2),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(d_proj // 2, 2),
        )
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def relative_log_radial(self, h: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        h_f = h.float()
        rms = torch.sqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        log_s = torch.log(rms)
        if valid_mask is None:
            mean_log_s = log_s.mean(dim=1, keepdim=True)
        else:
            m = valid_mask.to(device=h.device, dtype=torch.bool)
            if m.shape != h.shape[:2]:
                raise ValueError(f"valid_mask shape {tuple(m.shape)} does not match h[:2] {tuple(h.shape[:2])}")
            m_f = m.reshape(m.shape[0], m.shape[1], *([1] * (h.ndim - 2))).float()
            count = m_f.sum(dim=1, keepdim=True)
            masked_mean = (log_s * m_f).sum(dim=1, keepdim=True) / count.clamp_min(1.0)
            fallback_mean = log_s.mean(dim=1, keepdim=True)
            mean_log_s = torch.where(count > 0, masked_mean, fallback_mean)
        return (log_s - mean_log_s).to(h.dtype)

    def forward(self, h: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        u = self.angular_norm(h)
        r_tilde = self.relative_log_radial(h, valid_mask)
        feat = torch.cat([u, r_tilde], dim=-1)
        return self.mlp(feat)


def final_norm_mode(config: dict) -> str:
    mode = str(config["model"].get("final_norm", "none"))
    if mode not in FINAL_NORM_MODES:
        raise ValueError(f"model.final_norm must be one of {sorted(FINAL_NORM_MODES)}, got {mode!r}")
    return mode


def anomaly_head_mode(config: dict) -> str:
    mode = str(config["model"].get("anomaly_head_mode", "standard"))
    if mode not in ANOMALY_HEAD_MODES:
        raise ValueError(f"model.anomaly_head_mode must be one of {sorted(ANOMALY_HEAD_MODES)}, got {mode!r}")
    return mode


def sublayer_norm_mode(config: dict) -> str:
    mode = str(config["model"].get("sublayer_norm", "none"))
    if mode not in SUBLAYER_NORM_MODES:
        raise ValueError(f"model.sublayer_norm must be one of {sorted(SUBLAYER_NORM_MODES)}, got {mode!r}")
    return mode


class AblationPretrainModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d_proj = int(config["model"]["d_proj"])
        self.encoder = TimeSeriesEncoder(
            d_model=int(config["model"]["d_model"]),
            d_proj=d_proj,
            patch_size=int(config["model"]["patch_size"]),
            num_layers=int(config["model"]["num_layers"]),
            num_heads=int(config["model"]["num_heads"]),
            d_ff_dropout=float(config["model"]["d_ff_dropout"]),
            use_rope=bool(config["model"]["use_rope"]),
            num_features=int(config["model"]["num_features"]),
            activation=str(config["model"]["activation"]),
        )
        self.reconstruction_head = nn.Sequential(
            nn.Linear(d_proj, d_proj * 4),
            nn.GELU(),
            nn.Dropout(float(config["model"]["dropout"])),
            nn.Linear(d_proj * 4, d_proj * 4),
            nn.GELU(),
            nn.Dropout(float(config["model"]["dropout"])),
            nn.Linear(d_proj * 4, 1),
        )
        self.anomaly_head = nn.Sequential(
            nn.Linear(d_proj, d_proj // 2),
            nn.GELU(),
            nn.Dropout(float(config["model"]["dropout"])),
            nn.Linear(d_proj // 2, 2),
        )
        self._init_heads()
        self.sublayer_norm = sublayer_norm_mode(config)
        if self.sublayer_norm == "peri_ln":
            d_model = int(config["model"]["d_model"])
            with torch.random.fork_rng(devices=[]):
                for layer in self.encoder.transformer_encoder.layers:
                    layer.self_attn = PostNormSublayer(layer.self_attn, RMSNorm(d_model))
                    layer.mlp = PostNormSublayer(layer.mlp, RMSNorm(d_model))
        self.final_norm: nn.Module | None = None
        norm_mode = final_norm_mode(config)
        if norm_mode == "rms_post_proj":
            with torch.random.fork_rng(devices=[]):
                self.final_norm = RMSNorm(d_proj)
        elif norm_mode == "log_rms_post_proj":
            with torch.random.fork_rng(devices=[]):
                self.final_norm = LogRMSNorm(d_proj)
        elif norm_mode == "rms_pre_proj":
            with torch.random.fork_rng(devices=[]):
                self.encoder.projection_layer = PreNormLinear(
                    RMSNorm(int(config["model"]["d_model"])),
                    self.encoder.projection_layer,
                )
        self.anomaly_head_mode = anomaly_head_mode(config)
        if self.anomaly_head_mode == "radial_angular":
            # Fork RNG so shared encoder, reconstruction_head, and normal_reference_head
            # keep bit-identical initialization to baseline runs.
            with torch.random.fork_rng(devices=[]):
                self.anomaly_head = RadialAngularAnomalyHead(d_proj, float(config["model"]["dropout"]))
        self.normal_reference_head = None
        if config["experiment_id"] in NORMAL_REFERENCE_VARIANTS:
            # Preserve P0's shared parameter initialization and CPU RNG position.
            with torch.random.fork_rng(devices=[]):
                self.normal_reference_head = nn.Sequential(
                    nn.Linear(d_proj, d_proj * 4), nn.GELU(),
                    nn.Dropout(float(config["model"]["dropout"])),
                    nn.Linear(d_proj * 4, d_proj * 4), nn.GELU(),
                    nn.Dropout(float(config["model"]["dropout"])),
                    nn.Linear(d_proj * 4, 1),
                )
                for layer in self.normal_reference_head:
                    if isinstance(layer, nn.Linear):
                        nn.init.xavier_normal_(layer.weight)
                        nn.init.zeros_(layer.bias)

    def _init_heads(self):
        for module in (self.reconstruction_head, self.anomaly_head):
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_normal_(layer.weight)
                    nn.init.zeros_(layer.bias)

    def encode(self, x: torch.Tensor, encoder_mask: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x, encoder_mask)
        if self.final_norm is not None:
            h = self.final_norm(h)
        return h

    def classify(self, h: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.anomaly_head_mode == "radial_angular":
            return self.anomaly_head(h, valid_mask).mean(dim=-2)
        return self.anomaly_head(h).mean(dim=-2)

    def forward(self, x: torch.Tensor, encoder_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encode(x, encoder_mask)
        # Two full-length MLP heads otherwise retain twice the large activations.
        # Recompute P1 heads in backward, preserving their dropout RNG state.
        checkpoint_heads = self.normal_reference_head is not None and self.training and torch.is_grad_enabled()
        if checkpoint_heads:
            reconstruction = checkpoint(self.reconstruction_head, h, use_reentrant=False,
                                        preserve_rng_state=True).squeeze(-1)
        else:
            reconstruction = self.reconstruction_head(h).squeeze(-1)
        logits = self.classify(h, encoder_mask)
        output = {"h": h, "reconstruction": reconstruction, "logits": logits}
        if self.normal_reference_head is not None:
            if checkpoint_heads:
                output["normal_reference"] = checkpoint(self.normal_reference_head, h, use_reentrant=False,
                                                        preserve_rng_state=True).squeeze(-1)
            else:
                output["normal_reference"] = self.normal_reference_head(h).squeeze(-1)
        return output


def build_model(config):
    return AblationPretrainModel(config)


def validate_parallel_config(config: dict) -> None:
    runtime = config["runtime"]
    mode = runtime.get("parallel", "none")
    ids = runtime.get("gpu_ids")
    if mode not in {"none", "data_parallel"}:
        raise ValueError("runtime.parallel must be 'none' or 'data_parallel'")
    if ids is not None and (
        not isinstance(ids, list) or not ids
        or any(type(index) is not int or index < 0 for index in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("runtime.gpu_ids must be null or a non-empty list of unique non-negative integers")
    if mode == "none" and ids is not None:
        raise ValueError("runtime.gpu_ids requires runtime.parallel='data_parallel'; use runtime.device for single GPU")
    if mode == "data_parallel":
        if str(runtime["device"]) != "cuda":
            raise ValueError("data_parallel requires runtime.device='cuda'; select devices through gpu_ids")
        if ids is None or len(ids) < 2:
            raise ValueError("data_parallel requires at least two explicit runtime.gpu_ids")
        if int(config["optimization"]["batch_size"]) < len(ids):
            raise ValueError("global batch_size must be at least the number of selected GPUs")


def resolve_device(config: dict) -> torch.device:
    validate_parallel_config(config)
    runtime = config["runtime"]
    device = torch.device(str(runtime["device"]))
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        if runtime.get("parallel", "none") == "data_parallel":
            ids = runtime["gpu_ids"]
        else:
            ids = [device.index if device.index is not None else torch.cuda.current_device()]
        count = torch.cuda.device_count()
        if any(index >= count for index in ids):
            raise ValueError(f"Requested GPU ids {ids}, but only {count} CUDA devices are visible; ids are relative to CUDA_VISIBLE_DEVICES")
        device = torch.device("cuda", ids[0])
    return device


def prepare_model(model: nn.Module, config: dict) -> nn.Module:
    device = resolve_device(config)
    model = model.to(device)
    if config["runtime"].get("parallel", "none") == "data_parallel":
        ids = config["runtime"]["gpu_ids"]
        return nn.DataParallel(model, device_ids=ids, output_device=ids[0], dim=0)
    return model


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def parallel_record(model: nn.Module, config: dict) -> dict:
    return {
        "parallel": config["runtime"].get("parallel", "none"),
        "gpu_ids": list(model.device_ids) if isinstance(model, nn.DataParallel) else [],
        "primary_device": str(next(model.parameters()).device),
        "global_batch_size": int(config["optimization"]["batch_size"]),
    }
