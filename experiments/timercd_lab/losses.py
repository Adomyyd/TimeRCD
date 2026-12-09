from __future__ import annotations

import torch
import torch.nn.functional as F

P0_VARIANT = "p0_mask_x"
P1_CLEAN_VARIANT = "p1_mask_x_normal_clean"
NORMAL_REFERENCE_VARIANTS = {P1_CLEAN_VARIANT}
NORMAL_REFERENCE_CONFLICT_ATOL = 1e-5


def validate_classification_padding(policy: str) -> None:
    if policy != "official":
        raise ValueError("loss.classification_padding must be 'official'")


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, int]:
    active = mask.bool()
    count = int(active.sum().item())
    if count == 0:
        return prediction.sum() * 0.0, 0
    values = (prediction - target)[active]
    return values.square().mean(), count


def classification_ce(logits: torch.Tensor, labels: torch.Tensor, valid: torch.Tensor,
                      padding_policy: str = "official") -> tuple[torch.Tensor, int]:
    validate_classification_padding(padding_policy)
    if logits.ndim != 3 or labels.ndim != 2 or valid.shape != labels.shape:
        raise ValueError("classification shapes must be logits=(B,T,2), labels=(B,T), valid=(B,T)")
    # Preserve the official order: binarization destroys the padding sentinel -1.
    clean_labels = (labels > 0.5).long()
    active = clean_labels != -1
    count = int(active.sum().item())
    if count == 0:
        return logits.sum() * 0.0, 0
    return F.cross_entropy(logits[active], clean_labels[active]), count


def reference_conflict_atol(config: dict) -> float | None:
    return NORMAL_REFERENCE_CONFLICT_ATOL if config["experiment_id"] == P1_CLEAN_VARIANT else None


def normal_reference_conflict_mask(batch, active: torch.Tensor, conflict_atol: float | None = None) -> torch.Tensor:
    if conflict_atol is None:
        return torch.zeros_like(active, dtype=torch.bool)
    diff = (batch["x"] - batch["x0"]).abs() > float(conflict_atol)
    if diff.ndim > active.ndim:
        diff = diff.any(dim=-1)
    return active.bool() & (batch["y"] == 0) & diff


def normal_reference_mask(batch, active: torch.Tensor, conflict_atol: float | None = None) -> torch.Tensor:
    selected = active.bool()
    if conflict_atol is not None:
        selected = selected & ~normal_reference_conflict_mask(batch, selected, conflict_atol)
    return selected


def compute_losses(output, batch, target: str, reconstruction_weight: float, classification_weight: float,
                   reconstruction_mask: torch.Tensor, classification_padding: str = "official",
                   normal_reference_weight: float = 1.0,
                   normal_reference_conflict_atol: float | None = None):
    if target != "x":
        raise ValueError("Observation reconstruction target must be x")
    active = (reconstruction_mask & batch["valid"]).bool()
    recon_loss, recon_count = masked_mse(output["reconstruction"], batch["x"], active)
    cls_loss, cls_count = classification_ce(output["logits"], batch["y"], batch["valid"], classification_padding)
    total = reconstruction_weight * recon_loss + classification_weight * cls_loss
    normal_loss, normal_count = recon_loss.new_zeros(()), 0
    normal_filtered_count, normal_denominator = 0, 0
    if "normal_reference" in output:
        base_mask = active
        conflict_mask = normal_reference_conflict_mask(batch, base_mask, normal_reference_conflict_atol)
        reference_mask = base_mask & ~conflict_mask
        normal_denominator = int(base_mask.sum().item())
        normal_filtered_count = int(conflict_mask.sum().item())
        normal_count = int(reference_mask.sum().item())
        if normal_denominator == 0 or normal_count == 0:
            normal_loss = output["normal_reference"].sum() * 0.0
        else:
            values = (output["normal_reference"] - batch["x0"])[reference_mask]
            features = batch["x0"].size(-1) if batch["x0"].ndim > reference_mask.ndim else 1
            normal_loss = values.square().sum() / (normal_denominator * features)
        total = total + normal_reference_weight * normal_loss
    return {
        "total": total,
        "reconstruction": recon_loss,
        "classification": cls_loss,
        "normal_reference": normal_loss,
        "normal_reference_count": normal_count,
        "normal_reference_filtered_count": normal_filtered_count,
        "normal_reference_denominator": normal_denominator,
        "reconstruction_count": recon_count,
        "classification_count": cls_count,
    }
