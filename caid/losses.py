"""
Loss functions for CAID multi-task training.

All losses take (logits, targets, mask) and return a scalar.
Mask convention: True (or 1) = valid position to include in loss.
Targets use -1 as the unknown sentinel; losses derive the mask automatically
if no explicit mask is provided.

Binary tasks:   logits (B, L), targets ∈ {0, 1, -1}
Continuous tasks: logits (B, L), targets ∈ ℝ ∪ {NaN}
Multiclass tasks: logits (B, L, C), targets ∈ {0..C-1, -1}
Protein-level:  logits (B,),    targets ∈ {0, 1, -1}
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Binary losses
# ---------------------------------------------------------------------------

class MaskedBCELoss(nn.Module):
    """BCE with logits, skipping positions where target == -1."""

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weight: float = 1.0,
    ) -> torch.Tensor:
        valid = targets != -1
        if not valid.any():
            return logits.sum() * 0.0
        l = F.binary_cross_entropy_with_logits(
            logits[valid].float(),
            targets[valid].float(),
            reduction="mean",
        )
        return l * weight


class WeightedBCELoss(nn.Module):
    """BCE with logits and a positive-class weight, skipping target == -1."""

    def __init__(self, pos_weight: float = 1.0) -> None:
        super().__init__()
        self.pos_weight = float(pos_weight)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weight: float = 1.0,
    ) -> torch.Tensor:
        valid = targets != -1
        if not valid.any():
            return logits.sum() * 0.0
        pos_weight = torch.tensor(self.pos_weight, device=logits.device, dtype=torch.float32)
        l = F.binary_cross_entropy_with_logits(
            logits[valid].float(),
            targets[valid].float(),
            pos_weight=pos_weight,
            reduction="mean",
        )
        return l * weight


class FocalLoss(nn.Module):
    """
    Focal loss for imbalanced binary classification.
    gamma=2, alpha=0.25 are the RetinaNet defaults — good starting point for Binding.
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weight: float = 1.0,
    ) -> torch.Tensor:
        valid = targets != -1
        if not valid.any():
            return logits.sum() * 0.0
        lg = logits[valid].float()
        tg = targets[valid].float()
        bce = F.binary_cross_entropy_with_logits(lg, tg, reduction="none")
        pt = torch.exp(-bce)
        alpha_t = self.alpha * tg + (1 - self.alpha) * (1 - tg)
        loss = alpha_t * (1 - pt) ** self.gamma * bce
        return loss.mean() * weight


# ---------------------------------------------------------------------------
# Continuous loss (regression)
# ---------------------------------------------------------------------------

class MaskedMSELoss(nn.Module):
    """MSE skipping NaN targets."""

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weight: float = 1.0,
    ) -> torch.Tensor:
        valid = ~torch.isnan(targets)
        if not valid.any():
            return logits.sum() * 0.0
        return F.mse_loss(logits[valid], targets[valid], reduction="mean") * weight


# ---------------------------------------------------------------------------
# Multi-class loss (ELM)
# ---------------------------------------------------------------------------

class MaskedCELoss(nn.Module):
    """Cross-entropy, ignoring index -1.

    foreground_weight scales all classes > 0 relative to class 0 (background).
    Use this for heavily imbalanced multi-class tasks such as elm_motif_class
    where class 0 = "no motif" and classes 1-N = specific motif types.
    """

    def __init__(self, foreground_weight: float = 1.0) -> None:
        super().__init__()
        self.foreground_weight = float(foreground_weight)

    def forward(
        self,
        logits: torch.Tensor,    # (B, L, C)
        targets: torch.Tensor,   # (B, L)
        weight: float = 1.0,
    ) -> torch.Tensor:
        valid = targets != -1
        if not valid.any():
            return logits.sum() * 0.0
        n_classes = logits.shape[-1]
        if self.foreground_weight != 1.0:
            cls_w = torch.ones(n_classes, device=logits.device, dtype=torch.float32)
            cls_w[1:] = self.foreground_weight
        else:
            cls_w = None
        # F.cross_entropy accepts (B, C, L) with (B, L) targets natively.
        l = F.cross_entropy(
            logits.permute(0, 2, 1), targets.long(),
            weight=cls_w, ignore_index=-1, reduction="mean",
        )
        return l * weight


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

LOSS_REGISTRY = {
    "bce": MaskedBCELoss,
    "weighted_bce": WeightedBCELoss,
    "focal": FocalLoss,
    "mse": MaskedMSELoss,
    "ce": MaskedCELoss,
}


def make_primary_loss(cfg) -> MaskedBCELoss | WeightedBCELoss | FocalLoss:
    name = cfg.loss.primary
    return LOSS_REGISTRY[name](**dict(cfg.loss.get("primary_kwargs", {})))


def make_aux_losses(cfg) -> dict[str, nn.Module]:
    """Return {task_name: loss_fn} for each active aux task."""
    aux_loss_map = dict(cfg.loss.get("aux_losses", {}))
    aux_kwargs_map = dict(cfg.loss.get("aux_loss_kwargs", {}))
    losses: dict[str, nn.Module] = {}
    for task, loss_name in aux_loss_map.items():
        kwargs = dict(aux_kwargs_map.get(task, {}))
        losses[task] = LOSS_REGISTRY[loss_name](**kwargs)
    return losses
