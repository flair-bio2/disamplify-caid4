"""
CAIDModel: shared trunk + independent per-task heads + optional aux heads.

Architecture
------------
features (B,L,D_feat)
      │
   trunk           z = trunk(x)   # shared; arch configurable or nn.Identity
      │
  ┌───┴──────────┬──────────┬─── ...  (one head per active primary task)
head_pdb     head_nox  head_binding ...
  │              │           │
(B,L)          (B,L)       (B,L)
  └── aux heads also branch off z (phase-1 only) ──┘

Two-phase semantics (controlled by caller, not this class)
----------------------------------------------------------
Phase 1:  active_primary_tasks = all 5,  aux_tasks = [...]
Phase 2:  active_primary_tasks = [one],  aux_tasks = []
n1=0:     active_primary_tasks = [one],  trunk = none (nn.Identity), aux_tasks = []

Returns a plain dict of per-residue (B,L) logits keyed by task name.
No loss, no metrics — those live in CAIDTrainer.compute_loss.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from caid.features.builder import make_feature_builder
from caid.models.heads import make_aux_heads, make_head, make_trunk, trunk_out_dim
from caid.tasks import PRIMARY_TASKS


class CAIDModel(nn.Module):
    """
    Parameters
    ----------
    cfg                  : Hydra config (needs .model, .features, .trunk, .head, .aux sub-nodes)
    active_primary_tasks : which primary tasks to build heads for
                           (default: all 5; pass a single-element list for Phase 2)
    in_dim               : override backbone hidden dim (default: cfg.model.hidden_dim)
    n_layers             : override backbone layer count (default: cfg.model.n_layers)
    vocab_size           : override MLM vocab size (default: cfg.model.vocab_size)
    """

    def __init__(
        self,
        cfg,
        active_primary_tasks: list[str] | None = None,
        in_dim: int | None = None,
        n_layers: int | None = None,
        vocab_size: int | None = None,
    ) -> None:
        super().__init__()

        # Read backbone dimensions from cfg.model when not passed explicitly.
        # Explicit kwargs are kept for tests that construct CAIDModel without
        # a full Hydra config.
        in_dim     = in_dim     or cfg.model.hidden_dim
        n_layers   = n_layers   or cfg.model.n_layers
        vocab_size = vocab_size or cfg.model.vocab_size

        self.layer_mode = cfg.features.layer_mode
        # None → all 5 primary heads (joint / default). An explicit [] means "no
        # primary heads" (an auxiliary-only Phase-1 bank study) — must NOT fall
        # back to all 5, so distinguish None from empty list here.
        self.active_primary_tasks: list[str] = (
            list(PRIMARY_TASKS) if active_primary_tasks is None else list(active_primary_tasks)
        )

        # Learnable layer weights for weighted_sum mode. The bank reps join the
        # pool, so the weights span the n_layers AMPLIFY layers plus the N bank
        # entries (one softmax over the combined pool).
        if self.layer_mode == "weighted_sum":
            # n_last_layers (feature config) reduces the AMPLIFY pool to its last N
            # layers; must match the cache's stored layer count (builder slices to
            # hidden[-N:]). None/0 → all n_layers. Clamp so it never over-sizes.
            n_amplify = min(cfg.features.get("n_last_layers", None) or n_layers, n_layers)
            n_bank = len(cfg.features.get("bank_dirs", [])) if cfg.features.get("use_bank", False) else 0
            self.layer_weights = nn.Parameter(torch.zeros(n_amplify + n_bank))
        else:
            self.layer_weights = None

        # Feature dimension (single source of truth via FeatureBuilder)
        builder = make_feature_builder(cfg, emb_dir="")
        feat_dim = builder.feature_dim(in_dim, vocab_size)
        self.needs_extras = builder.needs_extras

        # Shared trunk
        self.trunk = make_trunk(cfg, feat_dim)
        z_dim = trunk_out_dim(cfg, feat_dim)

        # Independent per-task primary heads (one per active task)
        self.primary_heads = nn.ModuleDict(
            {task: make_head(cfg, z_dim) for task in self.active_primary_tasks}
        )

        # Aux heads — branch off z (fixes S3: aux gradients now shape the shared trunk)
        active_aux = list(cfg.aux.get("active", []))
        self.aux_tasks = active_aux
        if active_aux:
            elm_n_classes = cfg.aux.get("elm_n_classes", 354)
            self.aux_heads = make_aux_heads(cfg, z_dim, active_aux, elm_n_classes)
        else:
            self.aux_heads = nn.ModuleDict()

    # ------------------------------------------------------------------
    def _apply_layer_weights(self, hidden: torch.Tensor) -> torch.Tensor:
        """hidden: (B, L, n_layers, D) → (B, L, D)."""
        w = torch.softmax(self.layer_weights, dim=0)  # (n_layers,)
        return torch.einsum("blnd,n->bld", hidden, w)

    # ------------------------------------------------------------------
    def encode_trunk(self, batch: dict) -> torch.Tensor:
        """Assemble the trunk input from a batch and return z = trunk(x).

        Mirrors the feature-assembly half of forward() exactly: folds the N bank
        reps into the layer pool, applies the learned softmax weights, then
        concatenates the scalar/logit extras and runs the trunk. extract_bank.py
        reuses this so a pre-extracted bank rep matches what the trunk saw in
        Phase 1.
        """
        x = batch["features"]

        if self.layer_mode == "weighted_sum" and x.dim() == 4:
            # Bank reps (B, L, N, D) join the AMPLIFY layers (B, L, 24, D) in the
            # pool before the single softmax — they are summed in, not concatenated.
            if "bank" in batch:
                x = torch.cat([x, batch["bank"]], dim=2)   # (B, L, 24+N, D)
            x = self._apply_layer_weights(x)               # (B, L, D)

        if self.needs_extras:
            parts = [x]
            for key in ("logits", "surprisal", "red"):
                if key in batch:
                    parts.append(batch[key])
            x = torch.cat(parts, dim=-1) if len(parts) > 1 else x

        attn_mask = batch.get("attention_mask")

        # Shared trunk (nn.Identity has no attention_mask arg — use kwargs carefully)
        if isinstance(self.trunk, nn.Identity):
            return self.trunk(x)
        return self.trunk(x, attn_mask)

    # ------------------------------------------------------------------
    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """
        Batch keys:
          features       : (B, L, D) or (B, L, n_layers, D)
          attention_mask : (B, L) long
          bank           : (B, L, N, D) — only when needs_extras and use_bank
          logits         : (B, L, V)   — only when needs_extras and use_logits
          surprisal      : (B, L, 1)   — only when needs_extras and use_surprisal
          red            : (B, L, 1)   — only when needs_extras and use_red
        """
        z = self.encode_trunk(batch)
        attn_mask = batch.get("attention_mask")

        # Per-task primary heads → scalar per residue
        out: dict[str, torch.Tensor] = {}
        for task, head in self.primary_heads.items():
            logits = head(z, attn_mask)  # (B, L, 1)
            out[task] = logits.squeeze(-1)  # (B, L)

        # Aux heads branch off z (not x — this is the S3 fix)
        for task, head in self.aux_heads.items():
            if task == "llps_driver":
                out[task] = head(z, attn_mask).squeeze(-1)  # (B,)
            else:
                out[task] = head(z).squeeze(-1)  # (B, L)

        return out

    # ------------------------------------------------------------------
    # Trunk checkpointing helpers
    # ------------------------------------------------------------------

    def save_trunk(self, path: str | Path) -> None:
        """Save trunk state dict to path (shared FS)."""
        torch.save(self.trunk.state_dict(), path)

    def load_trunk(self, path: str | Path, freeze: bool = False) -> None:
        """Load trunk weights from path. Optionally freeze trunk parameters."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.trunk.load_state_dict(state)
        if freeze:
            for p in self.trunk.parameters():
                p.requires_grad_(False)

    def freeze_trunk(self) -> None:
        for p in self.trunk.parameters():
            p.requires_grad_(False)

    def unfreeze_trunk(self) -> None:
        for p in self.trunk.parameters():
            p.requires_grad_(True)
