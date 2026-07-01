"""
ProteinCollator: pads variable-length protein sequences to batch-max length.

Pads feature tensors, all label tensors, and (when present) the extra scalar/logit
tensors used by the weighted_sum feature mode (logits, surprisal, red, bank).

Padding values:
  features      : 0.0
  binary labels : -1  (masked sentinel — loss ignores)
  float labels  : NaN (loss ignores NaN)
  multiclass    : -1
  protein-level : not padded (scalar per protein — stacked directly)
  logits/bank   : 0.0
  surprisal/red : 0.0  (masked by attention_mask in the model)
"""

from __future__ import annotations

from typing import Any

import torch


# Keys that carry (L, *) float tensors needing zero-padding (not label keys).
# "bank" carries a (L, N, 640) tensor — the generic shape[1:] padding handles it.
_EXTRA_KEYS = ("logits", "surprisal", "red", "bank")


class ProteinCollator:
    """
    Parameters
    ----------
    active_tasks : task names matching the labels_* keys in dataset items
    """

    _INT_FILL = -1
    _FLOAT_FILL = float("nan")

    def __init__(self, active_tasks: list[str]) -> None:
        self.active_tasks = active_tasks

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        B = len(batch)
        lengths = [item["features"].shape[0] for item in batch]
        max_len = max(lengths)

        # --- features ---
        feat0 = batch[0]["features"]
        feat_shape_suffix = feat0.shape[1:]   # (D,) or (n_layers, D)
        features = torch.zeros(B, max_len, *feat_shape_suffix, dtype=torch.bfloat16)
        attention_mask = torch.zeros(B, max_len, dtype=torch.long)
        for i, item in enumerate(batch):
            L = lengths[i]
            features[i, :L] = item["features"]
            attention_mask[i, :L] = 1

        out: dict[str, Any] = {"features": features, "attention_mask": attention_mask}

        # --- labels ---
        for task in self.active_tasks:
            key = f"labels_{task}"
            arr0 = batch[0][key]

            if arr0.shape == torch.Size([1]):
                # Protein-level: stack (B, 1)
                out[key] = torch.stack([item[key] for item in batch])
                continue

            is_float = arr0.dtype in (torch.float32, torch.float64)
            fill = self._FLOAT_FILL if is_float else self._INT_FILL
            padded = torch.full((B, max_len), fill, dtype=arr0.dtype)
            for i, item in enumerate(batch):
                padded[i, :lengths[i]] = item[key]
            out[key] = padded

        # --- weighted_sum extras (logits / surprisal / red) ---
        for key in _EXTRA_KEYS:
            if key not in batch[0]:
                continue
            extra0 = batch[0][key]
            extra_suffix = extra0.shape[1:]   # (V,) for logits, (1,) for scalars
            padded = torch.zeros(B, max_len, *extra_suffix, dtype=torch.bfloat16)
            for i, item in enumerate(batch):
                padded[i, :lengths[i]] = item[key]
            out[key] = padded

        return out