"""
Inference core for the post-sweep pipeline (docs/POSTSWEEP.md).

Loads a self-describing checkpoint (HF weights + the `hydra_config.yaml` written next
to them by the Phase-2 objective / train_final), rebuilds the exact CAIDModel, and runs
it with **length-W windowed inference** (W = training window) to produce per-protein
probability tracks `{acc: prob[L]}`. Proteins longer than W are cropped into length-W
windows so the head never sees an out-of-distribution length; overlapping windows are
combined per residue (default: center-weighted average — see `predict_records(blend=)`).
Used by the post-sweep report (CAID2/CAID3 eval), sigma calibration, and submission.

Public API:
  load_promoted_model(ckpt_dir, task)         -> (model, cfg)
  caid_holdout_records(cfg, which, dp_to_uniprot) -> [SampleRecord]   (which: "caid2"|"caid3")
  predict_records(model, cfg, records, label_h5_paths, task, ...) -> (preds, labels)

Probabilities are post-sigmoid (caid.postprocess works in the same space). APS etc. via
caid.postprocess.aps_from_probs / caid.eval.

NOTE: scores cover the EMBEDDED positions only (the flair tokenizer drops B/J/O/U/X/Z).
For the report/sigma-calibration that is fine (APS over scored residues). Full-coverage
interpolation for the CAID submission is added in write_submission.py (deferred).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from caid.data.dataset import ProteinDataset
from caid.data.splits import _dp_record, _discover_embedding_ids, holdout_ids
from caid.features.builder import build_feature_cache, make_feature_builder
from caid.models.model import CAIDModel

_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
_CONFIG_NAME = "hydra_config.yaml"


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_promoted_model(ckpt_dir: str | Path, task: str) -> tuple[CAIDModel, DictConfig]:
    """Rebuild a CAIDModel + its config from a self-describing checkpoint dir.

    The dir must contain `hydra_config.yaml` (the resolved trial config) and an HF
    weights file (model.safetensors or pytorch_model.bin).
    """
    ckpt_dir = Path(ckpt_dir)
    cfg_path = ckpt_dir / _CONFIG_NAME
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"{cfg_path} not found. Checkpoints from the sweep/train_final write the "
            f"resolved config next to the weights; pre-fix checkpoints lack it."
        )
    cfg = OmegaConf.load(cfg_path)
    model = CAIDModel(cfg, active_primary_tasks=[task])
    state = _load_state_dict(ckpt_dir)
    missing, unexpected = model.load_state_dict(state, strict=False)
    # The trunk is nn.Identity in Phase 2 (no params); tolerate its absence but flag
    # anything else, since a silently mismatched head would produce garbage scores.
    real_missing = [k for k in missing if not k.startswith("trunk.")]
    if real_missing or unexpected:
        raise RuntimeError(
            f"State-dict mismatch loading {ckpt_dir} for task '{task}': "
            f"missing={real_missing[:8]} unexpected={list(unexpected)[:8]}"
        )
    return model.eval(), cfg


def _load_state_dict(ckpt_dir: Path) -> dict:
    for name in _WEIGHT_FILES:
        p = ckpt_dir / name
        if not p.exists():
            continue
        if name.endswith(".safetensors"):
            from safetensors.torch import load_file
            return load_file(str(p))
        return torch.load(str(p), map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"No weights ({' / '.join(_WEIGHT_FILES)}) in {ckpt_dir}.")


# ---------------------------------------------------------------------------
# Record helpers
# ---------------------------------------------------------------------------

def caid_holdout_records(cfg, which: str, dp_to_uniprot: dict[str, str]):
    """SampleRecords for the CAID2 or CAID3 holdout proteins that have embeddings.

    sample_id = DisProt id (embedding key), label_id = UniProt acc (caid{2,3}_v2025.h5 key).
    """
    caid_dir = Path(cfg.paths.caid2 if which == "caid2" else cfg.paths.caid3)
    available = _discover_embedding_ids(Path(cfg.paths.embeddings))
    dps = sorted(dp for dp in holdout_ids(caid_dir) if dp in available)
    return [_dp_record(dp, dp_to_uniprot) for dp in dps]


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

# Feature/extra keys carried per residue that must be windowed alongside "features".
_FEATURE_KEYS = ("features", "logits", "surprisal", "red", "bank")


def _window_starts(L: int, W: int, stride: int) -> list[int]:
    """Start indices of length-W windows covering [0, L). Single [0,L) window if L<=W;
    otherwise stride-spaced, with the last window clamped so it ends exactly at L."""
    if L <= W:
        return [0]
    starts = list(range(0, L - W + 1, max(1, stride)))
    if starts[-1] != L - W:
        starts.append(L - W)
    return starts


def _blend_weights(W: int, mode: str) -> np.ndarray:
    """Per-position combine weights within a window. 'triangular' peaks at the center
    (so a residue is dominated by the windows where it is most centered) and stays > 0
    at the edges so coverage never gaps; 'uniform' is a plain average."""
    if mode == "uniform":
        return np.ones(W, dtype=np.float64)
    if mode == "triangular":
        x = np.abs(np.arange(W) - (W - 1) / 2.0)
        return 1.0 - (x / ((W - 1) / 2.0)) * (1.0 - 1e-3)  # in (1e-3, 1]
    raise ValueError(f"unknown blend mode {mode!r} (use 'center', 'uniform', or 'triangular').")


@torch.no_grad()
def _predict_one(model: CAIDModel, item: dict, task: str, device, W: int, stride: int, blend: str) -> np.ndarray:
    """Per-residue probabilities for one whole protein via length-W windowed inference.

    Every forward pass is on a <=W window (in-distribution length). Windows are combined
    per residue: 'center' = take the most-centered window; 'uniform'/'triangular' = a
    (center-weighted) average over all covering windows.
    """
    L = int(item["features"].shape[0])
    starts = _window_starts(L, W, stride)
    feat_keys = [k for k in _FEATURE_KEYS if k in item]

    # Stack the windows of THIS protein into one batch (all equal length: W, or L if L<=W).
    # Cast float features to the model's param dtype: the feature cache is fp16 but the model
    # is fp32, and predict bypasses the collator (which casts during training) — so without
    # this the fp32 einsum/head hit "expected Float but found Half". (No-op on an fp32 cache.)
    mdtype = next((p.dtype for p in model.parameters()), torch.float32)
    win = {}
    for k in feat_keys:
        t = torch.stack([item[k][a:a + W] for a in starts]).to(device)
        win[k] = t.to(mdtype) if t.is_floating_point() else t
    win["attention_mask"] = torch.ones(len(starts), win["features"].shape[1], dtype=torch.long, device=device)
    win_probs = torch.sigmoid(model(win)[task].float()).cpu().numpy()   # (n_windows, w)

    if len(starts) == 1:
        return win_probs[0, :L].astype(np.float32)

    if blend == "center":
        centers = np.array([a + W / 2.0 for a in starts])
        out = np.empty(L, dtype=np.float64)
        # nearest-center ownership: residue i served by the window whose center is closest.
        bounds = [0] + [int(round((centers[j] + centers[j + 1]) / 2.0)) for j in range(len(starts) - 1)] + [L]
        for j, a in enumerate(starts):
            lo, hi = bounds[j], bounds[j + 1]
            out[lo:hi] = win_probs[j, lo - a:hi - a]
        return out.astype(np.float32)

    w = _blend_weights(win_probs.shape[1], blend)
    acc = np.zeros(L, dtype=np.float64)
    wsum = np.zeros(L, dtype=np.float64)
    for j, a in enumerate(starts):
        acc[a:a + W] += win_probs[j] * w
        wsum[a:a + W] += w
    return (acc / wsum).astype(np.float32)


@torch.no_grad()
def predict_records(
    model: CAIDModel,
    cfg,
    records,
    label_h5_paths: list[str | Path],
    task: str,
    dp_to_uniprot: dict[str, str],
    device: torch.device | None = None,
    cache_split: str | None = None,
    window_len: int | None = None,
    stride: int | None = None,
    blend: str = "triangular",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Per-protein probability tracks via length-W windowed inference (avoids OOD lengths).

    Proteins <= W go through whole; longer ones are cropped into length-W windows whose
    overlapping predictions are combined per `blend` (default center-weighted average).
    W defaults to the training window (cfg.train.val/train_window_len); stride to W//2.

    Returns (preds, labels): preds[acc]=(L,) float32 probs, labels[acc]=(L,) int8 (-1 masked).
    Keyed by record.label_id. Scores cover EMBEDDED positions (interpolation deferred to
    the submission writer).
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    W = int(window_len or cfg.train.get("val_window_len") or cfg.train.get("train_window_len") or 2048)
    stride = int(stride or max(1, W // 2))

    builder = make_feature_builder(cfg, cfg.paths.embeddings)
    ids = [r.sample_id for r in records]
    split = cache_split or f"predict_{task}"
    cache = build_feature_cache(builder, ids, Path(cfg.paths.caches), split=split)

    # Whole-protein items (no dataset-level windowing — predict.py windows internally so
    # it can center/blend; the dataset's deterministic tiling would not center residues).
    ds = ProteinDataset(
        prot_ids=records,
        cache=cache,
        h5_paths=[Path(p) for p in label_h5_paths],
        dp_to_uniprot=dp_to_uniprot,
        active_tasks=[task],
        training=False,
        deterministic_windows=False,
        max_window_len=0,
    )

    preds: dict[str, np.ndarray] = {}
    labels: dict[str, np.ndarray] = {}
    label_key = f"labels_{task}"
    for i, record in enumerate(records):
        item = ds[i]
        preds[record.label_id] = _predict_one(model, item, task, device, W, stride, blend)
        if label_key in item and item[label_key].shape != torch.Size([1]):
            labels[record.label_id] = item[label_key].numpy()
    return preds, labels


if __name__ == "__main__":
    print("predict.py is an importable module (see docs/POSTSWEEP.md); "
          "the post-sweep report/launch scripts call its functions.")
