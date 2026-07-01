"""
Post-sweep prediction post-processing: ensemble averaging, spatial Gaussian
smoothing, and per-task smoothing-width (sigma) calibration.

Everything here operates in **probability space** (post-sigmoid, in [0, 1]): the
ensemble averages member probabilities, and smoothing is a 1-D Gaussian along the
residue axis of each protein's probability track. APS is computed on probabilities
directly (no sigmoid), with the same -1/-100 masking as caid.eval.

Pipeline role (docs/POSTSWEEP.md): predict.py produces per-model {acc: prob[L]};
`ensemble_mean` averages the K×3 members; `calibrate_sigma` picks sigma* per task on
CAID2 (using sweep models, for which CAID2 is held out); `smooth_predictions` applies
sigma* to the benchmark (CAID3) / submission (CAID4) ensembles.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from caid.eval import _valid_mask

# Default smoothing-width grid (residues): every integer 0..20. sigma=0 → no smoothing.
DEFAULT_SIGMA_GRID: tuple[float, ...] = tuple(float(i) for i in range(21))


def gaussian_smooth(prob: np.ndarray, sigma: float, mode: str = "nearest") -> np.ndarray:
    """1-D Gaussian smoothing of one protein's (L,) probability track.

    sigma <= 0 returns the input unchanged. `mode="nearest"` replicates the edge
    value at the termini (no fabricated signal past the sequence ends).
    """
    if sigma is None or sigma <= 0:
        return np.asarray(prob, dtype=np.float64)
    return gaussian_filter1d(np.asarray(prob, dtype=np.float64), sigma=float(sigma), mode=mode)


def smooth_predictions(preds: dict[str, np.ndarray], sigma: float, mode: str = "nearest") -> dict[str, np.ndarray]:
    """Apply `gaussian_smooth` to every protein's track in a {acc: prob[L]} dict."""
    return {acc: gaussian_smooth(prob, sigma, mode=mode) for acc, prob in preds.items()}


def ensemble_mean(members: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Average member probability tracks element-wise, per protein.

    `members` is a list of {acc: prob[L]} dicts (one per ensemble model). All members
    must cover the same accessions with matching lengths.
    """
    if not members:
        raise ValueError("ensemble_mean: no members.")
    accs = set(members[0])
    out: dict[str, np.ndarray] = {}
    for acc in accs:
        stack = []
        for i, m in enumerate(members):
            if acc not in m:
                raise KeyError(f"ensemble member {i} is missing accession {acc!r}.")
            arr = np.asarray(m[acc], dtype=np.float64)
            if stack and arr.shape != stack[0].shape:
                raise ValueError(
                    f"length mismatch for {acc!r}: member {i} has {arr.shape}, expected {stack[0].shape}."
                )
            stack.append(arr)
        out[acc] = np.mean(stack, axis=0)
    return out


def _pool_valid(preds: dict[str, np.ndarray], labels: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate (labels, probs) over all valid residues across proteins (-1/-100 masked).
    Pooled, matching caid.eval. Returns (y, p) int/float arrays (possibly empty)."""
    ys: list[np.ndarray] = []
    ps: list[np.ndarray] = []
    for acc, prob in preds.items():
        if acc not in labels:
            continue
        lab = np.asarray(labels[acc])
        prob = np.asarray(prob, dtype=np.float64)
        n = min(len(lab), len(prob))  # defensive: align (interpolation should already match)
        lab, prob = lab[:n], prob[:n]
        valid = _valid_mask(lab)
        if valid.any():
            ys.append(lab[valid])
            ps.append(prob[valid])
    if not ys:
        return np.array([]), np.array([])
    return np.concatenate(ys), np.concatenate(ps)


def aps_from_probs(preds: dict[str, np.ndarray], labels: dict[str, np.ndarray]) -> float:
    """Pooled APS over all valid residues (probabilities used directly). NaN if no positives."""
    y, p = _pool_valid(preds, labels)
    if y.size == 0 or y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(average_precision_score(y, p))


def auc_from_probs(preds: dict[str, np.ndarray], labels: dict[str, np.ndarray]) -> float:
    """Pooled AUC-ROC over valid residues. NaN if a single class is present."""
    y, p = _pool_valid(preds, labels)
    if y.size == 0 or y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(roc_auc_score(y, p))


def fmax_from_probs(preds: dict[str, np.ndarray], labels: dict[str, np.ndarray]) -> float:
    """Pooled F_max (max F1 over PR thresholds) over valid residues. NaN if no positives."""
    y, p = _pool_valid(preds, labels)
    if y.size == 0 or y.sum() == 0:
        return float("nan")
    precision, recall, _ = precision_recall_curve(y, p)
    denom = precision + recall
    with np.errstate(invalid="ignore"):
        f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
    return float(f1.max())


def interpolate_full_length(
    scores: np.ndarray, positions: np.ndarray | None, full_len: int
) -> np.ndarray:
    """Scatter embedded-position scores onto every FASTA position, filling gaps.

    The AMPLIFY (flair-bio) tokenizer drops ambiguous residues (B/J/O/U/X/Z), so a
    prediction track covers only the EMBEDDED positions. CAID scores every residue in
    the reference FASTA, so dropped positions must be filled. `positions` is the
    embedding→FASTA index map (`<id>_positions.npy`, 0-based); `scores` aligns with it.

    Filling is linear interpolation between the two nearest embedded neighbours
    (`np.interp`), which also clamps to the nearest value at the termini — exactly the
    "copy nearest at the N-/C-terminus" rule. When `positions is None` or already covers
    the full length 1:1 (chandar-lab models map ambiguous AAs to known tokens → no drop),
    this is an identity up to length alignment.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if full_len <= 0:
        return np.zeros(0, dtype=np.float64)
    if scores.size == 0:
        return np.zeros(full_len, dtype=np.float64)
    if positions is None or len(positions) != len(scores):
        # No (usable) position map: assume scores already align with the FASTA from the
        # start; pad/truncate defensively to full_len (edge-clamp on the pad).
        if len(scores) == full_len:
            return scores
        positions = np.arange(len(scores))
    positions = np.asarray(positions, dtype=np.float64)
    return np.interp(np.arange(full_len, dtype=np.float64), positions, scores)


def f1_threshold(preds: dict[str, np.ndarray], labels: dict[str, np.ndarray]) -> float:
    """Probability cutoff that maximises pooled F1 over all valid residues.

    CAID scores a continuous propensity AND a binary state per residue. We submit both, so we
    calibrate the binary threshold on held-out CAID2 (the same set/ensemble used for sigma).
    Returns 0.5 when no positives exist.
    """
    y, p = _pool_valid(preds, labels)
    if y.size == 0 or y.sum() == 0:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y, p)
    if thresholds.size == 0:
        return 0.5
    denom = precision + recall
    with np.errstate(invalid="ignore"):
        f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
    # precision_recall_curve returns len(thresholds) == len(f1) - 1 (last point has no
    # threshold); pick the threshold maximising F1 among those that have one.
    return float(thresholds[int(np.argmax(f1[:-1]))])


def calibrate_sigma(
    preds: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    sigma_grid: tuple[float, ...] = DEFAULT_SIGMA_GRID,
    mode: str = "nearest",
) -> tuple[float, dict[float, float]]:
    """Grid-search the smoothing width that maximizes pooled APS.

    `preds` should be the **ensemble** probabilities on the calibration set (CAID2),
    `labels` the matching CAID2 labels for the task. Returns (best_sigma, {sigma: APS}).
    Ties and all-NaN grids fall back to sigma=0 (no smoothing).
    """
    scores: dict[float, float] = {}
    for s in sigma_grid:
        scores[float(s)] = aps_from_probs(smooth_predictions(preds, s, mode=mode), labels)

    finite = {s: v for s, v in scores.items() if not np.isnan(v)}
    if not finite:
        return 0.0, scores
    best = max(finite, key=lambda s: (finite[s], -s))  # max APS; prefer less smoothing on ties
    return best, scores
