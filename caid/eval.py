"""
Evaluation metrics mirroring the official CAID evaluator.

All functions accept numpy arrays and return scalar floats or dicts.
Used as compute_metrics in the HF Trainer and for final reporting.

Primary metric: APS (Average Precision Score).
Secondary: AUC-ROC, F_max (max F1 on PR curve).

compute_metrics(eval_pred) is the HF Trainer-compatible entry point.
It receives an EvalPrediction with .predictions and .label_ids.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from caid.tasks import CONTINUOUS_TASKS, MULTICLASS_TASKS, PRIMARY_TASKS, PROTEIN_LEVEL_TASKS


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -88.0, 88.0)))


def _valid_mask(labels: np.ndarray) -> np.ndarray:
    """Mask out unknown sentinel (-1) and HF batch-padding sentinel (-100)."""
    return (labels != -1) & (labels != -100)


def compute_aps(logits: np.ndarray, labels: np.ndarray) -> float:
    """APS for a single binary task. Skips -1 / -100 labels."""
    valid = _valid_mask(labels)
    if valid.sum() == 0 or labels[valid].sum() == 0:
        return float("nan")
    probs = _sigmoid(logits[valid])
    return float(average_precision_score(labels[valid], probs))


def compute_auc(logits: np.ndarray, labels: np.ndarray) -> float:
    """AUC-ROC for a single binary task. Skips -1 / -100 labels."""
    valid = _valid_mask(labels)
    if valid.sum() == 0 or labels[valid].sum() == 0 or labels[valid].sum() == valid.sum():
        return float("nan")
    probs = _sigmoid(logits[valid])
    return float(roc_auc_score(labels[valid], probs))


def compute_fmax(logits: np.ndarray, labels: np.ndarray) -> float:
    """F_max: maximum F1 score over all PR thresholds. Skips -1 / -100 labels."""
    valid = _valid_mask(labels)
    if valid.sum() == 0 or labels[valid].sum() == 0:
        return float("nan")
    probs = _sigmoid(logits[valid])
    lv = labels[valid]
    precision, recall, _ = precision_recall_curve(lv, probs)
    denom = precision + recall
    with np.errstate(invalid="ignore"):
        f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
    return float(f1.max())


def evaluate_task(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Return {aps, auc, fmax} for one binary task."""
    return {
        "aps": compute_aps(logits, labels),
        "auc": compute_auc(logits, labels),
        "fmax": compute_fmax(logits, labels),
    }


# ---------------------------------------------------------------------------
# HF Trainer compute_metrics
# ---------------------------------------------------------------------------

def aggregate_seeds(results: list[dict[str, float]]) -> dict[str, float]:
    """
    Aggregate per-seed metric dicts into mean ± std.

    Parameters
    ----------
    results : list of dicts returned by compute_metrics, one per seed

    Returns
    -------
    Flat dict with "<key>/mean" and "<key>/std" for every key present
    in all input dicts.
    """
    keys = results[0].keys()
    out: dict[str, float] = {}
    for k in keys:
        vals = np.array([r[k] for r in results if not np.isnan(r.get(k, float("nan")))])
        out[f"{k}/mean"] = float(np.mean(vals)) if len(vals) else float("nan")
        out[f"{k}/std"]  = float(np.std(vals))  if len(vals) > 1 else float("nan")
    return out


def make_compute_metrics(active_tasks: list[str]):
    """
    Returns a compute_metrics function compatible with HF Trainer.

    The Trainer passes an EvalPrediction with:
      .predictions : tuple of arrays, one per active task (same order)
      .label_ids   : tuple of arrays, one per active task (same order)

    We only compute CAID metrics for the 5 primary binary tasks.
    """
    primary_tasks = [t for t in PRIMARY_TASKS if t in active_tasks]

    def compute_metrics(eval_pred) -> dict[str, float]:
        predictions, label_ids = eval_pred.predictions, eval_pred.label_ids

        # predictions/label_ids may be arrays or tuples — normalise
        if isinstance(predictions, np.ndarray):
            predictions = [predictions]
            label_ids = [label_ids]

        # Build task → index mapping
        task_to_idx = {t: i for i, t in enumerate(active_tasks)}

        results: dict[str, float] = {}
        for task in primary_tasks:
            idx = task_to_idx.get(task)
            if idx is None:
                continue
            logits = predictions[idx].ravel()
            labels = label_ids[idx].ravel()
            m = evaluate_task(logits, labels)
            for metric, val in m.items():
                results[f"{task}/{metric}"] = val

        # Primary aggregate: mean APS over primary tasks (ignoring NaN)
        aps_vals = [results[f"{t}/aps"] for t in primary_tasks if f"{t}/aps" in results]
        aps_vals = [v for v in aps_vals if not np.isnan(v)]
        results["mean_aps"] = float(np.mean(aps_vals)) if aps_vals else float("nan")

        return results

    return compute_metrics


# ---------------------------------------------------------------------------
# Auxiliary compute_metrics (Phase-1 bank studies for aux representation tasks)
# ---------------------------------------------------------------------------

def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def _spearman(p: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation, NaN if undefined (degenerate / constant input)."""
    if len(y) < 2 or np.unique(y).size < 2 or np.unique(p).size < 2:
        return float("nan")
    from scipy.stats import spearmanr  # scipy is a scikit-learn dependency

    rho = spearmanr(p, y).correlation
    return float(rho) if rho == rho else float("nan")


def make_aux_compute_metrics(task: str):
    """compute_metrics for a single auxiliary Phase-1 bank study.

    Selection metric per aux family (docs/SWEEP_BANK_DESIGN.md §6):
      chezod_z / plddt / rsa  → Spearman rho (scale-free)   key "<task>/spearman"
      elm_motif_class         → motif-vs-background AUPRC    key "<task>/auprc"
      llps_driver             → protein-level APS            key "<task>/aps"

    Masks both label sentinels: -1 (collator intra-batch pad / unknown) and -100
    (HF cross-batch padding), plus NaN for continuous targets.
    """
    def compute_metrics(eval_pred) -> dict[str, float]:
        predictions, label_ids = eval_pred.predictions, eval_pred.label_ids
        if isinstance(predictions, np.ndarray):
            predictions = (predictions,)
            label_ids = (label_ids,)
        preds = np.asarray(predictions[0])
        labels = np.asarray(label_ids[0])

        if task in CONTINUOUS_TASKS:
            p = preds.ravel().astype(np.float64)
            y = labels.ravel().astype(np.float64)
            valid = ~np.isnan(y) & (y != -100)
            return {f"{task}/spearman": _spearman(p[valid], y[valid])}

        if task in MULTICLASS_TASKS:
            n_classes = preds.shape[-1]
            p = preds.reshape(-1, n_classes)
            y = labels.ravel()
            valid = (y != -1) & (y != -100)
            if valid.sum() == 0:
                return {f"{task}/auprc": float("nan")}
            y_bin = (y[valid] > 0).astype(int)
            if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
                return {f"{task}/auprc": float("nan")}
            motif_score = 1.0 - _softmax(p[valid])[:, 0]  # P(any motif) = 1 - P(class 0)
            return {f"{task}/auprc": float(average_precision_score(y_bin, motif_score))}

        if task in PROTEIN_LEVEL_TASKS:
            p = preds.ravel().astype(np.float64)
            y = labels.ravel()
            valid = (y != -1) & (y != -100)
            if valid.sum() == 0 or y[valid].sum() == 0 or y[valid].sum() == valid.sum():
                return {f"{task}/aps": float("nan")}
            return {f"{task}/aps": float(average_precision_score(y[valid], _sigmoid(p[valid])))}

        raise ValueError(f"make_aux_compute_metrics: '{task}' is not an auxiliary task")

    return compute_metrics