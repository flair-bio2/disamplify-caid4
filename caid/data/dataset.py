"""
ProteinDataset: loads AMPLIFY features (from a FeatureCache) + HDF5 labels.

Feature loading is entirely delegated to FeatureBuilder / FeatureCache.
Labels are loaded per-protein from HDF5 at construction time; __getitem__ is
a pure list lookup with O(1) memmap slices for features.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from caid.features.builder import FeatureBuilder, FeatureCache, build_feature_cache, make_feature_builder
from caid.data.manifest import SampleRecord, coerce_sample_records
from caid.tasks import BINARY_TASKS, CONTINUOUS_TASKS, MULTICLASS_TASKS, PROTEIN_LEVEL_TASKS

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ID mapping
# ---------------------------------------------------------------------------

def build_dp_to_uniprot(disprot_json: str | Path) -> dict[str, str]:
    """Parse disprot_full.json and return {disprot_id: uniprot_acc}."""
    with open(disprot_json) as fh:
        data = json.load(fh)
    proteins = data if isinstance(data, list) else data.get("data", [])
    return {p["disprot_id"]: p["acc"] for p in proteins if p.get("disprot_id") and p.get("acc")}


# ---------------------------------------------------------------------------
# Label loading
# ---------------------------------------------------------------------------

def _fit_length(arr: np.ndarray, seq_len: int) -> np.ndarray:
    """Truncate or pad a per-residue array to seq_len (pad with −1 or NaN)."""
    if len(arr) >= seq_len:
        return arr[:seq_len]
    fill = np.nan if arr.dtype.kind == "f" else -1
    return np.concatenate([arr, np.full(seq_len - len(arr), fill, dtype=arr.dtype)])


def _align_to_positions(arr: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Align a full-length residue label array to embedding rows via original positions."""
    fill = np.nan if arr.dtype.kind == "f" else -1
    out = np.full(len(positions), fill, dtype=arr.dtype)
    valid = (positions >= 0) & (positions < len(arr))
    out[valid] = arr[positions[valid]]
    return out


def _default_label(task: str, seq_len: int) -> np.ndarray:
    if task in PROTEIN_LEVEL_TASKS:
        return np.array([-1], dtype=np.int8)
    if task in CONTINUOUS_TASKS:
        return np.full(seq_len, np.nan, dtype=np.float32)
    if task in BINARY_TASKS:
        return np.full(seq_len, -1, dtype=np.int8)
    if task in MULTICLASS_TASKS:
        return np.full(seq_len, -1, dtype=np.int16)
    raise ValueError(f"Unknown task: {task}")


def _load_labels(
    uid: str,
    h5_handles: list[h5py.File],
    positions: np.ndarray,
    active_tasks: list[str],
) -> dict[str, np.ndarray]:
    labels: dict[str, np.ndarray] = {}
    seq_len = len(positions)
    for task in active_tasks:
        arr = _default_label(task, seq_len)
        for h5 in h5_handles:
            if uid not in h5 or task not in h5[uid]:
                continue
            raw = h5[uid][task][:]
            arr = raw if task in PROTEIN_LEVEL_TASKS else _align_to_positions(raw, positions)
            break

        labels[task] = arr
    return labels


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class ProteinDataset(Dataset):
    """
    Parameters
    ----------
    prot_ids      : ordered list of sample records or legacy DisProt DP* IDs
    cache         : FeatureCache (memmap of pre-assembled features + extras)
    h5_paths      : HDF5 label files (one per label source) — for training the
                    disprot_train__*.h5 variant; for val/test caid{2,3}_v2025.h5.
                    Looked up by record.label_id (UniProt acc).
    dp_to_uniprot : {disprot_id: uniprot_id} for HDF5 key lookup
    active_tasks  : task names to load labels for
    """

    def __init__(
        self,
        prot_ids: list[str] | list[SampleRecord],
        cache: FeatureCache,
        h5_paths: list[str | Path],
        dp_to_uniprot: dict[str, str],
        active_tasks: list[str],
        training: bool = False,
        max_window_len: int | None = None,
        deterministic_windows: bool = False,
    ) -> None:
        records = coerce_sample_records(prot_ids, dp_to_uniprot)

        log.info("Building dataset: %d proteins", len(records))

        h5_handles = [h5py.File(p, "r") for p in h5_paths]
        try:
            self._cache = cache
            self._feat_indices: list[tuple[int, int]] = []  # (start, end) residue offsets
            self._window_indices: list[tuple[int, int, int]] = []  # (protein_idx, window_start, window_end)
            self._label_items: list[dict[str, torch.Tensor]] = []
            self._training = bool(training)
            self._max_window_len = int(max_window_len or 0)
            self._deterministic_windows = bool(deterministic_windows)

            for i, record in enumerate(records):
                s, e = int(cache.offsets[i]), int(cache.offsets[i + 1])
                seq_len = e - s
                self._feat_indices.append((s, e))
                protein_idx = len(self._feat_indices) - 1
                if cache.positions is not None:
                    positions = np.asarray(cache.positions[s:e], dtype=np.int64)
                else:
                    positions = np.arange(seq_len, dtype=np.int64)

                labels = _load_labels(record.label_id, h5_handles, positions, active_tasks)

                self._label_items.append(
                    {f"labels_{t}": torch.from_numpy(labels[t].copy()) for t in active_tasks}
                )

                if self._deterministic_windows and self._max_window_len > 0 and seq_len > self._max_window_len:
                    for start in range(0, seq_len, self._max_window_len):
                        self._window_indices.append((protein_idx, start, min(start + self._max_window_len, seq_len)))
                else:
                    self._window_indices.append((protein_idx, 0, seq_len))
        finally:
            for h in h5_handles:
                h.close()

        log.info("Dataset ready: %d proteins loaded, %d examples.", len(records), len(self._window_indices))

    def __len__(self) -> int:
        return len(self._window_indices)

    def valid_indices_for_task(self, task: str) -> list[int]:
        """Return example indices whose protein has at least one valid label for `task`."""
        key = f"labels_{task}"
        if not self._label_items or key not in self._label_items[0]:
            raise KeyError(f"Task labels not loaded: {task}")

        indices: list[int] = []
        for example_idx, (protein_idx, ws, we) in enumerate(self._window_indices):
            labels = self._label_items[protein_idx][key]
            if labels.shape != torch.Size([1]):
                labels = labels[ws:we]
            if torch.is_floating_point(labels):
                valid = ~torch.isnan(labels)
            else:
                valid = labels != -1
            if bool(valid.any()):
                indices.append(example_idx)
        return indices

    def _window_bounds(self, seq_len: int) -> tuple[int, int]:
        if not self._training or self._max_window_len <= 0 or seq_len <= self._max_window_len:
            return 0, seq_len
        start = int(torch.randint(0, seq_len - self._max_window_len + 1, (1,)).item())
        return start, start + self._max_window_len

    def __getitem__(self, idx: int) -> dict[str, Any]:
        protein_idx, ws, we = self._window_indices[idx]
        s, e = self._feat_indices[protein_idx]
        seq_len = e - s
        if self._training:
            ws, we = self._window_bounds(seq_len)
        fs, fe = s + ws, s + we

        # O(1) memmap slices — no disk I/O if the OS has the pages hot.
        # Training may randomly crop long proteins; validation can tile deterministically.
        labels = self._label_items[protein_idx]
        item: dict[str, Any] = {
            "features": torch.from_numpy(np.array(self._cache.features[fs:fe])),
        }
        for key, value in labels.items():
            item[key] = value if value.shape == torch.Size([1]) else value[ws:we]
        for key, arr in self._cache.extras.items():
            item[key] = torch.from_numpy(np.array(arr[fs:fe]))
        return item


def task_valid_subset(dataset: ProteinDataset, task: str) -> Subset:
    """Filter a dataset to examples with at least one valid label for `task`."""
    indices = dataset.valid_indices_for_task(task)
    if not indices:
        raise ValueError(f"No training examples with valid labels for task={task}")
    return Subset(dataset, indices)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_datasets(
    cfg,
    splits: dict[str, list[str] | list[SampleRecord]],
    dp_to_uniprot: dict[str, str],
    split_suffix: str = "",
) -> tuple[ProteinDataset, ProteinDataset]:
    """
    Build train and val ProteinDatasets from a resolved Hydra config.

    split_suffix namespaces the feature-cache split ("train"/"val" → "train_<sfx>"/
    "val_<sfx>") so rosters that differ from the default downstream roster (e.g. a
    per-aux-task Phase-1 study) get their own cache instead of colliding on the
    shared "train"/"val" cache dir.

    Training labels come from cfg.data.h5_files (the disprot_train__*.h5 variant).
    Validation labels come from cfg.data.val_h5 (caid2_v2025.h5) — regenerated by
    the CAID reference method, same acc-keyed layout, so val loads via the same
    HDF5 path as training. The old official-FASTA reference path is retired
    (labels are now built by the exact reference logic; see
    docs/REFACTOR_DISPROT_LABELS.md). Both keys are looked up by record.label_id.

    Feature caches are built lazily on first call for a given (feature_config, split)
    pair and reused on subsequent calls. Cache files live under cfg.paths.caches.
    """
    builder = make_feature_builder(cfg, cfg.paths.embeddings)
    train_h5 = [Path(cfg.paths.processed) / fn for fn in cfg.data.h5_files]
    val_h5 = [Path(cfg.paths.processed) / cfg.data.val_h5]
    active_tasks = list(cfg.data.active_tasks)
    base_cache_dir = Path(cfg.paths.caches)
    random_train_windows = bool(cfg.train.get("random_train_windows", False))
    train_window_len = int(cfg.train.get("train_window_len", 0) or 0)
    deterministic_val_windows = bool(cfg.train.get("deterministic_val_windows", False))
    val_window_len = int(cfg.train.get("val_window_len", 0) or train_window_len or 0)

    train_records = coerce_sample_records(splits["train"], dp_to_uniprot)
    val_records = coerce_sample_records(splits["val"], dp_to_uniprot)
    train_ids = [record.sample_id for record in train_records]
    val_ids = [record.sample_id for record in val_records]

    sfx = f"_{split_suffix}" if split_suffix else ""
    train_cache = build_feature_cache(builder, train_ids, base_cache_dir, split=f"train{sfx}")
    val_cache = build_feature_cache(builder, val_ids, base_cache_dir, split=f"val{sfx}")

    common = dict(dp_to_uniprot=dp_to_uniprot, active_tasks=active_tasks)
    return (
        ProteinDataset(
            prot_ids=train_records,
            cache=train_cache,
            h5_paths=train_h5,
            training=random_train_windows,
            max_window_len=train_window_len,
            **common,
        ),
        ProteinDataset(
            prot_ids=val_records,
            cache=val_cache,
            h5_paths=val_h5,
            deterministic_windows=deterministic_val_windows,
            max_window_len=val_window_len,
            **common,
        ),
    )
