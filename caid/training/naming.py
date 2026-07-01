"""Stable study and artifact names for shared-filesystem sweeps."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


# Trainer keys excluded from the experiment identity: paths/reporting that vary per
# run, and data-loading PERFORMANCE knobs that don't change the trials/model/data/metrics
# (so tweaking them — e.g. to relieve RAM/I/O — must NOT fork the study namespace and
# orphan a partially-complete sweep).
_VOLATILE_TRAINER_KEYS = {
    "output_dir", "report_to", "run_name",
    "dataloader_num_workers", "dataloader_pin_memory", "dataloader_prefetch_factor",
}


def experiment_slug(cfg) -> str:
    """Return a compact, stable namespace for one sweep configuration."""
    prefix = experiment_prefix(cfg)
    digest = _short_hash(_identity_payload(cfg))
    return f"{prefix}_{digest}"


def experiment_prefix(cfg) -> str:
    """Return the human-readable part of the experiment namespace."""
    model = _section_value(cfg, "model", "name", "model")
    trunk = _section_value(cfg, "trunk", "arch", "trunk")
    head = _section_value(cfg, "head", "arch", "head")
    feature = feature_tag(cfg)
    aux = aux_tag(cfg)
    return "_".join(_slug_part(v) for v in [model, trunk, head, feature, aux])


def phase1_base_slug(cfg) -> str:
    """Per-config base namespace shared by all per-task Phase-1 bank studies.

    Must NOT depend on the task, so every bank study and the bank/gate artifacts
    live under one directory (one bank per sweep config).
    """
    return f"p1_{experiment_slug(cfg)}"


def phase1_study_name(cfg, task: str) -> str:
    """Per-task Phase-1 study name (one single-task study per bank entry).

    The name is a pure function of the config digest: same config → same study
    (resumes), changed config → fresh study. No fuzzy "find a nearby journal"
    fallback — that silently merged trials from two different configs into one bank.
    """
    return f"{phase1_base_slug(cfg)}_{_slug_part(task)}"


def phase2_study_name(cfg, task: str, bank_hash: str) -> str:
    return f"p2_{experiment_slug(cfg)}_{_slug_part(task)}_{_slug_part(bank_hash)}"


def phase1_checkpoint_dir(cfg) -> Path:
    """Base checkpoint dir shared by all bank studies (gates + bank/<task>/ live here)."""
    return Path(cfg.paths.checkpoints) / phase1_base_slug(cfg)


def feature_tag(cfg) -> str:
    features = _as_dict(_get(cfg, "features", {}))
    return str(features.get("name") or features.get("layer_mode") or "features")


def aux_tag(cfg) -> str:
    aux = _as_dict(_get(cfg, "aux", {}))
    active = aux.get("active") or []
    return "_".join(str(x) for x in active) if active else "none"


def _identity_payload(cfg) -> dict[str, Any]:
    """Semantic fields that define an independent Optuna namespace."""
    sweep = _as_dict(_get(cfg, "sweep", {}))
    train = _as_dict(_get(cfg, "train", {}))
    trainer = _stable_trainer(_as_dict(_get(cfg, "trainer", {})))

    phase1_params = _as_dict(_as_dict(sweep.get("phase1", {})).get("params", {}))
    phase2_params = _as_dict(_as_dict(sweep.get("phase2", {})).get("params", {}))
    phase1_enabled = _positive(train.get("n1", 0))

    data = _as_dict(_get(cfg, "data", {}))
    data_identity = {
        "h5_files": data.get("h5_files"),
        "active_tasks": data.get("active_tasks"),
        "cluster_filter": data.get("cluster_filter"),
    }

    train_identity = {
        "phase1_enabled": phase1_enabled,
        "n1": "swept" if phase1_enabled and "n1" in phase1_params else train.get("n1", 0),
        "n2": "swept" if "n2" in phase2_params else train.get("n2", 0),
        "phase2_freeze_trunk": (
            "swept"
            if "phase2_freeze_trunk" in phase2_params
            else train.get("phase2_freeze_trunk", False)
        ),
        "random_train_windows": train.get("random_train_windows"),
        "train_window_len": train.get("train_window_len"),
        "deterministic_val_windows": train.get("deterministic_val_windows"),
        "val_window_len": train.get("val_window_len"),
    }

    return {
        "model": _as_dict(_get(cfg, "model", {})),
        "features": _as_dict(_get(cfg, "features", {})),
        "trunk": _as_dict(_get(cfg, "trunk", {})),
        "head": _as_dict(_get(cfg, "head", {})),
        "aux": _as_dict(_get(cfg, "aux", {})),
        "loss": _as_dict(_get(cfg, "loss", {})),
        "data": data_identity,
        "trainer": trainer,
        "train": train_identity,
        "sweep": sweep,
    }


def _stable_trainer(trainer: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in trainer.items() if k not in _VOLATILE_TRAINER_KEYS}


def _get(node, key: str, default: Any = None) -> Any:
    try:
        return node.get(key, default)
    except AttributeError:
        return default


def _section_value(cfg, section: str, key: str, default: str) -> str:
    node = _as_dict(_get(cfg, section, {}))
    return str(node.get(key) or default)


def _as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if OmegaConf.is_config(value):
        plain = OmegaConf.to_container(value, resolve=False)
    else:
        plain = value
    return plain if isinstance(plain, dict) else {}


def _positive(value: Any) -> bool:
    try:
        return float(value) > 0
    except (TypeError, ValueError):
        return bool(value)


def _short_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:10]


def _slug_part(value: Any, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", str(value)).strip("_").lower()
    return (slug or "x")[:max_len]
