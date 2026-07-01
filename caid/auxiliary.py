"""Auxiliary task registry and runtime config resolution."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

from omegaconf import open_dict

from caid.tasks import PRIMARY_TASKS


@dataclass(frozen=True)
class AuxTaskSpec:
    task: str
    h5_file: str
    loss: str
    default_weight: float = 1.0
    loss_kwargs: dict = field(default_factory=dict)


AUX_TASK_SPECS: dict[str, AuxTaskSpec] = {
    "chezod_z": AuxTaskSpec("chezod_z", "chezod.h5", "mse"),
    "plddt": AuxTaskSpec("plddt", "plddt_rsa.h5", "mse"),
    "rsa": AuxTaskSpec("rsa", "plddt_rsa.h5", "mse"),
    # foreground_weight=24 counteracts the ~4% motif / 96% background imbalance
    # so the CE loss doesn't collapse to predicting class 0 everywhere.
    "elm_motif_class": AuxTaskSpec("elm_motif_class", "elm.h5", "ce",
                                   loss_kwargs={"foreground_weight": 24.0}),
    "llps_driver": AuxTaskSpec("llps_driver", "llps.h5", "bce"),
}


def active_aux_tasks(cfg) -> list[str]:
    """Return validated auxiliary tasks from cfg.aux.active."""
    tasks = list(cfg.aux.get("active", []))
    unknown = [task for task in tasks if task not in AUX_TASK_SPECS]
    if unknown:
        raise ValueError(f"Unknown auxiliary task(s): {unknown}. Known: {sorted(AUX_TASK_SPECS)}")
    return tasks


def aux_tag(cfg) -> str:
    tasks = active_aux_tasks(cfg)
    return "_".join(tasks) if tasks else "none"


def prepare_runtime_cfg(cfg, include_aux: bool = True):
    """
    Return a copied config with data/loss fields derived from cfg.aux.active.

    Phase 1 uses include_aux=True. Phase 2 uses include_aux=False so the runtime
    model, dataset, and loss are primary-only while the caller may still keep the
    original config for study naming.
    """
    resolved = copy.deepcopy(cfg)
    tasks = active_aux_tasks(cfg) if include_aux else []
    # Base training label file(s) come from the config (the disprot_train__*.h5
    # variant selected for this run); aux task files are appended. Do NOT hardcode
    # a base file here — that would clobber the chosen training-label variant.
    base_h5 = list(cfg.data.get("h5_files", []))
    h5_files = list(dict.fromkeys(base_h5 + [AUX_TASK_SPECS[t].h5_file for t in tasks]))
    active_tasks = list(PRIMARY_TASKS) + tasks

    with open_dict(resolved):
        resolved.data.h5_files = h5_files
        resolved.data.active_tasks = active_tasks
        resolved.loss.aux_losses = {task: AUX_TASK_SPECS[task].loss for task in tasks}
        resolved.loss.aux_loss_kwargs = {task: dict(AUX_TASK_SPECS[task].loss_kwargs) for task in tasks}
        if not include_aux:
            resolved.aux.active = []
        for task in tasks:
            if task not in resolved.loss.task_weights:
                resolved.loss.task_weights[task] = AUX_TASK_SPECS[task].default_weight
    return resolved
