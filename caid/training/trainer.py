"""
CAIDTrainer: HF Trainer subclass that overrides compute_loss for multi-task training.

Task weights come from cfg.loss.task_weights (dict: task_name → float).
Defaults to 1.0 for all tasks.

Optuna integration: build_trainer() is called once per Optuna trial from sweep.py,
with hp overrides applied to cfg before the call.
"""

from __future__ import annotations

from typing import Any

import torch
from transformers import Trainer, TrainingArguments

from omegaconf import OmegaConf

from caid.losses import make_aux_losses, make_primary_loss
from caid.tasks import CONTINUOUS_TASKS, MULTICLASS_TASKS, PRIMARY_TASKS, PROTEIN_LEVEL_TASKS
from caid.training.callbacks import LocalMetricsCallback, SmoothedOptunaPruningCallback, compute_config_hash


_DEFAULT_EVAL_EVERY_STEPS = 250


class CAIDTrainer(Trainer):
    """
    Overrides compute_loss to apply the per-task weighted multi-task loss.
    """

    def __init__(self, *args, primary_loss, aux_losses, task_weights, active_tasks, **kwargs):
        super().__init__(*args, **kwargs)
        self.primary_loss_fn = primary_loss
        self.aux_loss_fns: dict[str, Any] = aux_losses
        self.task_weights: dict[str, float] = task_weights
        self.active_tasks = active_tasks
        self._task_loss_accum: dict[str, float] = {}
        self._task_loss_steps: int = 0

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(inputs)

        total_loss = torch.tensor(0.0, device=next(model.parameters()).device)

        for task in PRIMARY_TASKS:
            if task not in outputs:
                continue
            label_key = f"labels_{task}"
            if label_key not in inputs:
                continue
            logits = outputs[task]        # (B, L)
            targets = inputs[label_key]   # (B, L)
            w = self.task_weights.get(task, 1.0)
            task_loss = self.primary_loss_fn(logits, targets, weight=w)
            total_loss = total_loss + task_loss
            self._task_loss_accum[task] = self._task_loss_accum.get(task, 0.0) + task_loss.item()

        for task, loss_fn in self.aux_loss_fns.items():
            if task not in outputs:
                continue
            label_key = f"labels_{task}"
            if label_key not in inputs:
                continue
            logits = outputs[task]
            targets = inputs[label_key]
            w = self.task_weights.get(task, 1.0)

            if task in MULTICLASS_TASKS:
                task_loss = loss_fn(logits.unsqueeze(-1) if logits.dim() == 2 else logits, targets, weight=w)
            elif task in PROTEIN_LEVEL_TASKS:
                task_loss = loss_fn(logits, targets.squeeze(-1), weight=w)
            else:
                task_loss = loss_fn(logits, targets, weight=w)
            total_loss = total_loss + task_loss
            self._task_loss_accum[task] = self._task_loss_accum.get(task, 0.0) + task_loss.item()

        self._task_loss_steps += 1
        return (total_loss, outputs) if return_outputs else total_loss

    def log(self, logs: dict, start_time: float | None = None) -> None:
        # Flush per-task loss averages alongside the regular loss log
        if self._task_loss_steps > 0 and "loss" in logs and "eval_loss" not in logs:
            for task, accum in self._task_loss_accum.items():
                logs[f"loss/{task}"] = round(accum / self._task_loss_steps, 4)
            self._task_loss_accum = {}
            self._task_loss_steps = 0
        super().log(logs, start_time)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """
        Override to collect per-task logits and labels for compute_metrics.

        Returns padded (B, L) tensors per task. HF Trainer concatenates batches
        along axis 0; compute_metrics masks out -1 padding positions itself.
        """
        with torch.no_grad():
            loss, outputs = self.compute_loss(model, inputs, return_outputs=True)

        if prediction_loss_only:
            return loss, None, None

        preds = []
        labels = []
        for task in self.active_tasks:
            if task not in outputs:
                continue
            label_key = f"labels_{task}"
            if label_key not in inputs:
                continue
            preds.append(outputs[task].cpu().float())   # (B, L) or (B,)
            labels.append(inputs[label_key].cpu())      # (B, L) or (B, 1)

        return loss, tuple(preds) if preds else None, tuple(labels) if labels else None


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_trainer(
    cfg,
    model: torch.nn.Module,
    train_ds,
    val_ds,
    compute_metrics=None,
    collator=None,
    phase: int | None = None,
    task: str | None = None,
    parent_trunk_hash: str = "scratch",
    optuna_trial=None,
    optuna_metric_key: str | None = None,
) -> CAIDTrainer:
    """
    Build a CAIDTrainer from a Hydra config.

    Called once per Optuna trial (with hp overrides already applied to cfg).

    Parameters
    ----------
    phase             : 1 or 2 (or None for legacy single-phase runs)
    task              : active primary task name in Phase 2 (None for Phase 1)
    parent_trunk_hash : hash of the Phase-1 trunk used to initialise this run
    """
    # Apply phase2_freeze_trunk before creating the optimizer
    if cfg.train.get("phase2_freeze_trunk", False) and hasattr(model, "freeze_trunk"):
        model.freeze_trunk()

    trainer_kwargs = dict(cfg.trainer)
    # n1/n2 override num_train_epochs via max_steps (HF: max_steps > 0 takes priority)
    n_steps = cfg.train.get("n1", 0) if phase == 1 else cfg.train.get("n2", 0)
    if n_steps and n_steps > 0:
        trainer_kwargs["max_steps"] = int(n_steps)

    # Cap eval/save to a fixed STEP interval whenever max_steps is set and the config
    # is in (default) epoch-eval mode — BOTH phases. With eval_strategy=epoch, evals
    # fire once per epoch and epochs = n_steps · real_batch / |train_ds|, which explodes
    # for high n_steps / large batch / small task-valid subsets (e.g. linker, 224 ex →
    # hundreds of evals at n1=5000, eval-dominating the trial). Step-based eval bounds it
    # to ~n_steps/interval (≤ epoch frequency for every dataset/batch in this sweep), so
    # high-n trials stay tractable. An explicit eval_strategy=steps (e.g. the pruning
    # test's eval_steps override) is respected, not clobbered.
    if n_steps and n_steps > 0 and trainer_kwargs.get("eval_strategy") == "epoch":
        interval = max(1, min(int(cfg.train.get("eval_every_steps", _DEFAULT_EVAL_EVERY_STEPS)), int(n_steps)))
        trainer_kwargs["eval_strategy"] = "steps"
        trainer_kwargs["save_strategy"] = "steps"
        trainer_kwargs["eval_steps"] = interval
        trainer_kwargs["save_steps"] = interval

    training_args = TrainingArguments(**trainer_kwargs)

    primary_loss = make_primary_loss(cfg)
    aux_losses = make_aux_losses(cfg)
    task_weights = dict(cfg.loss.get("task_weights", {}))
    active_tasks = list(cfg.data.active_tasks)

    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    config_hash = compute_config_hash(cfg_dict)
    logs_root = cfg.paths.logs
    local_cb = LocalMetricsCallback(
        config_hash=config_hash,
        logs_root=logs_root,
        cfg_dict=cfg_dict,
        phase=phase,
        task=task,
        parent_trunk_hash=parent_trunk_hash,
    )
    callbacks = [local_cb]

    pruning_cfg = cfg.train.get("optuna_pruning", {})
    if optuna_trial is not None and optuna_metric_key and pruning_cfg.get("enabled", False):
        callbacks.append(
            SmoothedOptunaPruningCallback(
                trial=optuna_trial,
                metric_key=optuna_metric_key,
                smoothing_window=pruning_cfg.get("smoothing_window", 3),
                grace_evals=pruning_cfg.get("grace_evals", 5),
                prune_patience=pruning_cfg.get("patience", 2),
            )
        )

    return CAIDTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=callbacks,
        primary_loss=primary_loss,
        aux_losses=aux_losses,
        task_weights=task_weights,
        active_tasks=active_tasks,
    )
