"""
LocalMetricsCallback: writes per-epoch metrics to a JSON Lines file on scratch.

Layout:
  $SCRATCH/caid2026/logs/runs/<config_hash>/
    metrics.jsonl   — one JSON record per logged event (val eval or train step)
    config.yaml     — full resolved Hydra config snapshot (written at train start)

Record schema:
  {"config_hash": str, "phase": int|null, "task": str|null, "parent_trunk_hash": str,
   "epoch": float, "step": int, "split": "val"|"train", **metrics}

The config_hash is the primary key linking a record to its full config.
Recover the config with:
  yaml.safe_load(open(f"{logs_root}/runs/{hash}/config.yaml"))
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments


def compute_config_hash(cfg_dict: dict) -> str:
    """Stable 8-char SHA256 prefix of the canonical JSON serialisation of cfg."""
    canonical = json.dumps(cfg_dict, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:8]


class LocalMetricsCallback(TrainerCallback):
    """
    Parameters
    ----------
    config_hash : 8-char hex string identifying this run's config
    logs_root   : $SCRATCH/caid2026/logs  (parent of runs/)
    cfg_dict    : full resolved config dict — written once to config.yaml
    """

    def __init__(
        self,
        config_hash: str,
        logs_root: str | Path,
        cfg_dict: dict,
        phase: int | None = None,
        task: str | None = None,
        parent_trunk_hash: str = "scratch",
    ) -> None:
        self.config_hash = config_hash
        self.phase = phase
        self.task = task
        self.parent_trunk_hash = parent_trunk_hash
        self.run_dir = Path(logs_root) / "runs" / config_hash
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.run_dir / "metrics.jsonl"
        self._cfg_dict = cfg_dict
        self._train_loss_buffer: float | None = None

    # ------------------------------------------------------------------
    def on_train_begin(self, args, state, control, **kwargs):
        config_path = self.run_dir / "config.yaml"
        if not config_path.exists():
            with open(config_path, "w") as fh:
                yaml.dump(self._cfg_dict, fh, default_flow_style=False, sort_keys=True)

    def on_log(self, args, state: TrainerState, control, logs: dict | None = None, **kwargs):
        if logs is None:
            return
        # Capture train loss from step-level logs (HF Trainer logs it as "loss")
        if "loss" in logs and "eval_loss" not in logs:
            self._train_loss_buffer = logs["loss"]

    def on_evaluate(self, args, state: TrainerState, control, metrics: dict | None = None, **kwargs):
        if metrics is None:
            return
        record: dict[str, Any] = {
            "config_hash": self.config_hash,
            "phase": self.phase,
            "task": self.task,
            "parent_trunk_hash": self.parent_trunk_hash,
            "epoch": state.epoch,
            "step": state.global_step,
            "split": "val",
        }
        # Strip the "eval_" prefix HF Trainer adds to all metric keys
        for k, v in metrics.items():
            clean_key = k[len("eval_"):] if k.startswith("eval_") else k
            record[clean_key] = v
        # Attach most recent train loss if available
        if self._train_loss_buffer is not None:
            record["train_loss"] = self._train_loss_buffer

        self._append(record)

    # ------------------------------------------------------------------
    def _append(self, record: dict) -> None:
        with open(self.jsonl_path, "a") as fh:
            fh.write(json.dumps(record, default=str) + "\n")


class SmoothedOptunaPruningCallback(TrainerCallback):
    """Report smoothed eval metrics to Optuna and prune conservatively."""

    def __init__(
        self,
        trial,
        metric_key: str,
        smoothing_window: int = 3,
        grace_evals: int = 5,
        prune_patience: int = 2,
    ) -> None:
        self.trial = trial
        self.metric_key = metric_key
        self.smoothing_window = max(1, int(smoothing_window))
        self.grace_evals = max(0, int(grace_evals))
        self.prune_patience = max(1, int(prune_patience))
        self._values: list[float] = []
        self._eval_idx = 0
        self._consecutive_prune_signals = 0

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: dict | None = None,
        **kwargs,
    ):
        if metrics is None:
            return

        value = _metric_value(metrics, self.metric_key)
        if value is None:
            return

        self._eval_idx += 1
        self._values.append(float(value))
        window = self._values[-self.smoothing_window :]
        smoothed = sum(window) / len(window)
        self.trial.report(smoothed, step=self._eval_idx)

        self.trial.set_user_attr("last_raw_metric", float(value))
        self.trial.set_user_attr("last_smoothed_metric", smoothed)
        self.trial.set_user_attr("last_pruning_eval_idx", self._eval_idx)

        if self._eval_idx < self.grace_evals:
            self._consecutive_prune_signals = 0
            return
        if state is not None and state.max_steps and state.global_step >= state.max_steps:
            self._consecutive_prune_signals = 0
            return

        if self.trial.should_prune():
            self._consecutive_prune_signals += 1
        else:
            self._consecutive_prune_signals = 0

        if self._consecutive_prune_signals >= self.prune_patience:
            import optuna

            raise optuna.TrialPruned(
                f"Pruned after {self._eval_idx} evals: "
                f"{self.metric_key} raw={float(value):.6g}, smoothed={smoothed:.6g}"
            )


def _metric_value(metrics: dict, metric_key: str) -> float | None:
    candidates = _metric_key_candidates(metric_key)
    for key in candidates:
        if key in metrics:
            value = metrics[key]
            try:
                return float(value)
            except (TypeError, ValueError):
                return None
    return None


def _metric_key_candidates(metric_key: str) -> list[str]:
    candidates = [metric_key]
    if metric_key.startswith("eval/"):
        tail = metric_key[len("eval/") :]
        candidates.extend([f"eval_{tail}", f"eval/{tail}"])
        if tail.endswith("_aps"):
            task = tail[: -len("_aps")]
            candidates.append(f"eval_{task}/aps")
    elif metric_key.startswith("eval_"):
        tail = metric_key[len("eval_") :]
        candidates.append(f"eval/{tail}")
        if tail.endswith("_aps"):
            task = tail[: -len("_aps")]
            candidates.append(f"eval_{task}/aps")
    return list(dict.fromkeys(candidates))
