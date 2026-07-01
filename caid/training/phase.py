"""
Phase-gate helpers for the two-phase bank sweep.

All per-task Phase-1 bank studies finish
  → select_bank.py  writes PHASE1_BANK_DONE.json   (one winner per bank task)
  → extract_bank.py writes BANK_EMBEDDINGS_DONE.json (one emb dir per distinct trunk)
Phase-2 workers poll for BOTH markers before joining their per-task studies.

PHASE1_BANK_DONE.json schema:
  {
    "bank_hash": str,                # 8-char hash of the sorted per-task hashes
    "bank": {                        # one entry per bank task
      "<task>": {
        "trunk_path": str,           # absolute path to bank/<task>/trunk.pt
        "hash": str,                 # 8-char config hash of the winning trial
        "params": dict,              # Optuna params needed to rebuild the trunk
        "value": float               # winning trial objective
      }, ...
    }
  }

BANK_EMBEDDINGS_DONE.json schema:
  {
    "bank_hash": str,
    "dirs": [str, ...],              # sorted distinct bank_<hash>/ embedding dirs
    "task_to_dir": {"<task>": str}   # which dir each bank task maps to (traceability)
  }
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

from caid.training.naming import phase1_checkpoint_dir


def _atomic_write_json(path: Path, payload: dict) -> None:
    """Write JSON via a temp file + atomic rename.

    A concurrent reader either sees the old file or the fully written new one —
    never a half-written file. Critical at the Phase-1 barrier where many workers
    may write the gate while others read it (a partial read would crash a worker).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp, path)   # atomic on the same filesystem
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


_POLL_INTERVAL = 10.0   # seconds between phase-gate polls
_MAX_WAIT = 7200        # 2 hours — generous; Phase 1 takes time


# ---------------------------------------------------------------------------
# Phase-1 bank gate (PHASE1_BANK_DONE.json)
# ---------------------------------------------------------------------------

def phase1_bank_done_path(cfg) -> Path:
    return phase1_checkpoint_dir(cfg) / "PHASE1_BANK_DONE.json"


def is_phase1_bank_done(cfg) -> bool:
    return phase1_bank_done_path(cfg).exists()


def write_phase1_bank_done(cfg, bank_hash: str, bank: dict) -> None:
    _atomic_write_json(phase1_bank_done_path(cfg), {"bank_hash": bank_hash, "bank": bank})


def read_phase1_bank_done(cfg) -> dict:
    with open(phase1_bank_done_path(cfg)) as fh:
        return json.load(fh)


def wait_for_phase1_bank(cfg) -> dict:
    """Block until PHASE1_BANK_DONE.json exists, then return its contents."""
    _wait(phase1_bank_done_path(cfg), "Phase-1 bank gate", "select_bank.py")
    return read_phase1_bank_done(cfg)


# ---------------------------------------------------------------------------
# Bank embeddings gate (BANK_EMBEDDINGS_DONE.json)
# ---------------------------------------------------------------------------

def bank_embeddings_done_path(cfg) -> Path:
    return phase1_checkpoint_dir(cfg) / "BANK_EMBEDDINGS_DONE.json"


def is_bank_embeddings_done(cfg) -> bool:
    return bank_embeddings_done_path(cfg).exists()


def write_bank_embeddings_done(cfg, bank_hash: str, dirs: list[str], task_to_dir: dict) -> None:
    _atomic_write_json(
        bank_embeddings_done_path(cfg),
        {"bank_hash": bank_hash, "dirs": dirs, "task_to_dir": task_to_dir},
    )


def read_bank_embeddings_done(cfg) -> dict:
    with open(bank_embeddings_done_path(cfg)) as fh:
        return json.load(fh)


def wait_for_bank_embeddings(cfg) -> dict:
    """Block until BANK_EMBEDDINGS_DONE.json exists, then return its contents."""
    _wait(bank_embeddings_done_path(cfg), "bank embeddings gate", "extract_bank.py")
    return read_bank_embeddings_done(cfg)


# ---------------------------------------------------------------------------

def _wait(marker: Path, label: str, producer: str) -> None:
    elapsed = 0.0
    while not marker.exists():
        if elapsed >= _MAX_WAIT:
            raise RuntimeError(
                f"Waited >{_MAX_WAIT}s for {label} ({marker}). "
                f"Either the producing step is still running or {producer} was not invoked."
            )
        time.sleep(_POLL_INTERVAL)
        elapsed += _POLL_INTERVAL
