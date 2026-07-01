"""
Extract Phase-1 bank reps for all proteins.

After every bank study finishes and select_bank.py has promoted the winners,
run this (or let worker.py call extract_bank()) to forward every AMPLIFY
embedding through each distinct winning trunk and save the result.

Output: $SCRATCH/caid2026/embeddings/bank_<hash>/<prot_id>.npy
        shape (1, L, 640) fp16   (one dir per DISTINCT winning trunk)

Every Phase-2 trial uses the fixed f_combined feature, which folds these reps
into the learned layer weighted sum (FeatureBuilder.use_bank). The bank dirs and
the per-task mapping are recorded in BANK_EMBEDDINGS_DONE.json.

Usage (called automatically by worker.py at the Phase-1 barrier):
  python scripts/extract_bank.py [hydra overrides]
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from caid.features.builder import make_feature_builder
from caid.models.model import CAIDModel
from caid.training.naming import phase1_checkpoint_dir
from caid.training.phase import (
    is_bank_embeddings_done,
    is_phase1_bank_done,
    read_phase1_bank_done,
    write_bank_embeddings_done,
)

log = logging.getLogger(__name__)

_SIDECARS = ("_logits", "_surprisal", "_red", "_positions")
_LOCK_POLL = 10.0
_LOCK_TIMEOUT = 7200.0
_DONE_MARKER = ".done"
# A lock whose mtime is older than this with no .done marker is assumed orphaned
# by a dead/crashed worker and may be reclaimed. The live extractor heartbeats
# its lock every _HEARTBEAT_SECONDS so this only ever fires for a truly dead one.
_STALE_LOCK_SECONDS = 600.0
_HEARTBEAT_SECONDS = 120.0


# ---------------------------------------------------------------------------
# Public entry point (called by worker.py and the CLI)
# ---------------------------------------------------------------------------

def extract_bank(cfg: DictConfig) -> None:
    """Extract every distinct bank trunk's output for all proteins.

    Idempotent: exits immediately if BANK_EMBEDDINGS_DONE.json exists.
    Distributed-safe: workers race for per-trunk locks so all trunks are
    extracted in parallel. A worker that claims no trunk polls until all
    trunks are done, then writes the gate file (idempotent).
    """
    if not is_phase1_bank_done(cfg):
        raise RuntimeError("PHASE1_BANK_DONE.json not found — run select_bank.py first.")
    if is_bank_embeddings_done(cfg):
        log.info("Bank embeddings already extracted — skipping.")
        return

    from scripts.sweep import _apply_hp

    bank_done = read_phase1_bank_done(cfg)
    bank = bank_done["bank"]
    amp_emb_dir = Path(cfg.paths.embeddings)
    prot_ids = sorted(
        p.stem for p in amp_emb_dir.glob("*.npy")
        if not any(p.stem.endswith(s) for s in _SIDECARS)
    )

    # One emb dir per DISTINCT winning trunk (disorder_pdb/nox may coincide).
    hash_to_info: dict[str, tuple[Path, dict]] = {}
    task_to_dir: dict[str, str] = {}
    for task, info in bank.items():
        h = info["hash"]
        out_dir = amp_emb_dir.parent / f"bank_{h}"
        task_to_dir[task] = str(out_dir)
        if h not in hash_to_info:
            hash_to_info[h] = (out_dir, info)

    ckpt_dir = phase1_checkpoint_dir(cfg)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Each worker races to claim available trunks via per-trunk lock files.
    for h, (out_dir, info) in hash_to_info.items():
        if (out_dir / _DONE_MARKER).exists():
            continue
        lock_path = ckpt_dir / f".bank_extract_{h}.lock"
        if not _claim_lock(lock_path):
            continue  # a live worker is extracting this trunk
        try:
            if not (out_dir / _DONE_MARKER).exists():  # re-check after acquiring lock
                _extract_one_trunk(cfg, _apply_hp, info, out_dir, prot_ids, device, lock_path)
                (out_dir / _DONE_MARKER).touch()
        finally:
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass

    # Wait for any trunks claimed by other workers, then write the gate file.
    _wait_for_all_trunks(hash_to_info, cfg)

    if not is_bank_embeddings_done(cfg):
        dirs = sorted(str(d) for d, _ in hash_to_info.values())
        write_bank_embeddings_done(
            cfg,
            bank_hash=bank_done["bank_hash"],
            dirs=dirs,
            task_to_dir=task_to_dir,
        )
        log.info("Bank extraction done: %d distinct trunk(s) → %s", len(dirs), dirs)


# ---------------------------------------------------------------------------
# Core extraction
# ---------------------------------------------------------------------------

def _claim_lock(lock_path: Path) -> bool:
    """Try to claim a per-trunk lock. Returns True if this worker now owns it.

    Reclaims a lock left by a dead worker (mtime older than _STALE_LOCK_SECONDS).
    A live extractor heartbeats its lock, so a stale mtime means the holder died
    mid-extraction — without this the whole barrier would hang until the timeout.
    """
    try:
        lock_path.touch(exist_ok=False)   # atomic create — owns the lock
        return True
    except FileExistsError:
        pass
    try:
        age = time.time() - lock_path.stat().st_mtime
    except FileNotFoundError:
        # Released between the touch and the stat — try once more to claim it.
        try:
            lock_path.touch(exist_ok=False)
            return True
        except FileExistsError:
            return False
    if age < _STALE_LOCK_SECONDS:
        return False  # a live worker holds it
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass
    try:
        lock_path.touch(exist_ok=False)
        log.warning("Reclaimed stale bank-extract lock %s (age %.0fs).", lock_path.name, age)
        return True
    except FileExistsError:
        return False  # another worker reclaimed it first


def _extract_one_trunk(cfg, apply_hp, info: dict, out_dir: Path, prot_ids: list[str], device, lock_path: Path | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    trunk_cfg = apply_hp(cfg, info["params"])

    model = CAIDModel(trunk_cfg)
    model.load_trunk(info["trunk_path"])
    if model.layer_weights is not None:
        # weighted_sum trunk: the learned per-layer weights are REQUIRED to reproduce
        # the Phase-1 trunk input. Uniform fallback would silently corrupt the bank rep.
        lw = _load_layer_weights(info["trunk_path"])
        if lw is None:
            raise RuntimeError(
                f"layer_weights.pt missing/corrupt for {info['trunk_path']} but this trunk "
                "uses weighted_sum features — extracting with uniform weights would NOT match "
                "Phase-1 training. Aborting rather than poisoning the bank."
            )
        with torch.no_grad():
            model.layer_weights.copy_(lw)
    model.eval().to(device)

    # Phase-1 trunks read raw AMPLIFY features (use_bank is off in Phase-1 configs).
    builder = make_feature_builder(trunk_cfg, emb_dir=Path(cfg.paths.embeddings))

    processed = skipped = 0
    last_beat = time.monotonic()
    with torch.no_grad():
        for prot_id in prot_ids:
            # Heartbeat by WALL TIME (not protein count) so a slow or nearly-finished
            # extraction never lets its lock go stale and get reclaimed by another worker.
            if lock_path is not None and time.monotonic() - last_beat > _HEARTBEAT_SECONDS:
                try:
                    lock_path.touch()
                except OSError:
                    pass
                last_beat = time.monotonic()

            out_path = out_dir / f"{prot_id}.npy"
            if out_path.exists():
                skipped += 1
                continue
            feat = builder.load(prot_id)   # (L, D) or (L, n_layers, D) for weighted_sum
            batch = {"features": torch.from_numpy(feat).unsqueeze(0).to(device)}
            if builder.needs_extras:
                for key, arr in builder.load_extras(prot_id).items():
                    batch[key] = torch.from_numpy(arr).unsqueeze(0).to(device)
            L = batch["features"].shape[1]
            batch["attention_mask"] = torch.ones(1, L, dtype=torch.long, device=device)

            # encode_trunk replicates the exact Phase-1 feature assembly + trunk.
            z = model.encode_trunk(batch)               # (1, L, 640)
            out = z.squeeze(0).cpu().to(torch.float16).numpy()[np.newaxis]   # (1, L, 640)
            _atomic_save(out_path, out)
            processed += 1
            if processed % 200 == 0:
                log.info("  %s: %d / %d (skipped %d existing)", out_dir.name, processed, len(prot_ids), skipped)
    log.info("  %s: processed %d, skipped %d.", out_dir.name, processed, skipped)


def _load_layer_weights(trunk_path: str) -> torch.Tensor | None:
    """Load the pre-softmax layer_weights persisted next to trunk.pt, or None if absent.

    A corrupt file raises (the caller treats both missing and corrupt as fatal)."""
    lw_path = Path(trunk_path).with_name("layer_weights.pt")
    if not lw_path.exists():
        return None
    return torch.load(str(lw_path), map_location="cpu", weights_only=True)


def _atomic_save(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.npy")
    np.save(str(tmp), arr)
    tmp.replace(path)


def _wait_for_all_trunks(hash_to_info: dict, cfg: DictConfig) -> None:
    """Poll until every trunk has its .done marker or the gate file is written."""
    elapsed = 0.0
    while elapsed < _LOCK_TIMEOUT:
        if is_bank_embeddings_done(cfg):
            return
        if all((out_dir / _DONE_MARKER).exists() for out_dir, _ in hash_to_info.values()):
            return
        time.sleep(_LOCK_POLL)
        elapsed += _LOCK_POLL
    raise RuntimeError(
        f"extract_bank timed out after {_LOCK_TIMEOUT}s waiting for all trunks. "
        "Check for stale lock files in the checkpoint directory."
    )


@hydra.main(config_path="../configs", config_name="train", version_base="1.2")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(level=logging.INFO)
    extract_bank(cfg)


if __name__ == "__main__":
    main()
