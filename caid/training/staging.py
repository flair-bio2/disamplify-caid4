"""
Feature-cache staging: copy the shared-FS feature cache to node-local /tmp once per node.

Per-step memmap reads come from /tmp (fast), not the network FS, keeping the hot
training path off the network entirely. Coordination-layer files (Optuna journals,
promoted checkpoints, metrics) stay on shared FS.

Usage (called once at worker startup, before any training):
    local_cache = stage_to_tmp(cfg)   # returns resolved local cache path

The staging lock (/tmp/caid2026/.staging.lock) is acquired via atomic mkdir so
co-located workers stage once, not once per GPU. Subsequent workers block until
the .staged_ok marker is written.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path


_LOCK_DIR_NAME = ".staging.lock"
_OK_MARKER = ".staged_ok"
_POLL_INTERVAL = 2.0   # seconds between lock-wait polls
_MAX_WAIT = 600        # seconds before giving up on a stale lock


def stage_to_tmp(cfg) -> Path:
    """
    Stage the feature cache from cfg.paths.caches to cfg.paths.local_cache.

    Returns the local_cache path (whether staging happened or was already done).
    """
    src = Path(cfg.paths.caches)
    dst = Path(cfg.paths.local_cache)
    dst.mkdir(parents=True, exist_ok=True)

    ok_marker = dst / _OK_MARKER
    lock_dir = dst / _LOCK_DIR_NAME

    if ok_marker.exists():
        return dst

    # Try to acquire the per-node staging lock via atomic mkdir
    try:
        lock_dir.mkdir()
        # We hold the lock — do the copy
        _copy_cache(src, dst)
        ok_marker.touch()
        lock_dir.rmdir()
    except FileExistsError:
        # Another worker on this node is staging — wait for it
        _wait_for_marker(ok_marker)

    return dst


def _copy_cache(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    for item in src.iterdir():
        dest_item = dst / item.name
        if item.is_dir():
            # Only stage fully built cache directories. Incomplete or legacy
            # cache dirs will be rebuilt locally under the per-cache build lock.
            if not (item / ".complete").exists():
                continue
            if dest_item.exists():
                shutil.rmtree(dest_item)
            shutil.copytree(item, dest_item)
        else:
            shutil.copy2(item, dest_item)


def _wait_for_marker(marker: Path) -> None:
    elapsed = 0.0
    while not marker.exists():
        if elapsed >= _MAX_WAIT:
            raise RuntimeError(
                f"Staging lock held for >{_MAX_WAIT}s without completion. "
                f"Delete {marker.parent / _LOCK_DIR_NAME} manually if the staging process crashed."
            )
        time.sleep(_POLL_INTERVAL)
        elapsed += _POLL_INTERVAL
