"""
Feature tensor assembly and caching for AMPLIFY embeddings.

Single source of truth for all feature construction — called by ProteinDataset.

Storage layout
--------------
Hidden state files are (n_layers, L, D) fp16 — layer-major, so any single-layer
or layer-subset read is a contiguous memory access.

Feature configs (cfg.features.*)
---------------------------------
  layer_mode   : "last" | "mean_all" | "weighted_sum" | "concat"
  concat_layers: list of 0-based layer indices (only for mode="concat")
  use_logits   : bool — append MLM logits  (+vocab_size dims)
  use_surprisal: bool — append per-residue surprisal scalar (+1 dim)
  use_red      : bool — append RED score scalar (+1 dim)

weighted_sum mode
-----------------
Learnable weights live inside CAIDModel on the GPU.  FeatureBuilder returns
(n_layers, L, D) → stored as (L, n_layers, D) in the cache so CAIDModel can
apply weights after loading. For extras (logits/surprisal/red) with weighted_sum,
load_extras() provides them as separate arrays; ProteinDataset stores them under
"logits"/"surprisal"/"red" keys so the collator can pad them.

Feature cache
-------------
build_feature_cache() assembles and writes a compact, contiguous flat cache once
per (feature_config × split). Subsequent dataset loads mmap a single file instead
of reading thousands of per-protein .npy files.

Cache is stored fp16 (the AMPLIFY embeddings are fp16 at source, so this is lossless),
halving disk + node-local /tmp staging size vs float32. The collator casts to bf16 for
training regardless, so model inputs are byte-identical to a float32 cache.

Cache layout on disk ($SCRATCH/caid2026/caches/<feat_hash>_<split>/):
  features.npy — (N_total, D_feat) fp16   or (N_total, n_layers, D) for weighted_sum
  offsets.npy  — (N_proteins + 1,) int64  cumulative residue counts
  logits.npy   — (N_total, V) fp16        only when needs_extras and use_logits
  surprisal.npy— (N_total, 1) fp16        only when needs_extras and use_surprisal
  red.npy      — (N_total, 1) fp16        only when needs_extras and use_red
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

_COMPLETE_MARKER = ".complete"
_METADATA_FILE = "metadata.json"
_LOCK_DIR = ".build.lock"
_LOCK_POLL = 2.0
_LOCK_TIMEOUT = 1800.0
# Cache stored fp16: AMPLIFY embeddings are fp16 at source (lossless), and the
# collator casts to bf16 for training anyway — so this halves disk/staging size
# with byte-identical model inputs. (numpy has no bf16; fp16 is the source dtype.)
_CACHE_DTYPE = np.float16


# ---------------------------------------------------------------------------
# Low-level file loaders — all respect the (n_layers, L, D) layout
# ---------------------------------------------------------------------------

def _load_hidden(emb_dir: Path, prot_id: str) -> np.ndarray:
    """(n_layers, L, D) fp16."""
    return np.load(str(emb_dir / f"{prot_id}.npy"), mmap_mode="r")


def _load_logits(emb_dir: Path, prot_id: str) -> np.ndarray:
    """(L, vocab_size) float32."""
    return np.load(str(emb_dir / f"{prot_id}_logits.npy"))


def _load_surprisal(emb_dir: Path, prot_id: str) -> np.ndarray:
    """(L, 1) float32."""
    return np.load(str(emb_dir / f"{prot_id}_surprisal.npy"))[:, None]


def _load_red(emb_dir: Path, prot_id: str) -> np.ndarray:
    """(L, 1) float32."""
    return np.load(str(emb_dir / f"{prot_id}_red.npy"))[:, None]


def _load_bank(bank_dirs: list[Path], prot_id: str) -> np.ndarray:
    """Stack the N Phase-1 bank reps for one protein → (L, N, 640) float32.

    Each bank dir holds <prot_id>.npy stored as (1, L, 640) fp16 (one Phase-1
    trunk output). The N reps share L and width and are stacked along a new
    axis so CAIDModel can fold them into the layer weighted sum on the GPU.
    """
    reps = []
    for d in bank_dirs:
        arr = np.load(str(d / f"{prot_id}.npy"))  # (1, L, 640) or (L, 640)
        if arr.ndim == 3:
            arr = arr[0]
        reps.append(arr.astype(np.float32))  # (L, 640)
    return np.stack(reps, axis=1)  # (L, N, 640)


def _load_positions(emb_dir: Path, prot_id: str) -> np.ndarray:
    """Original 0-based FASTA residue index for each embedding row."""
    path = emb_dir / f"{prot_id}_positions.npy"
    if path.exists():
        return np.load(str(path)).astype(np.int64)
    # Backward-compatible fallback for old embeddings that did not drop tokens.
    return np.arange(_seq_len(emb_dir, prot_id), dtype=np.int64)


# ---------------------------------------------------------------------------
# Layer selection (stateless, CPU)
# ---------------------------------------------------------------------------

def _select_layers(hidden: np.ndarray, mode: str, concat_layers: list[int]) -> np.ndarray:
    """
    hidden : (n_layers, L, D) float16
    Returns: (L, D) or (L, len(concat_layers)*D) float32.
    Not called for weighted_sum — that reduction is done by CAIDModel on the GPU.
    """
    h = hidden.astype(np.float32)   # (n_layers, L, D)
    if mode == "last":
        return h[-1]                # (L, D)
    elif mode == "mean_all":
        return h.mean(axis=0)       # (L, D)
    elif mode == "concat":
        if not concat_layers:
            raise ValueError("concat_layers must be non-empty for layer_mode='concat'")
        return np.concatenate([h[i] for i in concat_layers], axis=-1)  # (L, k*D)
    else:
        raise ValueError(f"Unknown layer_mode '{mode}'")


# ---------------------------------------------------------------------------
# FeatureBuilder
# ---------------------------------------------------------------------------

class FeatureBuilder:
    """
    Assembles the feature tensor(s) for one protein from pre-saved .npy files.

    Parameters
    ----------
    emb_dir      : directory written by extractor.py
    model_name   : HF model name used during extraction (included in cache hash
                   so caches from different backbones never collide)
    layer_mode   : "last" | "mean_all" | "weighted_sum" | "concat"
    concat_layers: 0-based layer indices (only for mode="concat")
    n_last_layers: weighted_sum only — reduce over the LAST N stored layers
                   (e.g. 12 → layers 13–24 of 24); None = all layers
    use_logits   : append MLM logits
    use_surprisal: append per-residue surprisal scalar
    use_red      : append RED score scalar
    use_bank     : fold the N Phase-1 bank reps into the layer weighted sum
    bank_dirs    : directories of bank_<task>_<hash>/<id>.npy (1, L, 640) files
    bank_dim     : width of each bank rep (640 = AMPLIFY hidden dim)
    """

    def __init__(
        self,
        emb_dir: str | Path,
        model_name: str = "chandar-lab/AMPLIFY_350M",
        layer_mode: str = "last",
        concat_layers: list[int] | None = None,
        n_last_layers: int | None = None,
        use_logits: bool = False,
        use_surprisal: bool = False,
        use_red: bool = False,
        use_bank: bool = False,
        bank_dirs: list[str | Path] | None = None,
        bank_dim: int = 640,
    ) -> None:
        self.emb_dir = Path(emb_dir)
        self.model_name = model_name
        self.layer_mode = layer_mode
        self.concat_layers = concat_layers or []
        self.n_last_layers = n_last_layers
        self.use_logits = use_logits
        self.use_surprisal = use_surprisal
        self.use_red = use_red
        self.use_bank = use_bank
        # Sort by dir name so the stacked bank order matches the name-sorted
        # config_hash — guarantees the cache layout is reproducible and that the
        # model's layer_weights line up with the stored reps.
        self.bank_dirs = sorted((Path(d) for d in (bank_dirs or [])), key=lambda p: p.name)
        self.bank_dim = bank_dim
        if self.use_bank:
            if not self.bank_dirs:
                raise ValueError("use_bank requires a non-empty bank_dirs.")
            if self.layer_mode != "weighted_sum":
                raise ValueError("use_bank requires layer_mode='weighted_sum'.")

    @property
    def needs_extras(self) -> bool:
        """True when extras must be stored as separate batch keys (weighted_sum + any extra)."""
        return self.layer_mode == "weighted_sum" and (
            self.use_logits or self.use_surprisal or self.use_red or self.use_bank
        )

    def feature_dim(self, hidden_dim: int, vocab_size: int) -> int:
        """Dimensionality of the assembled feature vector."""
        d = hidden_dim * max(1, len(self.concat_layers)) if self.layer_mode == "concat" else hidden_dim
        if self.use_logits:
            d += vocab_size
        if self.use_surprisal:
            d += 1
        if self.use_red:
            d += 1
        # The bank folds into the 640-wide layer weighted sum, so it never
        # changes the head input dimension regardless of how many reps there are.
        return d

    def config_hash(self) -> str:
        """8-char hash of the feature+model config — used to key on-disk caches."""
        spec = {
            "model_name": self.model_name,
            "layer_mode": self.layer_mode,
            "concat_layers": self.concat_layers,
            "n_last_layers": self.n_last_layers,
            "use_logits": self.use_logits,
            "use_surprisal": self.use_surprisal,
            "use_red": self.use_red,
            "use_bank": self.use_bank,
            # bank dir names carry each Phase-1 trunk hash → unique cache per
            # bank composition (sorted so dir order never changes the hash).
            "bank_dirs": sorted(d.name for d in self.bank_dirs) if self.use_bank else None,
        }
        return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:8]

    # ------------------------------------------------------------------
    def load(self, prot_id: str) -> np.ndarray:
        """
        Load and assemble the primary feature array for prot_id.

        Returns
        -------
        (L, D_feat) float32  for non-weighted_sum modes (fully assembled).
        (L, n_layers, D) float32  for weighted_sum (CAIDModel reduces on GPU).
        """
        hidden = _load_hidden(self.emb_dir, prot_id)  # (n_layers, L, D) fp16, layer-major (axis 0 = layer)

        if self.layer_mode == "weighted_sum":
            if self.n_last_layers:
                # Keep the LAST N layers (e.g. -12: → indices 12..23 = layers 13–24),
                # NOT the first N. Layer-major layout makes this the contiguous tail
                # of the file, so only those layers are read from disk.
                hidden = hidden[-self.n_last_layers:]
            return hidden.transpose(1, 0, 2).astype(np.float32)  # (L, n_layers, D)

        feat = _select_layers(hidden, self.layer_mode, self.concat_layers)  # (L, D)

        parts = [feat]
        if self.use_logits:
            parts.append(_load_logits(self.emb_dir, prot_id))    # (L, V)
        if self.use_surprisal:
            parts.append(_load_surprisal(self.emb_dir, prot_id)) # (L, 1)
        if self.use_red:
            parts.append(_load_red(self.emb_dir, prot_id))       # (L, 1)

        return np.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]

    def load_extras(self, prot_id: str) -> dict[str, np.ndarray]:
        """
        Load extras as separate arrays (only called when needs_extras is True).
        Returns dict with only the enabled keys, each (L, *) float32.
        """
        extras: dict[str, np.ndarray] = {}
        if self.use_logits:
            extras["logits"] = _load_logits(self.emb_dir, prot_id)    # (L, V)
        if self.use_surprisal:
            extras["surprisal"] = _load_surprisal(self.emb_dir, prot_id)  # (L, 1)
        if self.use_red:
            extras["red"] = _load_red(self.emb_dir, prot_id)          # (L, 1)
        if self.use_bank:
            extras["bank"] = _load_bank(self.bank_dirs, prot_id)      # (L, N, 640)
        return extras

    def load_positions(self, prot_id: str) -> np.ndarray:
        """Load original 0-based FASTA residue positions for this protein's feature rows."""
        return _load_positions(self.emb_dir, prot_id)

    def check_embeddings(self, prot_ids: list[str]) -> list[str]:
        """
        Return a list of protein IDs whose embedding files are missing.

        Checks the primary hidden-state file and any sidecar files required by
        the current feature config (logits, surprisal, red).  Call this before
        build_feature_cache() to get a clear, actionable error message instead
        of a cryptic failure mid-cache-build.

        Returns an empty list when all required files are present.
        """
        sidecars: list[str] = []
        if self.use_logits:
            sidecars.append("logits")
        if self.use_surprisal:
            sidecars.append("surprisal")
        if self.use_red:
            sidecars.append("red")

        missing: list[str] = []
        for pid in prot_ids:
            if not (self.emb_dir / f"{pid}.npy").exists():
                missing.append(pid)
                continue  # no point checking sidecars for a fully absent protein
            for sidecar in sidecars:
                if not (self.emb_dir / f"{pid}_{sidecar}.npy").exists():
                    missing.append(f"{pid} (missing {sidecar})")
                    break
            if self.use_bank:
                for d in self.bank_dirs:
                    if not (d / f"{pid}.npy").exists():
                        missing.append(f"{pid} (missing bank rep {d.name})")
                        break
        return missing


# ---------------------------------------------------------------------------
# Feature cache
# ---------------------------------------------------------------------------

@dataclass
class FeatureCache:
    """
    In-memory view of a pre-built flat feature cache.

    features and extras are memory-mapped arrays opened read-only.
    offsets[i]:offsets[i+1] gives the residue slice for protein i.
    """
    features: np.ndarray                          # (N_total, D_feat) or (N_total, n_layers, D)
    offsets: np.ndarray                           # (N_proteins + 1,) int64
    positions: np.ndarray | None = None           # (N_total,) original residue positions
    extras: dict[str, np.ndarray] = field(default_factory=dict)  # logits/surprisal/red

    def __getitem__(self, i: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        s, e = self.offsets[i], self.offsets[i + 1]
        feat = self.features[s:e]
        extr = {k: v[s:e] for k, v in self.extras.items()}
        return feat, extr


def _cache_dir(base: Path, feat_hash: str, split: str) -> Path:
    return base / f"{feat_hash}_{split}"


def _is_valid_cache(cache_dir: Path, extra_keys: list[str]) -> bool:
    required = {"features.npy", "offsets.npy"} | {f"{k}.npy" for k in extra_keys}
    return cache_dir.is_dir() and all((cache_dir / f).exists() for f in required)


def _metadata_matches(cache_dir: Path, builder: FeatureBuilder, prot_ids: list[str], split: str, extra_keys: list[str]) -> bool:
    meta_path = cache_dir / _METADATA_FILE
    if not meta_path.exists() or not (cache_dir / _COMPLETE_MARKER).exists():
        return False
    try:
        meta = json.loads(meta_path.read_text())
    except json.JSONDecodeError:
        return False
    return (
        meta.get("feature_hash") == builder.config_hash()
        and meta.get("model_name") == builder.model_name
        and meta.get("split") == split
        and meta.get("prot_ids") == list(prot_ids)
        and meta.get("extra_keys") == list(extra_keys)
        and meta.get("cache_dtype") == np.dtype(_CACHE_DTYPE).name  # rebuild a stale-dtype (e.g. float32) cache
    )


def build_feature_cache(
    builder: FeatureBuilder,
    prot_ids: list[str],
    base_cache_dir: str | Path,
    split: str,
    force: bool = False,
) -> FeatureCache:
    """
    Build (if needed) and return a FeatureCache for the given protein list.

    The cache is keyed by (feature_config_hash, split) and stored under
    base_cache_dir/<hash>_<split>/. If the cache already exists and force=False,
    it is opened directly without rebuilding.

    Parameters
    ----------
    builder       : configured FeatureBuilder
    prot_ids      : ordered list of protein IDs to cache (must match the dataset order)
    base_cache_dir: parent directory for all feature caches
    split         : "train" | "val" | "test" — used to name the cache subdir
    force         : rebuild even if cache exists
    """
    base_cache_dir = Path(base_cache_dir)
    feat_hash = builder.config_hash()
    cache_dir = _cache_dir(base_cache_dir, feat_hash, split)
    extra_keys = [k for k, flag in [("logits", builder.use_logits),
                                     ("surprisal", builder.use_surprisal),
                                     ("red", builder.use_red),
                                     ("bank", builder.use_bank)]
                  if flag and builder.needs_extras]

    if not force and _is_valid_cache(cache_dir, extra_keys) and _metadata_matches(cache_dir, builder, prot_ids, split, extra_keys):
        log.info("Loading feature cache from %s", cache_dir)
        return _open_cache(cache_dir, extra_keys)

    missing = builder.check_embeddings(prot_ids)
    if missing:
        n = len(missing)
        sample = missing[:10]
        hint = (
            f"Run embedding extraction on the manifest FASTA, e.g.:\n"
            f"  python scripts/extract_embeddings.py "
            f"extractor.fasta_files=[$SCRATCH/caid2026/data/auxiliary/<tag>_union.fasta]\n"
            f"Or for primary proteins:\n"
            f"  python scripts/extract_embeddings.py"
        )
        raise FileNotFoundError(
            f"Missing embeddings for {n} protein(s) in split='{split}' under {builder.emb_dir}.\n"
            f"First up to 10: {sample}\n"
            f"{hint}"
        )

    _build_cache_with_lock(builder, prot_ids, cache_dir, extra_keys, split, force=force)
    return _open_cache(cache_dir, extra_keys)


def _build_cache_with_lock(
    builder: FeatureBuilder,
    prot_ids: list[str],
    cache_dir: Path,
    extra_keys: list[str],
    split: str,
    force: bool = False,
) -> None:
    base = cache_dir.parent
    base.mkdir(parents=True, exist_ok=True)
    lock_dir = base / f"{cache_dir.name}{_LOCK_DIR}"

    while True:
        if not force and _is_valid_cache(cache_dir, extra_keys) and _metadata_matches(cache_dir, builder, prot_ids, split, extra_keys):
            return
        try:
            lock_dir.mkdir()
            break
        except FileExistsError:
            _wait_for_cache_lock(lock_dir)

    try:
        if not force and _is_valid_cache(cache_dir, extra_keys) and _metadata_matches(cache_dir, builder, prot_ids, split, extra_keys):
            return
        tmp_dir = base / f".{cache_dir.name}.tmp.{int(time.time() * 1000)}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        log.info("Building feature cache for split=%s, config=%s → %s", split, builder.config_hash(), cache_dir)
        tmp_dir.mkdir(parents=True, exist_ok=False)
        metadata = _write_cache(builder, prot_ids, tmp_dir, extra_keys, split)
        with open(tmp_dir / _METADATA_FILE, "w") as fh:
            json.dump(metadata, fh, indent=2)
        (tmp_dir / _COMPLETE_MARKER).touch()
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
        tmp_dir.rename(cache_dir)
    finally:
        try:
            lock_dir.rmdir()
        except FileNotFoundError:
            pass


def _wait_for_cache_lock(lock_dir: Path) -> None:
    elapsed = 0.0
    while lock_dir.exists():
        if elapsed >= _LOCK_TIMEOUT:
            raise RuntimeError(
                f"Feature cache build lock held for >{_LOCK_TIMEOUT}s: {lock_dir}. "
                "Remove it manually only after confirming no builder is running."
            )
        time.sleep(_LOCK_POLL)
        elapsed += _LOCK_POLL


def _seq_len(emb_dir: Path, prot_id: str) -> int:
    """Read sequence length from the .npy header without loading the array data."""
    # np.load with mmap_mode reads only the header; .shape is cheap.
    path = emb_dir / f"{prot_id}.npy"
    try:
        arr = np.load(str(path), mmap_mode="r")
    except Exception as exc:
        raise RuntimeError(
            f"Could not open hidden-state embedding file for protein '{prot_id}': {path}. "
            "This usually means extraction produced a partial/corrupt .npy file, or a sidecar "
            "file such as *_positions.npy was incorrectly included as a protein ID."
        ) from exc
    # hidden shape is (n_layers, L, D); position 1 is L
    if len(arr.shape) != 3:
        raise ValueError(
            f"Expected hidden-state embedding for protein '{prot_id}' to have shape "
            f"(n_layers, L, D), got {arr.shape} at {path}. "
            "Check that split discovery excludes sidecar files such as *_logits.npy, "
            "*_surprisal.npy, *_red.npy, and *_positions.npy."
        )
    return arr.shape[1]


def _write_cache(
    builder: FeatureBuilder,
    prot_ids: list[str],
    cache_dir: Path,
    extra_keys: list[str],
    split: str,
) -> dict:
    """
    Write flat contiguous cache files with O(1 protein) peak memory.

    Two passes:
      1. Read only .npy headers to build the offsets array and allocate memmaps.
      2. Load and write one protein at a time — never more than one protein in RAM.
    """
    # Pass 1: build offsets from headers (no array data loaded)
    offsets = np.zeros(len(prot_ids) + 1, dtype=np.int64)
    for i, pid in enumerate(prot_ids):
        offsets[i + 1] = offsets[i] + _seq_len(builder.emb_dir, pid)
    N_total = int(offsets[-1])

    # Determine per-residue feature shape from the first protein (cheap after reformat)
    sample = builder.load(prot_ids[0])
    feat_shape_per_res = sample.shape[1:]   # (D_feat,) or (n_layers, D)

    feat_mm = np.lib.format.open_memmap(
        str(cache_dir / "features.npy"), mode="w+",
        dtype=_CACHE_DTYPE, shape=(N_total, *feat_shape_per_res),
    )
    feat_mm[offsets[0]:offsets[1]] = sample
    del sample

    pos_mm = np.lib.format.open_memmap(
        str(cache_dir / "positions.npy"), mode="w+",
        dtype=np.int64, shape=(N_total,),
    )
    pos0 = builder.load_positions(prot_ids[0])
    if len(pos0) != offsets[1] - offsets[0]:
        raise ValueError(f"Position map length mismatch for {prot_ids[0]}: {len(pos0)} vs {offsets[1] - offsets[0]}")
    pos_mm[offsets[0]:offsets[1]] = pos0

    extra_mms: dict[str, np.ndarray] = {}
    if extra_keys:
        sample_extras = builder.load_extras(prot_ids[0])
        for key in extra_keys:
            extra_mms[key] = np.lib.format.open_memmap(
                str(cache_dir / f"{key}.npy"), mode="w+",
                dtype=_CACHE_DTYPE, shape=(N_total, *sample_extras[key].shape[1:]),
            )
            extra_mms[key][offsets[0]:offsets[1]] = sample_extras[key]

    # Pass 2: load and write one protein at a time
    for i, pid in enumerate(prot_ids[1:], start=1):
        feat_mm[offsets[i]:offsets[i + 1]] = builder.load(pid)
        pos = builder.load_positions(pid)
        if len(pos) != offsets[i + 1] - offsets[i]:
            raise ValueError(f"Position map length mismatch for {pid}: {len(pos)} vs {offsets[i + 1] - offsets[i]}")
        pos_mm[offsets[i]:offsets[i + 1]] = pos
        if extra_keys:
            for key, arr in builder.load_extras(pid).items():
                extra_mms[key][offsets[i]:offsets[i + 1]] = arr
        if i % 200 == 0:
            log.info("Cache build progress: %d / %d proteins", i, len(prot_ids))

    del feat_mm
    del pos_mm
    for mm in extra_mms.values():
        del mm

    np.save(str(cache_dir / "offsets.npy"), offsets)
    log.info("Cache written: %d proteins, %d residues, shape %s",
             len(prot_ids), N_total, (N_total, *feat_shape_per_res))
    return {
        "feature_hash": builder.config_hash(),
        "model_name": builder.model_name,
        "split": split,
        "prot_ids": list(prot_ids),
        "extra_keys": list(extra_keys),
        "cache_dtype": np.dtype(_CACHE_DTYPE).name,
        "n_proteins": len(prot_ids),
        "n_residues": N_total,
        "feature_shape_per_residue": list(feat_shape_per_res),
    }


def _open_cache(cache_dir: Path, extra_keys: list[str]) -> FeatureCache:
    features = np.load(str(cache_dir / "features.npy"), mmap_mode="r")
    offsets = np.load(str(cache_dir / "offsets.npy"))
    positions_path = cache_dir / "positions.npy"
    positions = np.load(str(positions_path), mmap_mode="r") if positions_path.exists() else None
    extras = {k: np.load(str(cache_dir / f"{k}.npy"), mmap_mode="r") for k in extra_keys}
    return FeatureCache(features=features, offsets=offsets, positions=positions, extras=extras)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_feature_builder(
    cfg,
    emb_dir: str | Path,
    model_name: str | None = None,
) -> FeatureBuilder:
    """Construct a FeatureBuilder from a Hydra config (needs .features and .model nodes).

    model_name overrides cfg.model.model_name when provided — used by
    extract_bank.py to key bank-output caches separately from raw AMPLIFY
    caches (e.g. "bank_<task>_<hash>" instead of "flair-bio/amplify-120m").
    """
    return FeatureBuilder(
        emb_dir=emb_dir,
        model_name=model_name or cfg.model.model_name,
        layer_mode=cfg.features.layer_mode,
        concat_layers=list(cfg.features.get("concat_layers", [])),
        n_last_layers=cfg.features.get("n_last_layers", None),
        use_logits=cfg.features.get("use_logits", False),
        use_surprisal=cfg.features.get("use_surprisal", False),
        use_red=cfg.features.get("use_red", False),
        use_bank=cfg.features.get("use_bank", False),
        bank_dirs=list(cfg.features.get("bank_dirs", []) or []),
        bank_dim=cfg.features.get("bank_dim", 640),
    )
