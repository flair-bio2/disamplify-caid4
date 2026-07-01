"""
Train / val / test split logic for CAID 2026.

  test  = CAID3 reference proteins  (sealed)
  val   = CAID2 reference proteins  minus any in test
  train = all DisProt proteins  minus test  minus val,
          then filtered by MMseqs2 cluster homology if a cluster TSV is provided

Homology filtering (S2)
-----------------------
MMseqs2 easy-cluster at 30% sequence identity groups all proteins (train + val + test)
into clusters. Any training protein that shares a cluster with a val or test protein is
removed — checked independently against each holdout split so the removal count is
reported per split. The cluster TSV is produced by scripts/cluster_sequences.py and
lives at $SCRATCH/caid2026/data/clusters/clusters_30.tsv.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from caid.auxiliary import AUX_TASK_SPECS, active_aux_tasks
from caid.data.aux_parsers import _parse_fasta
from caid.data.manifest import (
    SampleRecord,
    manifest_cluster_tsv_path,
    manifest_path,
    read_manifest,
)

log = logging.getLogger(__name__)

# Per-track reference FASTAs whose union defines a CAID holdout set. The master
# CAIDx.fasta is NOT reliable: the CAID3 master lists only 232 proteins while the
# per-track files cover 319, so using the master would leak 87 CAID3 test proteins
# into training. Always take the union of these per-track files instead.
_HOLDOUT_TRACKS = ["disorder_pdb", "disorder_nox", "binding", "binding_idr", "linker"]


def holdout_ids(caid_dir: str | Path) -> set[str]:
    """Union of DisProt ids across all per-track reference FASTAs in a CAID dir."""
    caid_dir = Path(caid_dir)
    ids: set[str] = set()
    for track in _HOLDOUT_TRACKS:
        f = caid_dir / f"{track}.fasta"
        if f.exists():
            ids |= _fasta_ids(f)
    return ids


def _resolve_cluster_tsv(cfg, cluster_tsv: Path) -> Path | None:
    """Resolve the homology-filter TSV under the `cluster_filter` flag.

    cluster_filter (default True): homology-filter the training set; raise if the
        TSV is missing — a silent unfiltered run would leak holdout homologs.
    cluster_filter False: no homology filtering (returns None).
    """
    if not cfg.data.get("cluster_filter", True):
        return None
    if not cluster_tsv.exists():
        raise FileNotFoundError(
            f"cluster_filter=true but MMseqs2 cluster TSV is missing: {cluster_tsv}. "
            f"Run scripts/cluster_sequences.py, or set data.cluster_filter=false to "
            f"disable homology filtering (dev/smoke only)."
        )
    return cluster_tsv


def build_split_ids(cfg, dp_to_uniprot: dict[str, str]) -> dict[str, list[SampleRecord]]:
    """
    Build train/val DP-ID lists for use in train.py and sweep.py.

    Discovers available embeddings from cfg.paths.embeddings, applies
    make_splits() (with optional cluster filter), and filters to proteins
    that have an embedding on disk. Falls back to a random 90/10 split
    when the CAID reference FASTAs are absent (dev-only).

    Returns {"train": [...], "val": [...]} — lists of SampleRecord objects.
    """
    import random

    emb_dir = Path(cfg.paths.embeddings)
    all_embedding_ids = _discover_embedding_ids(emb_dir)

    caid3_dir = Path(cfg.paths.caid3)
    caid2_dir = Path(cfg.paths.caid2)
    caid2_dp_ids = holdout_ids(caid2_dir)
    caid3_dp_ids = holdout_ids(caid3_dir)

    if caid2_dp_ids and caid3_dp_ids:
        cluster_tsv = _resolve_cluster_tsv(cfg, Path(cfg.paths.cluster_tsv))
        split_sets = make_splits(
            dp_to_uniprot=dp_to_uniprot,
            caid3_dir=caid3_dir,
            caid2_dir=caid2_dir,
            mmseqs_cluster_tsv=cluster_tsv,
        )
        val_records = [
            _dp_record(dp, dp_to_uniprot)
            for dp in sorted(caid2_dp_ids)
            if dp_to_uniprot.get(dp) in split_sets["val"] and dp in all_embedding_ids
        ]
        if active_aux_tasks(cfg) and cfg.data.get("use_aux_union", True):
            train_records = _build_aux_union_train_records(
                cfg=cfg,
                dp_to_uniprot=dp_to_uniprot,
                val_ids=split_sets["val"],
                test_ids=split_sets["test"],
                val_dp_ids=caid2_dp_ids,
                test_dp_ids=caid3_dp_ids,
                available_embeddings=all_embedding_ids,
            )
        else:
            train_records = [
                _dp_record(dp, dp_to_uniprot)
                for dp in all_embedding_ids
                if dp.startswith("DP") and dp_to_uniprot.get(dp) in split_sets["train"]
            ]
    else:
        rng = random.Random(cfg.trainer.seed)
        shuffled = [_dp_record(dp, dp_to_uniprot) for dp in sorted(all_embedding_ids) if dp.startswith("DP")]
        rng.shuffle(shuffled)
        cut = int(0.9 * len(shuffled))
        train_records, val_records = shuffled[:cut], shuffled[cut:]

    return {"train": train_records, "val": val_records}


def build_final_split_ids(cfg, dp_to_uniprot: dict[str, str], mode: str) -> dict[str, list[SampleRecord]]:
    """Train + early-stop-val rosters for post-sweep FINAL training (docs/POSTSWEEP.md).

    Unlike the sweep (CAID2 = val, CAID3 = sealed test), final models fold the holdouts
    into TRAINING. The full-data setup has no natural holdout, so we carve a deterministic,
    cluster-aware ~`es_holdout_frac` (default 0.10) slice of the roster as an EARLY-STOPPING
    validation set (keeps the best checkpoint → mitigates overfitting). Two families:

      mode="benchmark"  : roster = (train ∪ CAID2), homology-filtered against **CAID3 only**
                          (a CAID2 protein clustering with a CAID3 test protein would leak the
                          benchmark). CAID3 stays the clean reported test (used only by eval_final).
      mode="submission" : roster = ALL DisProt (train ∪ CAID2 ∪ CAID3); no holdout filter.

    Returns {"train": [SampleRecord], "es_val": [SampleRecord]} — the es_val is a cluster-aware
    bucket of the roster (no homologs straddle train/es_val), identical across all configs/seeds
    of a family. The caller sets `cfg.data.h5_files` to the matching label sources (benchmark:
    [train_filter_h5, caid2_v2025]; submission: + caid3_v2025); the multi-h5 merge handles the rest.

    Downstream proteins only (no aux union): final training retrains the Phase-2 HEAD on the
    FROZEN bank reps, so the aux sequences (which built the bank in Phase 1) are not needed again.
    Per-task filtering is done later by task_valid_subset.
    """
    if mode not in ("benchmark", "submission"):
        raise ValueError(f"mode must be 'benchmark' or 'submission', got {mode!r}")

    emb = _discover_embedding_ids(Path(cfg.paths.embeddings))
    sets = make_splits(
        dp_to_uniprot=dp_to_uniprot,
        caid3_dir=Path(cfg.paths.caid3),
        caid2_dir=Path(cfg.paths.caid2),
        mmseqs_cluster_tsv=None,   # unfiltered; we apply the mode-specific filter below
    )
    train_ids, val_ids, test_ids = sets["train"], sets["val"], sets["test"]

    def _records(uniprot_ids: set[str]) -> list[SampleRecord]:
        return [
            _dp_record(dp, dp_to_uniprot)
            for dp in sorted(emb)
            if dp.startswith("DP") and dp_to_uniprot.get(dp) in uniprot_ids
        ]

    cluster_tsv = _resolve_cluster_tsv(cfg, Path(cfg.paths.cluster_tsv))
    if mode == "submission":
        roster = train_ids | val_ids | test_ids        # everything
    else:  # benchmark
        roster = train_ids | val_ids                    # train + CAID2
        if cluster_tsv is not None:
            before = len(roster)
            roster = _apply_cluster_filter(roster, set(), test_ids, cluster_tsv)  # vs CAID3 only
            log.info("Final/benchmark roster: cluster-filtered %d → %d (vs CAID3).", before, len(roster))

    records = _records(roster)
    frac = float(cfg.train.get("es_holdout_frac", 0.10))
    member_to_rep = _load_cluster_map(cluster_tsv) if (cluster_tsv and Path(cluster_tsv).exists()) else {}
    train_recs, es_recs = _cluster_holdout(records, member_to_rep, frac)
    log.info("Final/%s split: train=%d es_val=%d (frac=%.2f, cluster-aware).", mode, len(train_recs), len(es_recs), frac)
    return {"train": train_recs, "es_val": es_recs}


def _cluster_holdout(records: list[SampleRecord], member_to_rep: dict[str, str], frac: float
                     ) -> tuple[list[SampleRecord], list[SampleRecord]]:
    """Deterministic cluster-aware holdout: a protein goes to es_val iff its MMseqs cluster
    representative hashes into the bottom `frac` of buckets — so homologs never straddle the
    split, and the partition is identical across configs/seeds."""
    cut = int(round(frac * 1000))
    train: list[SampleRecord] = []
    hold: list[SampleRecord] = []
    for r in records:
        rep = member_to_rep.get(r.label_id, r.label_id)
        bucket = int(hashlib.sha1(rep.encode()).hexdigest(), 16) % 1000
        (hold if bucket < cut else train).append(r)
    return train, hold


def _discover_embedding_ids(emb_dir: Path) -> set[str]:
    return {
        fn.stem
        for fn in emb_dir.glob("*.npy")
        if not any(fn.stem.endswith(s) for s in ("_logits", "_red", "_surprisal", "_positions"))
    }


def _dp_record(dp_id: str, dp_to_uniprot: dict[str, str]) -> SampleRecord:
    return SampleRecord(
        sample_id=dp_id,
        label_id=dp_to_uniprot.get(dp_id, dp_id),
        reference_id=dp_id,
        sources=("disprot",),
    )


def _build_aux_union_train_records(
    cfg,
    dp_to_uniprot: dict[str, str],
    val_ids: set[str],
    test_ids: set[str],
    val_dp_ids: set[str],
    test_dp_ids: set[str],
    available_embeddings: set[str],
) -> list[SampleRecord]:
    path = manifest_path(cfg)
    if not path.exists():
        raise FileNotFoundError(
            f"Auxiliary union manifest is missing: {path}. "
            f"Run `python scripts/build_aux_manifest.py aux={cfg.aux.get('name', '...')}` before aux training."
        )

    holdout_ids = set(val_ids) | set(test_ids) | set(val_dp_ids) | set(test_dp_ids)
    candidates = [
        record
        for record in read_manifest(path)
        if record.sample_id in available_embeddings
        and record.sample_id not in holdout_ids
        and record.label_id not in holdout_ids
        and record.reference_id not in holdout_ids
    ]

    missing_embeddings = len(read_manifest(path)) - len(candidates)
    if missing_embeddings:
        log.info("Aux union: %d manifest records excluded by holdout or missing embeddings.", missing_embeddings)

    cluster_tsv = manifest_cluster_tsv_path(cfg)
    if cfg.data.get("cluster_filter", True):
        if not cluster_tsv.exists():
            raise FileNotFoundError(
                f"cluster_filter=true but aux-union MMseqs2 cluster TSV is missing: "
                f"{cluster_tsv}. Run `python scripts/cluster_aux_manifest.py "
                f"aux={cfg.aux.get('name', '...')}`, or set data.cluster_filter=false."
            )
        before = len(candidates)
        candidates = _apply_cluster_filter_records(candidates, val_dp_ids, test_dp_ids, cluster_tsv)
        log.info("Aux union cluster filter removed %d / %d training records.", before - len(candidates), before)

    return sorted(candidates, key=lambda r: r.sample_id)


def _fasta_ids(fasta_path: str | Path) -> set[str]:
    return set(_parse_fasta(fasta_path).keys())


def make_splits(
    dp_to_uniprot: dict[str, str],
    caid3_dir: str | Path,
    caid2_dir: str | Path,
    mmseqs_cluster_tsv: str | Path | None = None,
) -> dict[str, set[str]]:
    """
    Compute train / val / test UniProt ID sets.

    Parameters
    ----------
    dp_to_uniprot     : {disprot_id: uniprot_id} from the DisProt curator JSON
    caid3_dir         : CAID3/ dir (test set — sealed). Holdout ids are the UNION
                        of its per-track FASTAs, never the under-covering master.
    caid2_dir         : CAID2/ dir (val set), same union rule.
    mmseqs_cluster_tsv: MMseqs2 easy-cluster TSV (rep\\tmember rows).
                        Training proteins sharing a cluster with any val or test
                        protein are removed.

    Returns
    -------
    {"train": set, "val": set, "test": set}  — UniProt IDs
    """

    def _to_uniprot(dp_ids: set[str]) -> set[str]:
        return {dp_to_uniprot[dp] for dp in dp_ids if dp in dp_to_uniprot}

    test_ids = _to_uniprot(holdout_ids(caid3_dir))
    val_ids = _to_uniprot(holdout_ids(caid2_dir)) - test_ids
    train_ids = set(dp_to_uniprot.values()) - test_ids - val_ids

    if mmseqs_cluster_tsv is not None:
        train_ids = _apply_cluster_filter(train_ids, val_ids, test_ids, mmseqs_cluster_tsv)

    return {"train": train_ids, "val": val_ids, "test": test_ids}


def _load_cluster_map(cluster_tsv: Path) -> dict[str, str]:
    """Parse MMseqs2 easy-cluster TSV → {member_id: representative_id}."""
    member_to_rep: dict[str, str] = {}
    for line in cluster_tsv.read_text().splitlines():
        parts = line.strip().split("\t")
        if len(parts) == 2:
            rep, member = parts
            member_to_rep[member] = rep
    return member_to_rep


def _apply_cluster_filter(
    train_ids: set[str],
    val_ids: set[str],
    test_ids: set[str],
    cluster_tsv: str | Path,
) -> set[str]:
    """
    Remove training proteins that share a cluster with any val or test protein.

    A training protein is removed if its MMseqs2 cluster representative is the
    same as the representative of any val or test protein.  Representatives that
    have no row in the TSV (i.e. proteins absent from the clustered FASTA) are
    treated as singletons — their own representative.

    Logs a breakdown of removed counts by holdout split.
    """
    member_to_rep = _load_cluster_map(Path(cluster_tsv))

    val_reps = {member_to_rep.get(v, v) for v in val_ids}
    test_reps = {member_to_rep.get(t, t) for t in test_ids}

    filtered: set[str] = set()
    n_val = n_test = n_both = 0
    for uid in train_ids:
        rep = member_to_rep.get(uid, uid)
        in_val = rep in val_reps
        in_test = rep in test_reps
        if in_val or in_test:
            if in_val and in_test:
                n_both += 1
            elif in_val:
                n_val += 1
            else:
                n_test += 1
        else:
            filtered.add(uid)

    log.info(
        "Cluster filter (30%% id): removed %d / %d training proteins " "(val-only %d, test-only %d, both %d). %d remain.",
        len(train_ids) - len(filtered),
        len(train_ids),
        n_val,
        n_test,
        n_both,
        len(filtered),
    )
    return filtered


def _apply_cluster_filter_records(
    records: list[SampleRecord],
    val_sample_ids: set[str],
    test_sample_ids: set[str],
    cluster_tsv: str | Path,
) -> list[SampleRecord]:
    member_to_rep = _load_cluster_map(Path(cluster_tsv))
    val_reps = {member_to_rep.get(v, v) for v in val_sample_ids}
    test_reps = {member_to_rep.get(t, t) for t in test_sample_ids}

    filtered: list[SampleRecord] = []
    n_val = n_test = n_both = 0
    for record in records:
        rep = member_to_rep.get(record.sample_id, record.sample_id)
        in_val = rep in val_reps
        in_test = rep in test_reps
        if in_val or in_test:
            if in_val and in_test:
                n_both += 1
            elif in_val:
                n_val += 1
            else:
                n_test += 1
            continue
        filtered.append(record)

    log.info(
        "Aux union cluster filter (30%% id): removed %d / %d records "
        "(val-only %d, test-only %d, both %d). %d remain.",
        len(records) - len(filtered),
        len(records),
        n_val,
        n_test,
        n_both,
        len(filtered),
    )
    return filtered


# ---------------------------------------------------------------------------
# Auxiliary Phase-1 bank study splits (one held-out val slice per aux task)
# ---------------------------------------------------------------------------

def build_aux_split_ids(cfg, task: str, dp_to_uniprot: dict[str, str]) -> dict[str, list[SampleRecord]]:
    """Train/val split for a single auxiliary Phase-1 bank study.

    Eligible proteins are those carrying a label for ``task`` (keys of the task's
    HDF5). They are deduplicated against CAID2/CAID3 by exact id AND — when
    cluster_filter is on — by MMseqs2 homology (30% id), exactly like the union
    training set, so no aux bank representation is ever shaped by a sealed-test
    protein. The val slice is held out cluster-aware; chezod reuses SETH CheZOD117
    when reconstructable (docs/SWEEP_BANK_DESIGN.md §6).

    Returns {"train": [SampleRecord], "val": [SampleRecord]} (sample_id = embedding
    key, label_id = HDF5 label key).
    """
    import h5py

    if task not in AUX_TASK_SPECS:
        raise ValueError(f"build_aux_split_ids called for non-aux task '{task}'")

    task_h5 = Path(cfg.paths.processed) / AUX_TASK_SPECS[task].h5_file
    if not task_h5.exists():
        raise FileNotFoundError(f"Aux label file missing for '{task}': {task_h5}")
    with h5py.File(task_h5, "r") as h:
        labeled = set(h.keys())

    manifest = manifest_path(cfg)
    if not manifest.exists():
        raise FileNotFoundError(
            f"Aux manifest missing: {manifest}. Run "
            f"`python scripts/build_aux_manifest.py aux={cfg.aux.get('name', 'a_all')}` first."
        )
    by_label: dict[str, SampleRecord] = {}
    for rec in read_manifest(manifest):
        by_label.setdefault(rec.label_id, rec)

    available = _discover_embedding_ids(Path(cfg.paths.embeddings))

    caid2_dp = holdout_ids(Path(cfg.paths.caid2))
    caid3_dp = holdout_ids(Path(cfg.paths.caid3))
    holdout = set(caid2_dp) | set(caid3_dp)
    holdout |= {dp_to_uniprot[d] for d in (caid2_dp | caid3_dp) if d in dp_to_uniprot}

    records: list[SampleRecord] = []
    for label_id in sorted(labeled):
        rec = by_label.get(label_id)
        sample_id = rec.sample_id if rec else label_id
        reference_id = rec.reference_id if rec else label_id
        if sample_id not in available:
            continue
        if sample_id in holdout or label_id in holdout or reference_id in holdout:
            continue
        records.append(
            SampleRecord(sample_id=sample_id, label_id=label_id,
                         reference_id=reference_id, sources=(task,))
        )

    if cfg.data.get("cluster_filter", True):
        tsv = manifest_cluster_tsv_path(cfg)
        if not tsv.exists():
            raise FileNotFoundError(
                f"cluster_filter=true but aux cluster TSV missing: {tsv}. Run "
                f"`python scripts/cluster_aux_manifest.py aux={cfg.aux.get('name', 'a_all')}`, "
                f"or set data.cluster_filter=false (dev/smoke only)."
            )
        before = len(records)
        records = _apply_cluster_filter_records(records, caid2_dp, caid3_dp, tsv)
        log.info("Aux [%s] homology filter removed %d / %d.", task, before - len(records), before)

    train, val = _split_aux_records(cfg, task, records)
    if not train or not val:
        raise ValueError(
            f"Aux split for '{task}' is degenerate: train={len(train)} val={len(val)} "
            f"from {len(records)} eligible proteins. Check embeddings/manifest/holdout filtering."
        )
    log.info("Aux split [%s]: train=%d val=%d (eligible=%d)", task, len(train), len(val), len(records))
    return {"train": train, "val": val}


def _split_aux_records(cfg, task: str, records: list[SampleRecord]) -> tuple[list[SampleRecord], list[SampleRecord]]:
    """Hold out a cluster-aware ~10% val slice (chezod reuses CheZOD117 when present)."""
    if task == "chezod_z":
        val_ids = _chezod117_ids(cfg)
        if val_ids:
            val = [r for r in records if r.sample_id in val_ids or r.label_id in val_ids]
            val_keys = {r.sample_id for r in val}
            train = [r for r in records if r.sample_id not in val_keys]
            if train and val:
                return train, val

    tsv = manifest_cluster_tsv_path(cfg)
    member_to_rep = _load_cluster_map(tsv) if tsv.exists() else {}
    train: list[SampleRecord] = []
    val: list[SampleRecord] = []
    for r in records:
        cluster = member_to_rep.get(r.sample_id, r.sample_id)
        # Deterministic ~10% holdout by cluster, so homologs never straddle train/val.
        bucket = int(hashlib.sha1(cluster.encode()).hexdigest(), 16) % 10
        (val if bucket == 0 else train).append(r)
    return train, val


def _chezod117_ids(cfg) -> set[str]:
    fasta = Path(cfg.paths.raw) / "chezod" / "SETH" / "datasets" / "CheZOD117_test_set_sequences.fasta"
    if not fasta.exists():
        return set()
    return set(_parse_fasta(fasta).keys())
