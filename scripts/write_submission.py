"""
Write CAID-format submission files for the final ensemble (docs/POSTSWEEP.md step 8).

This is the last post-sweep stage and the engine the submission container runs. It follows
the official CAID developer guidelines (caid.idpcentral.org/challenge#participate):

  * INPUT  : a multi-sequence FASTA + per-residue AMPLIFY-120m embeddings.
  * OUTPUT : one CAID file PER PROTEIN PER FLAVOR — `<out>/<flavor>/<id>.caid` — plus a
             `<out>/timings.csv` recording per-sequence prediction time (ms). Flavors are the
             5 CAID tracks (disorder_pdb, disorder_nox, binding, binding_idr, linker).
  * The `.caid` lines are `pos\\tAA\\tscore\\tbinary` (1-based, continuous score in [0,1] to 3
    decimals; binary = `score >= calibrated threshold` from thresholds.json — blank if that
    artifact is absent, in which case CAID F1-maximises it).
  * Runs CPU-only, no internet, bounded threads — meets the CAID limits.

Per protein:                       (long sequences handled at BOTH levels below)
    embeddings (.npy/.h5, INPUT) → bank-trunk forward → f_combined assembly
        → 5-head ensemble (windowed, W=train window, triangular blend) → mean prob
        → Gaussian smooth (sigma*) → interpolate dropped ambiguous AAs to full FASTA length
        → threshold to binary → write <flavor>/<id>.caid (continuous score + binary state)

Embedding modes (Q: offline .npy | offline .h5 | online):
  --emb-dir DIR   offline: a directory of our extractor's per-protein .npy files
                  (<id>.npy + _logits/_surprisal/_red/_positions). The CAID-compliant path:
                  embeddings precomputed elsewhere and mounted (image stays pLM-free).
  --emb-h5  PATH  offline: a single .h5 (group per id) OR a dir of <id>.h5; materialised to
                  per-protein .npy under --work-dir. Schema: per protein group with datasets
                  `hidden` (n_layers,L,D) + `surprisal`,`red`,`positions` (+ optional `logits`).
  --online        dev/local only (NOT the sealed CAID run — that has no internet): fetch
                  AMPLIFY from HuggingFace and extract embeddings in-container. Needs the
                  pLM-enabled image (transformers; build with --build-arg WITH_PLM=1).

The image never bundles AMPLIFY weights (CAID rule). The verified `--emb-dir/--emb-h5` entry
path imports NO transformers/xformers/wandb/optuna; `--online` lazily imports the extractor.

Bank reps are regenerated for the (sealed) targets by reusing
`extract_bank._extract_one_trunk` with a pre-resolved trunk config (no _apply_hp / sweep
import). Bank dirs are named `bank_<hash>` to match the basenames the heads trained against
(FeatureBuilder sorts bank_dirs by name → learned per-bank weights stay aligned).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from caid.data.dataset import ProteinDataset
from caid.data.manifest import SampleRecord
from caid.features.builder import build_feature_cache, make_feature_builder
from caid.postprocess import gaussian_smooth, interpolate_full_length
from caid.tasks import PRIMARY_TASKS
from scripts.extract_bank import _extract_one_trunk
from scripts.predict import _predict_one, load_promoted_model

log = logging.getLogger("write_submission")

_BANK_DONE = ".bank_done"
_EMB_SIDECARS = ("logits", "surprisal", "red", "positions")  # h5 dataset names → <id>_<name>.npy


# ---------------------------------------------------------------------------
# FASTA parsing → target records
# ---------------------------------------------------------------------------

def records_from_fasta(fasta_path: str | Path) -> list[SampleRecord]:
    """Parse a standard FASTA into label-less target SampleRecords.

    Header id is sample_id == label_id == reference_id (the `.caid` files are keyed by it,
    matching the CAID reference FASTAs). Lines that are entirely digits are skipped — defends
    against feeding a CAID *reference* FASTA (header / sequence / 0-1 label triplets).
    """
    records: list[SampleRecord] = []
    cur_id: str | None = None
    cur_seq: list[str] = []

    def flush() -> None:
        if cur_id is not None:
            records.append(SampleRecord(cur_id, cur_id, cur_id, ("target",), "".join(cur_seq)))

    with open(fasta_path) as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush()
                cur_id = line[1:].split()[0]
                cur_seq = []
            elif line.isdigit():
                continue  # reference-FASTA label line — not sequence
            else:
                cur_seq.append(line)
    flush()
    if not records:
        raise ValueError(f"No sequences parsed from {fasta_path}.")
    return records


def _write_fasta(records: list[SampleRecord], path: Path) -> None:
    with open(path, "w") as fh:
        for r in records:
            fh.write(f">{r.sample_id}\n{r.sequence}\n")


# ---------------------------------------------------------------------------
# Embedding resolution: offline .npy dir | offline .h5 | online (HF fetch)
# ---------------------------------------------------------------------------

def resolve_embeddings(args, records: list[SampleRecord], work_dir: Path, device) -> Path:
    """Return the per-protein .npy embedding directory the rest of the pipeline reads."""
    if args.online:
        return _extract_online(records, args, work_dir, device)
    if args.emb_h5:
        return _materialize_h5(Path(args.emb_h5), [r.sample_id for r in records], work_dir / "emb")
    return Path(args.emb_dir)


def _materialize_h5(src: Path, ids: list[str], out: Path) -> Path:
    """Explode CAID-provided .h5 embeddings into our per-protein .npy layout under `out`.

    `src` is either a single .h5 with one group per protein id, or a directory of `<id>.h5`.
    Each protein group must hold `hidden` (n_layers,L,D) + `surprisal`,`red`,`positions`
    (+ optional `logits`). This is the schema we produce/coordinate with the organizers.
    """
    import h5py

    out.mkdir(parents=True, exist_ok=True)

    def dump(gid: str, grp) -> None:
        if "hidden" not in grp:
            raise KeyError(f"h5 group {gid!r} has no 'hidden' dataset (got {list(grp.keys())}).")
        np.save(out / f"{gid}.npy", np.asarray(grp["hidden"]))
        for sc in _EMB_SIDECARS:
            if sc in grp:
                np.save(out / f"{gid}_{sc}.npy", np.asarray(grp[sc]))

    if src.is_dir():
        for gid in ids:
            p = src / f"{gid}.h5"
            if not p.exists():
                raise FileNotFoundError(f"{p} missing for target {gid}.")
            with h5py.File(p, "r") as f:
                dump(gid, f[gid] if gid in f else f)
    else:
        with h5py.File(src, "r") as f:
            for gid in ids:
                if gid not in f:
                    raise KeyError(f"{src} has no group for target {gid}.")
                dump(gid, f[gid])
    log.info("Materialised %d proteins from %s → %s", len(ids), src, out)
    return out


def _extract_online(records: list[SampleRecord], args, work_dir: Path, device) -> Path:
    """Dev/local only: fetch AMPLIFY from HF and extract embeddings (needs transformers)."""
    from caid.features.extractor import extract_and_save  # lazy: only the WITH_PLM image has it

    emb = work_dir / "emb"
    emb.mkdir(parents=True, exist_ok=True)
    fasta = work_dir / "targets_online.fasta"
    _write_fasta(records, fasta)
    log.info("ONLINE mode: extracting embeddings with %s (NOT a no-internet CAID run)", args.model_name)
    extract_and_save(
        fasta_path=fasta, output_dir=emb, model_name=args.model_name,
        max_len=args.max_len, overlap=args.overlap,
        device_str=("cuda" if device.type == "cuda" else "cpu"), skip_existing=True,
    )
    return emb


# ---------------------------------------------------------------------------
# Bank-rep regeneration for the targets
# ---------------------------------------------------------------------------

def regenerate_bank(bank_root: Path, emb_dir: Path, ids: list[str], work_dir: Path, device) -> list[str]:
    """Forward every target embedding through each distinct Phase-1 trunk → bank reps.

    Reuses extract_bank's per-trunk forward (same trunk + layer_weights handling as training).
    Writes `work_dir/bank_<hash>/<id>.npy` (1,L,640) — the same dir basename the heads trained
    against. Returns the sorted dir list.
    """
    out_dirs: list[str] = []
    subdirs = sorted(p for p in bank_root.iterdir() if p.is_dir() and p.name.startswith("bank_"))
    if not subdirs:
        raise FileNotFoundError(f"No bank_<hash>/ subdirs under {bank_root} (run collect_artifacts.py).")
    for hash_dir in subdirs:
        trunk_cfg = OmegaConf.load(hash_dir / "trunk_config.yaml")
        with open_dict(trunk_cfg):
            trunk_cfg.paths.embeddings = str(emb_dir)
        out_dir = work_dir / hash_dir.name
        if not (out_dir / _BANK_DONE).exists():
            info = {"trunk_path": str(hash_dir / "trunk.pt"), "params": {}}
            _extract_one_trunk(trunk_cfg, lambda c, p: trunk_cfg, info, out_dir, ids, device)
            (out_dir / _BANK_DONE).touch()
        out_dirs.append(str(out_dir))
    return sorted(out_dirs, key=lambda p: Path(p).name)


# ---------------------------------------------------------------------------
# Model loading + per-protein ensemble prediction
# ---------------------------------------------------------------------------

def _override_paths(cfg, emb_dir: Path, bank_dirs: list[str], caches: Path):
    """Point a checkpoint's config at the container's local embeddings / bank / cache."""
    with open_dict(cfg):
        cfg.paths.embeddings = str(emb_dir)
        cfg.paths.caches = str(caches)
        cfg.features.bank_dirs = list(bank_dirs)
    return cfg


def load_models(artifacts: Path, tasks: list[str], emb_dir: Path, bank_dirs: list[str],
                caches: Path, device) -> tuple[dict, int, int]:
    """Load each task's head ensemble. Returns ({task: [(model, cfg)]}, window_len, stride)."""
    models: dict[str, list] = {}
    W = stride = None
    for task in tasks:
        head_dirs = sorted(p for p in (artifacts / "heads" / task).glob("m*") if p.is_dir())
        if not head_dirs:
            log.warning("No head checkpoints for task %s — skipping.", task)
            continue
        members = []
        for md in head_dirs:
            model, cfg = load_promoted_model(md, task)
            _override_paths(cfg, emb_dir, bank_dirs, caches)
            members.append((model.to(device), cfg))
            if W is None:
                W = int(cfg.train.get("val_window_len") or cfg.train.get("train_window_len") or 2048)
                stride = max(1, W // 2)
        models[task] = members
        log.info("Task %s: %d ensemble member(s)", task, len(members))
    if not models:
        raise RuntimeError(f"No head checkpoints under {artifacts / 'heads'}.")
    return models, W, stride


def write_caid_protein(path: Path, pid: str, seq: str, scores: np.ndarray, threshold: float | None) -> None:
    """Write one protein's `.caid` block: `>id` then `pos\\tAA\\tscore\\tbinary`.

    binary = `int(score >= threshold)`, or blank when `threshold is None` (CAID F1-maximises it).
    """
    if len(scores) != len(seq):  # interpolation guarantees this; guard anyway
        raise ValueError(f"{pid}: {len(scores)} scores vs {len(seq)} residues.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fh.write(f">{pid}\n")
        for i, (aa, s) in enumerate(zip(seq, scores), start=1):
            s = min(max(float(s), 0.0), 1.0)
            state = "" if threshold is None else str(int(s >= threshold))
            fh.write(f"{i}\t{aa}\t{s:.3f}\t{state}\n")


def write_timings(path: Path, method: str, timings: dict[str, float]) -> None:
    """CAID timings.csv: a comment header then `sequence,milliseconds` rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fh.write(f"# Running {method}, started {datetime.now().strftime('%a %b %d %H:%M:%S %Y')}\n")
        fh.write("sequence,milliseconds\n")
        for pid, ms in timings.items():
            fh.write(f"{pid},{round(ms)}\n")


@torch.no_grad()
def predict_and_write(records, models, W, stride, blend, sigma_cfg, thr_cfg, family,
                      out_dir: Path, work_dir: Path, device, method_name: str) -> None:
    """Per-protein ensemble → smooth → interpolate → write `<flavor>/<id>.caid`, timing each.

    Protein-major so each sequence's prediction time is measured directly (CAID timings.csv).
    The feature cache is built ONCE over all targets (memmap, low RAM); per-protein cost is the
    25 forward passes (5 tasks × 5 members) + smoothing + interpolation.
    """
    tasks = list(models.keys())
    base_cfg = models[tasks[0]][0][1]                     # any head cfg (paths already overridden)
    builder = make_feature_builder(base_cfg, Path(base_cfg.paths.embeddings))
    ids = [r.sample_id for r in records]
    cache = build_feature_cache(builder, ids, Path(base_cfg.paths.caches), split="targets")
    ds = ProteinDataset(records, cache, h5_paths=[], dp_to_uniprot={}, active_tasks=tasks,
                        training=False, deterministic_windows=False, max_window_len=0)

    timings: dict[str, float] = {}
    for i, r in enumerate(records):
        item = ds[i]
        try:
            positions = builder.load_positions(r.sample_id)   # embedding→FASTA index map
        except (FileNotFoundError, OSError):
            positions = None                                  # interpolate falls back gracefully
        t0 = time.perf_counter()
        for task in tasks:
            probs = np.mean(
                [_predict_one(m, item, task, device, W, stride, blend) for m, _ in models[task]],
                axis=0,
            )
            sig = float(sigma_cfg.get(task, {}).get(family, {}).get("sigma", 0.0))
            thr = thr_cfg.get(task, {}).get(family, {}).get("threshold")  # None → blank binary
            full = interpolate_full_length(gaussian_smooth(probs, sig), positions, len(r.sequence))
            write_caid_protein(out_dir / task / f"{r.sample_id}.caid", r.sample_id, r.sequence, full, thr)
        timings[r.sample_id] = (time.perf_counter() - t0) * 1000.0
        if (i + 1) % 50 == 0:
            log.info("  predicted %d / %d proteins", i + 1, len(records))

    write_timings(out_dir / "timings.csv", method_name, timings)
    log.info("Wrote %d proteins × %d flavors + timings.csv → %s", len(records), len(tasks), out_dir)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run(args) -> None:
    if args.threads:
        torch.set_num_threads(int(args.threads))
        os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))

    artifacts = Path(args.artifacts_dir)
    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "caches").mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))

    tasks = args.tasks.split(",") if args.tasks else list(PRIMARY_TASKS)
    sigma_cfg = json.loads((artifacts / "sigma.json").read_text())
    thr_path = artifacts / "thresholds.json"
    if thr_path.exists():
        thr_cfg = json.loads(thr_path.read_text())
    else:
        thr_cfg = {}
        log.warning("thresholds.json absent — binary column left blank (CAID will F1-maximise it).")

    records = records_from_fasta(args.fasta)
    log.info("Loaded %d target proteins from %s (device=%s)", len(records), args.fasta, device)

    emb_dir = resolve_embeddings(args, records, work_dir, device)
    missing = [r.sample_id for r in records if not (emb_dir / f"{r.sample_id}.npy").exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} target(s) lack embeddings in {emb_dir} (e.g. {missing[:5]}). "
            f"Provide --emb-dir/--emb-h5, or use --online."
        )

    bank_dirs = regenerate_bank(artifacts / "bank", emb_dir, [r.sample_id for r in records], work_dir, device)
    log.info("Bank reps ready: %s", [Path(d).name for d in bank_dirs])

    models, W, stride = load_models(artifacts, tasks, emb_dir, bank_dirs, work_dir / "caches", device)
    predict_and_write(records, models, W, stride, args.blend, sigma_cfg, thr_cfg, args.family,
                      out_dir, work_dir, device, args.method_name)
    log.info("Done. Submission files in %s", out_dir)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Write CAID-format submission files (per protein per flavor).")
    p.add_argument("--fasta", required=True, help="Target FASTA (sealed CAID targets).")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--emb-dir", help="Offline: dir of our extractor's per-protein .npy files.")
    src.add_argument("--emb-h5", help="Offline: a single .h5 (group/protein) or a dir of <id>.h5.")
    src.add_argument("--online", action="store_true", help="Dev only: fetch AMPLIFY from HF + extract (needs internet + the WITH_PLM image).")
    p.add_argument("--artifacts-dir", required=True, help="Collected artifacts (bank/, heads/, sigma.json).")
    p.add_argument("--out-dir", required=True, help="Output root; writes <flavor>/<id>.caid + timings.csv.")
    p.add_argument("--work-dir", default="/tmp/caid_submission", help="Scratch for bank reps, feature cache, h5/online embeddings.")
    p.add_argument("--family", default="submission", choices=["submission", "benchmark"], help="Which sigma family (default submission).")
    p.add_argument("--method-name", default="DisAMPLIFY", help="Method name for the timings.csv header.")
    p.add_argument("--tasks", default="", help="Comma-separated subset; default = all 5 primary tracks.")
    p.add_argument("--device", default="auto", help="'auto' | 'cuda' | 'cpu' (CAID runs CPU-only).")
    p.add_argument("--threads", type=int, default=0, help="torch/OMP thread cap (CAID allows ≤24; 0 = leave default).")
    p.add_argument("--blend", default="triangular", choices=["triangular", "uniform", "center"], help="Window-combine mode for proteins > training window.")
    p.add_argument("--model-name", default="flair-bio/amplify-120m", help="(online) HF model id.")
    p.add_argument("--max-len", type=int, default=2046, help="(online) AMPLIFY window length (match training extraction).")
    p.add_argument("--overlap", type=int, default=256, help="(online) sliding-window overlap (match training extraction).")
    return p


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(build_parser().parse_args())
