"""MMseqs2 clustering helpers for aux-union manifests."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from caid.data.aux_parsers import _parse_fasta
from caid.data.manifest import manifest_cluster_tsv_path, manifest_fasta_path


def default_thread_count(default: int = 4) -> int:
    for name in ("SLURM_CPUS_PER_TASK", "OMP_NUM_THREADS"):
        raw = os.environ.get(name)
        if not raw:
            continue
        try:
            value = int(raw)
        except ValueError:
            continue
        if value > 0:
            return value
    return os.cpu_count() or default


def run_aux_mmseqs_cluster(cfg, manifest_fasta: str | Path | None = None, threads: int | None = None) -> Path:
    """Cluster an existing aux union FASTA against CAID2/CAID3 holdout FASTAs.

    The final cluster TSV is replaced only after MMseqs2 succeeds, so a failed
    run does not destroy an existing valid TSV.
    """
    manifest_fasta = Path(manifest_fasta) if manifest_fasta is not None else manifest_fasta_path(cfg)
    if not manifest_fasta.exists():
        raise FileNotFoundError(f"Aux union FASTA is missing: {manifest_fasta}")

    out_dir = Path(cfg.paths.raw) / "auxiliary" / "clusters"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_id = os.environ.get("SLURM_JOB_ID") or str(os.getpid())
    cluster_tsv = manifest_cluster_tsv_path(cfg)
    final_combined_fasta = out_dir / f"{cfg.aux.name}_cluster_input.fasta"
    tmp_combined_fasta = out_dir / f".{cfg.aux.name}_cluster_input_{run_id}.fasta"
    cluster_prefix = out_dir / f".{cfg.aux.name}_clusters_30_{run_id}"
    tmp_dir = out_dir / f".{cfg.aux.name}_mmseqs_tmp_{run_id}"
    candidate_tsv = Path(f"{cluster_prefix}_cluster.tsv")

    _cleanup_run_artifacts(cluster_prefix, tmp_combined_fasta, tmp_dir)
    _write_cluster_input(cfg, manifest_fasta, tmp_combined_fasta)

    n_threads = int(threads or default_thread_count())
    cmd = [
        "mmseqs",
        "easy-cluster",
        str(tmp_combined_fasta),
        str(cluster_prefix),
        str(tmp_dir),
        "--min-seq-id",
        "0.30",
        "--cov-mode",
        "0",
        "-c",
        "0.80",
        "--cluster-mode",
        "1",
        "--threads",
        str(n_threads),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    if not candidate_tsv.exists():
        raise FileNotFoundError(f"MMseqs2 did not produce expected cluster TSV: {candidate_tsv}")
    if candidate_tsv.stat().st_size == 0:
        raise RuntimeError(f"MMseqs2 produced an empty cluster TSV: {candidate_tsv}")

    os.replace(candidate_tsv, cluster_tsv)
    os.replace(tmp_combined_fasta, final_combined_fasta)
    _cleanup_run_artifacts(cluster_prefix, None, tmp_dir)
    return cluster_tsv


def _holdout_sequences(caid_dir: Path) -> dict[str, str]:
    """Collect {dp_id: sequence} across all per-track reference FASTAs in a CAID dir.

    Uses the per-track union, never the master ``CAIDx.fasta`` — the CAID3 master
    covers only 232/319 proteins, so clustering aux proteins against it would miss
    homologs of the 87 uncovered test proteins.
    """
    from caid.data.splits import _HOLDOUT_TRACKS

    seqs: dict[str, str] = {}
    for track in _HOLDOUT_TRACKS:
        f = caid_dir / f"{track}.fasta"
        if f.exists():
            for dp_id, seq in _parse_fasta(f).items():
                seqs.setdefault(dp_id, seq)
    return seqs


def _write_cluster_input(cfg, manifest_fasta: Path, out_path: Path) -> None:
    caid2 = _holdout_sequences(Path(cfg.paths.caid2))
    caid3 = _holdout_sequences(Path(cfg.paths.caid3))

    with open(out_path, "w") as out:
        text = manifest_fasta.read_text()
        out.write(text)
        if text and not text.endswith("\n"):
            out.write("\n")
        for dp_id, seq in sorted({**caid2, **caid3}.items()):
            out.write(f">{dp_id}\n{seq}\n")


def _cleanup_run_artifacts(cluster_prefix: Path, combined_fasta: Path | None, tmp_dir: Path) -> None:
    if combined_fasta is not None:
        combined_fasta.unlink(missing_ok=True)
    for suffix in ("_cluster.tsv", "_rep_seq.fasta", "_all_seqs.fasta"):
        Path(f"{cluster_prefix}{suffix}").unlink(missing_ok=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
