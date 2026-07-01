"""Manifest-backed sample records for union-mode auxiliary training."""

from __future__ import annotations

import json
import logging
import re
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import h5py

from caid.auxiliary import AUX_TASK_SPECS, active_aux_tasks
from caid.data.aux_parsers import _parse_fasta

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    label_id: str
    reference_id: str
    sources: tuple[str, ...]
    sequence: str = ""


def coerce_sample_records(items: list[str] | list[SampleRecord], dp_to_uniprot: dict[str, str]) -> list[SampleRecord]:
    if not items:
        return []
    if isinstance(items[0], SampleRecord):
        return list(items)  # type: ignore[arg-type]
    return [
        SampleRecord(
            sample_id=str(sample_id),
            label_id=dp_to_uniprot.get(str(sample_id), str(sample_id)),
            reference_id=str(sample_id),
            sources=("disprot",),
        )
        for sample_id in items
    ]


def manifest_path(cfg) -> Path:
    return Path(cfg.paths.raw) / "auxiliary" / f"{cfg.aux.name}_manifest.jsonl"


def manifest_fasta_path(cfg) -> Path:
    return Path(cfg.paths.raw) / "auxiliary" / f"{cfg.aux.name}_union.fasta"


def manifest_cluster_tsv_path(cfg) -> Path:
    return Path(cfg.paths.raw) / "auxiliary" / "clusters" / f"{cfg.aux.name}_clusters_30.tsv"


def read_manifest(path: str | Path) -> list[SampleRecord]:
    records: list[SampleRecord] = []
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            raw = json.loads(line)
            records.append(
                SampleRecord(
                    sample_id=raw["sample_id"],
                    label_id=raw["label_id"],
                    reference_id=raw.get("reference_id", raw["sample_id"]),
                    sources=tuple(raw.get("sources", [])),
                    sequence=raw.get("sequence", ""),
                )
            )
    return records


def write_manifest(records: list[SampleRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for record in records:
            fh.write(json.dumps(asdict(record), sort_keys=True) + "\n")


def write_manifest_fasta(records: list[SampleRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for record in records:
            if not record.sequence:
                continue
            fh.write(f">{record.sample_id}\n{_wrap(record.sequence)}\n")


def build_aux_manifest(cfg, dp_to_uniprot: dict[str, str], fetch_missing: bool = True) -> list[SampleRecord]:
    """Build union records for DisProt plus currently active auxiliary sources."""
    active = active_aux_tasks(cfg)
    records: dict[str, SampleRecord] = {}
    disprot_sequences = _load_disprot_records(cfg, dp_to_uniprot)
    records.update(disprot_sequences)

    seq_to_uniprot = {r.sequence: r.label_id for r in disprot_sequences.values() if r.sequence}
    local_sequences = _load_local_aux_sequences(cfg, seq_to_uniprot)
    uniprot_cache_path = Path(cfg.paths.raw) / "auxiliary" / "uniprot_sequences.json"
    uniprot_cache = _read_sequence_cache(uniprot_cache_path)
    cache_dirty = False

    for task in active:
        h5_path = Path(cfg.paths.processed) / AUX_TASK_SPECS[task].h5_file
        for label_id in _h5_keys(h5_path):
            sequence = _sequence_for_label(label_id, local_sequences, records, uniprot_cache)
            if not sequence and fetch_missing and _looks_like_uniprot(label_id):
                sequence = _fetch_uniprot_sequence(label_id)
                if sequence:
                    uniprot_cache[label_id] = sequence
                    cache_dirty = True
            if not sequence:
                log.warning("Skipping aux record without sequence: task=%s label_id=%s", task, label_id)
                continue
            sample_id = _sample_id_for_label(label_id, records)
            existing = records.get(sample_id)
            sources = _merge_sources(existing.sources if existing else (), (task,))
            records[sample_id] = SampleRecord(
                sample_id=sample_id,
                label_id=label_id,
                reference_id=existing.reference_id if existing else sample_id,
                sources=sources,
                sequence=existing.sequence if existing and existing.sequence else sequence,
            )

    if cache_dirty:
        _write_sequence_cache(uniprot_cache_path, uniprot_cache)
    return sorted(records.values(), key=lambda r: r.sample_id)


def _sample_id_for_label(label_id: str, records: dict[str, SampleRecord]) -> str:
    if label_id in records:
        return label_id
    for record in records.values():
        if record.label_id == label_id:
            return record.sample_id
    return label_id


def _load_disprot_records(cfg, dp_to_uniprot: dict[str, str]) -> dict[str, SampleRecord]:
    """DisProt training roster for the aux union, sourced from the configured
    training label file (cfg.data.h5_files[0]) so it always matches the active
    label pipeline / variant — never a stale disprot_train.fasta snapshot.

    The training h5 is keyed by UniProt acc; we recover dp_id via the inverse of
    dp_to_uniprot for the SampleRecord ids.
    """
    import h5py

    acc_to_dp = {acc: dp for dp, acc in dp_to_uniprot.items()}
    train_h5 = Path(cfg.paths.processed) / list(cfg.data.h5_files)[0]
    records: dict[str, SampleRecord] = {}
    with h5py.File(train_h5, "r") as f:
        for acc in f.keys():
            dp_id = acc_to_dp.get(acc, acc)
            seq = f[acc]["sequence"][0]
            seq = seq.decode() if isinstance(seq, bytes) else str(seq)
            records[dp_id] = SampleRecord(
                sample_id=dp_id,
                label_id=acc,
                reference_id=dp_id,
                sources=("disprot",),
                sequence=seq,
            )
    return records


def _load_local_aux_sequences(cfg, seq_to_uniprot: dict[str, str]) -> dict[str, str]:
    sequences: dict[str, str] = {}

    seth = Path(cfg.paths.raw) / "chezod" / "SETH" / "datasets"
    for fasta in [
        seth / "CheZOD1174_training_set_sequences.fasta",
        seth / "CheZOD117_test_set_sequences.fasta",
    ]:
        if not fasta.exists():
            continue
        for bmrb_id, seq in _parse_fasta(fasta).items():
            label_id = seq_to_uniprot.get(seq, bmrb_id)
            sequences[label_id] = seq

    llps_xls = Path(cfg.paths.raw) / "llps" / "llpsdb" / "LLPS_Natural_protein" / "protein.xls"
    if llps_xls.exists():
        try:
            import xlrd

            wb = xlrd.open_workbook(str(llps_xls))
            sh = wb.sheets()[0]
            for i in range(1, sh.nrows):
                uid = str(sh.cell_value(i, 5)).strip()
                raw_seq = str(sh.cell_value(i, 11)).strip()
                seq = _clean_llps_sequence(raw_seq)
                if uid and seq:
                    sequences[uid] = seq
        except Exception as exc:
            log.warning("Could not read LLPSDB sequences from %s: %s", llps_xls, exc)

    return sequences


def _h5_keys(path: Path) -> list[str]:
    with h5py.File(path, "r") as h5:
        return list(h5.keys())


def _sequence_for_label(
    label_id: str,
    local_sequences: dict[str, str],
    records: dict[str, SampleRecord],
    uniprot_cache: dict[str, str],
) -> str:
    if label_id in local_sequences:
        return local_sequences[label_id]
    if label_id in records and records[label_id].sequence:
        return records[label_id].sequence
    for record in records.values():
        if record.label_id == label_id and record.sequence:
            return record.sequence
    return uniprot_cache.get(label_id, "")


def _read_sequence_cache(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}


def _write_sequence_cache(path: Path, cache: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2, sort_keys=True))


def _fetch_uniprot_sequence(uid: str) -> str:
    url = f"https://rest.uniprot.org/uniprotkb/{uid}.fasta"
    try:
        with urllib.request.urlopen(url, timeout=20) as response:
            text = response.read().decode()
    except Exception as exc:
        log.warning("Could not fetch UniProt sequence for %s: %s", uid, exc)
        return ""
    lines = [line.strip() for line in text.splitlines() if line and not line.startswith(">")]
    return _clean_sequence("".join(lines))


def _clean_llps_sequence(raw: str) -> str:
    if raw.startswith(">"):
        parts = raw.split(";")
        raw = "".join(parts[1:]) if len(parts) > 1 else raw
    return _clean_sequence(raw)


def _clean_sequence(seq: str) -> str:
    return re.sub(r"[^A-Za-z]", "", seq).upper()


def _looks_like_uniprot(label_id: str) -> bool:
    return bool(re.match(r"^[A-Z0-9]{6,10}(-[0-9]+)?$", label_id)) and not label_id.isdigit()


def _merge_sources(*source_groups: tuple[str, ...]) -> tuple[str, ...]:
    merged: list[str] = []
    for group in source_groups:
        for source in group:
            if source not in merged:
                merged.append(source)
    return tuple(merged)


def _wrap(seq: str, width: int = 80) -> str:
    return "\n".join(seq[i : i + width] for i in range(0, len(seq), width))
