"""
One harmonize_* function per label source. Each writes one HDF5 file to
$SCRATCH/caid2026/processed/.

HDF5 layout per file:
  /{uniprot_id}/{label_name}   dataset: np.ndarray (int8 or float32)
  /{uniprot_id}/sequence       dataset: fixed-length ASCII string

Run via scripts/harmonize.py — not imported by training code.
"""
import os
from pathlib import Path

import h5py
import numpy as np

from caid.data.aux_parsers import (
    build_llps_labels,
    load_disprot_sequences,
    parse_chezod,
    parse_chezod_test_dir,
    parse_elm,
    parse_llps,
    parse_plddt_rsa,
)


def _out_path(processed_dir: str | Path, name: str) -> Path:
    out = Path(processed_dir)
    out.mkdir(parents=True, exist_ok=True)
    return out / name


def _write_h5(path: Path, data: dict[str, dict[str, np.ndarray]], overwrite: bool = False) -> None:
    """Write {uniprot_id: {label: array}} to HDF5. Sequences stored as bytes."""
    mode = "w" if overwrite else "a"
    with h5py.File(path, mode) as f:
        for uid, arrays in data.items():
            grp = f.require_group(uid)
            for name, arr in arrays.items():
                if name == "sequence":
                    # Store as fixed-length ASCII bytes
                    ds = grp.require_dataset(
                        "sequence",
                        shape=(1,),
                        dtype=h5py.special_dtype(vlen=str),
                        exact=False,
                    )
                    ds[0] = arr
                else:
                    if name in grp:
                        del grp[name]
                    grp.create_dataset(name, data=arr, compression="lzf")
    print(f"  wrote {len(data)} proteins → {path}")


#
# DisProt's 5 CAID label tracks (disprot.h5 family) are NOT built here. They are
# produced by scripts/build_disprot_labels.py, which replicates the official CAID
# reference method (GO-descendant binding, ECO-filtered nox, SIFTS observed mask).
# See docs/REFACTOR_DISPROT_LABELS.md. The harmonizers below build only the
# auxiliary label sources, using load_disprot_sequences for ID resolution.
#


def harmonize_chezod(
    train_scores_path: str | Path,
    train_fasta_path: str | Path,
    test_dir: str | Path,
    test_fasta_path: str | Path,
    disprot_json_path: str | Path,
    processed_dir: str | Path,
    overwrite: bool = False,
) -> Path:
    """Parse CheZOD training + test sets → chezod.h5.

    Sequences are matched against DisProt to resolve BMRB IDs → UniProt IDs.
    Unresolved entries are stored under their BMRB ID.
    """
    out = _out_path(processed_dir, "chezod.h5")
    if out.exists() and not overwrite:
        print(f"  {out} already exists, skipping")
        return out
    print("Parsing DisProt JSON for CheZOD sequence matching …")
    disprot_data = load_disprot_sequences(disprot_json_path)

    print("Parsing CheZOD training set …")
    train = parse_chezod(train_scores_path, train_fasta_path, disprot_data)
    print(f"  {len(train)} train proteins")

    print("Parsing CheZOD test set …")
    test = parse_chezod_test_dir(test_dir, test_fasta_path, disprot_data)
    print(f"  {len(test)} test proteins")

    combined = {**train, **test}
    print(f"  {len(combined)} total unique proteins")
    _write_h5(out, combined, overwrite=overwrite)
    return out


def harmonize_plddt_rsa(
    af_dirs: list[str | Path],
    disprot_json_path: str | Path,
    processed_dir: str | Path,
    overwrite: bool = False,
) -> Path:
    """Extract pLDDT + RSA from AlphaFoldDB CIF files → plddt_rsa.h5.

    Processes all AF structures across the provided organism directories.
    Filtered to UniProt IDs present in DisProt to keep output manageable.
    """
    out = _out_path(processed_dir, "plddt_rsa.h5")
    if out.exists() and not overwrite:
        print(f"  {out} already exists, skipping")
        return out
    print("Loading DisProt UniProt IDs for AF matching …")
    disprot_data = load_disprot_sequences(disprot_json_path)
    target_uniprots = set(disprot_data.keys())
    print(f"  {len(target_uniprots)} target UniProt IDs")

    print("Extracting pLDDT + RSA from AlphaFoldDB …")
    data = parse_plddt_rsa(af_dirs, target_uniprots)
    print(f"  {len(data)} proteins with AF structures")
    _write_h5(out, data, overwrite=overwrite)
    return out


def harmonize_llps(
    llpsdb_protein_xls: str | Path,
    phasepdb_json: str | Path,
    disprot_json_path: str | Path,
    processed_dir: str | Path,
    overwrite: bool = False,
) -> Path:
    """Parse LLPSDB Natural + PhaSepDB → llps.h5.

    Label: llps_driver ∈ {0, 1} stored as a length-1 int8 array (protein-level).
    Universe = union of all DisProt proteins + all LLPS positive IDs, so every
    training protein gets an explicit 0 or 1 label.
    """
    out = _out_path(processed_dir, "llps.h5")
    if out.exists() and not overwrite:
        print(f"  {out} already exists, skipping")
        return out
    print("Parsing LLPS sources …")
    llps_ids = parse_llps(llpsdb_protein_xls, phasepdb_json)
    print(f"  {len(llps_ids)} LLPS driver UniProt IDs (union LLPSDB + PhaSepDB)")

    print("Loading DisProt UniProt IDs …")
    disprot_data = load_disprot_sequences(disprot_json_path)
    all_ids = set(disprot_data.keys())

    data = build_llps_labels(llps_ids, all_ids)
    n_pos = sum(1 for d in data.values() if d["llps_driver"][0] == 1)
    print(f"  {len(data)} proteins total, {n_pos} positives ({100*n_pos/len(data):.1f}%)")
    _write_h5(out, data, overwrite=overwrite)
    return out


def harmonize_elm(
    instances_path: str | Path,
    classes_path: str | Path,
    processed_dir: str | Path,
    overwrite: bool = False,
) -> Path:
    """Parse ELM instances → elm.h5."""
    out = _out_path(processed_dir, "elm.h5")
    if out.exists() and not overwrite:
        print(f"  {out} already exists, skipping")
        return out
    print("Parsing ELM instances …")
    data = parse_elm(instances_path, classes_path)
    print(f"  {len(data)} proteins with ELM annotations")
    _write_h5(out, data, overwrite=overwrite)
    return out



