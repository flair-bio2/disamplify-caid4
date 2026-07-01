"""
One parse_* function per auxiliary data source.
Each returns dict[uniprot_id, dict[label_name, np.ndarray]].
Integer tracks use -1 as the unknown/masked sentinel.
Continuous tracks use NaN for missing values.
"""
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

# The 5 CAID label tracks (disprot.h5 family) are built by
# scripts/build_disprot_labels.py — the CAID reference method. This module holds
# only the auxiliary parsers (CheZOD / pLDDT-RSA / ELM / LLPS), the SIFTS observed
# mask used by that pipeline, FASTA helpers, and a DisProt sequence loader.














def _parse_fasta(fasta_path: str | Path) -> dict[str, str]:
    """Return {header: sequence} from a FASTA file. Header is the full line after '>'."""
    seqs: dict[str, str] = {}
    header = None
    buf: list[str] = []
    for line in Path(fasta_path).read_text().splitlines():
        if line.startswith(">"):
            if header is not None:
                seqs[header] = "".join(buf)
            header = line[1:].strip()
            buf = []
        elif header is not None:
            buf.append(line.strip())
    if header is not None:
        seqs[header] = "".join(buf)
    return seqs






def parse_sifts(
    sifts_dir: str | Path,
    target_uniprots: set[str],
) -> dict[str, np.ndarray]:
    """Build per-residue observed masks from the SIFTS bulk observed-segments file.

    Reads:
        <sifts_dir>/uniprot_segments_observed.tsv.gz

    Downloaded by scripts/fetch_sifts.py from:
        https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/uniprot_segments_observed.tsv.gz

    File format — tab-separated, one comment line then header, then data:
        PDB  CHAIN  SP_PRIMARY  RES_BEG  RES_END  PDB_BEG  PDB_END  SP_BEG  SP_END

    SP_PRIMARY is the UniProt accession. SP_BEG / SP_END are 1-indexed, inclusive
    UniProt residue positions. Every row is observed by construction (the file only
    contains resolved segments). Taking the union of SP_BEG..SP_END for a given
    SP_PRIMARY gives the set of residues resolved in ANY PDB chain — exactly CAID's
    definition for Disorder-PDB negatives.

    Parameters
    ----------
    sifts_dir : directory containing uniprot_segments_observed.tsv.gz.
    target_uniprots : set of UniProt accessions to build masks for.

    Returns
    -------
    dict[uniprot_id, np.ndarray(bool, shape=(L,))]
        True where the residue is observed in at least one PDB structure.
        Array length = max(SP_END) seen for that protein — callers must trim or
        zero-extend to match the DisProt sequence length.
    """
    sifts_dir = Path(sifts_dir)
    bulk = sifts_dir / "uniprot_segments_observed.tsv.gz"
    if not bulk.exists():
        raise FileNotFoundError(
            f"SIFTS bulk file not found: {bulk}\n"
            "Run: python scripts/fetch_sifts.py"
        )

    # Accumulate (SP_BEG, SP_END) segments per target accession.
    segments: dict[str, list[tuple[int, int]]] = {acc: [] for acc in target_uniprots}

    with gzip.open(bulk, "rt") as fh:
        for line in fh:
            if line.startswith("#") or line.startswith("PDB"):
                continue
            parts = line.split("\t")
            if len(parts) < 9:
                continue
            acc = parts[2]
            if acc not in segments:
                continue
            try:
                sp_beg = int(parts[7])
                sp_end = int(parts[8])
            except ValueError:
                continue
            if sp_end >= sp_beg:
                segments[acc].append((sp_beg, sp_end))

    result: dict[str, np.ndarray] = {}
    for acc, segs in segments.items():
        if not segs:
            continue
        max_pos = max(e for _, e in segs)
        mask = np.zeros(max_pos, dtype=bool)
        for beg, end in segs:
            mask[beg - 1:end] = True
        result[acc] = mask

    return result






def load_disprot_sequences(json_path: str | Path) -> dict[str, dict[str, str]]:
    """Return {acc: {"sequence": seq}} from a DisProt JSON dump.

    Lightweight sequence lookup for the auxiliary harmonizers (CheZOD / pLDDT /
    LLPS) that only need DisProt sequences to resolve IDs. Handles both the public
    ``{"data": [...]}`` dump and the bare-list curator export. The 5 CAID label
    tracks are NOT built here — they come from scripts/build_disprot_labels.py.
    """
    with open(json_path) as fh:
        data = json.load(fh)
    proteins = data if isinstance(data, list) else data.get("data", [])
    return {
        p["acc"]: {"sequence": p["sequence"]}
        for p in proteins
        if p.get("acc") and p.get("sequence")
    }


def parse_caid_fasta(fasta_path: str | Path) -> dict[str, tuple[str, np.ndarray]]:
    """Parse a CAID reference fasta (sequence + label line per protein).

    Returns dict[disprot_id, (sequence, label_array)] where label_array is int8
    with 1=positive, 0=negative, -1=unknown (from '-' characters).
    """
    entries: dict[str, tuple[str, np.ndarray]] = {}
    lines = Path(fasta_path).read_text().splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith(">"):
            acc = lines[i][1:].strip()
            seq = lines[i + 1].strip()
            lab_str = lines[i + 2].strip()
            lab = np.array(
                [1 if c == "1" else (0 if c == "0" else -1) for c in lab_str],
                dtype=np.int8,
            )
            entries[acc] = (seq, lab)
            i += 3
        else:
            i += 1
    return entries






def parse_chezod(
    scores_path: str | Path,
    fasta_path: str | Path,
    disprot_data: dict[str, dict],
) -> dict[str, dict[str, np.ndarray]]:
    """Parse CheZOD training scores and match to UniProt IDs via sequence matching.

    The CheZOD file uses BMRB entry IDs as headers (e.g. '>26672').
    We sequence-match against DisProt to find UniProt accessions.
    Unmatched entries are stored under the BMRB ID directly.

    Parameters
    ----------
    scores_path : path to CheZOD*_CheZOD_scores.txt  (BMRB_id: z1, z2, ...)
    fasta_path  : path to matching CheZOD*_sequences.fasta
    disprot_data: output of parse_disprot() — used for sequence lookup

    Returns
    -------
    dict[uniprot_or_bmrb_id, {"chezod_z": np.ndarray (float32, NaN for 999)}]
    """
    # Build sequence → UniProt map from DisProt
    seq_to_uniprot: dict[str, str] = {
        v["sequence"]: k for k, v in disprot_data.items()
    }

    bmrb_to_seq = _parse_fasta(fasta_path)

    # Parse scores file: "BMRB_id:\tz1, z2, ..." — 999 means missing
    result: dict[str, dict[str, np.ndarray]] = {}
    for raw_line in Path(scores_path).read_text().splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        parts = raw_line.split(":\t", 1)
        if len(parts) != 2:
            continue
        bmrb_id, scores_str = parts
        bmrb_id = bmrb_id.strip()
        zscores = np.array([float(x.strip()) for x in scores_str.split(",")], dtype=np.float32)
        zscores[zscores == 999.0] = np.nan

        # Resolve to UniProt if possible
        seq = bmrb_to_seq.get(bmrb_id, "")
        uid = seq_to_uniprot.get(seq, bmrb_id)

        result[uid] = {"chezod_z": zscores}

    return result


def parse_chezod_test_dir(
    test_dir: str | Path,
    fasta_path: str | Path,
    disprot_data: dict[str, dict],
) -> dict[str, dict[str, np.ndarray]]:
    """Parse the CheZOD test set (one file per BMRB entry: 'AA pos zscore' rows)."""
    seq_to_uniprot: dict[str, str] = {
        v["sequence"]: k for k, v in disprot_data.items()
    }

    bmrb_to_seq = _parse_fasta(fasta_path)

    result: dict[str, dict[str, np.ndarray]] = {}
    test_dir = Path(test_dir)
    for score_file in sorted(test_dir.glob("zscores*.txt")):
        bmrb_id = score_file.stem.replace("zscores", "")
        rows = []
        for line in score_file.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) == 3:
                rows.append(float(parts[2]))
        if not rows:
            continue
        zscores = np.array(rows, dtype=np.float32)

        seq = bmrb_to_seq.get(bmrb_id, "")
        uid = seq_to_uniprot.get(seq, bmrb_id)
        result[uid] = {"chezod_z": zscores}

    return result


def parse_plddt_rsa(
    af_dirs: list[str | Path],
    target_uniprots: set[str],
) -> dict[str, dict[str, np.ndarray]]:
    """Extract pLDDT and RSA from AlphaFoldDB CIF files for target UniProt IDs.

    Scans all provided organism directories for AF-{UNIPROT}-F1-model_v4.cif.gz
    files matching target_uniprots.

    Returns
    -------
    dict[uniprot_id, {"plddt": np.ndarray (float32), "rsa": np.ndarray (float32)}]
    """
    try:
        from Bio.PDB import MMCIFParser, DSSP
        from Bio.PDB.mmcifio import MMCIFIO
    except ImportError:
        raise ImportError("Biopython required for pLDDT/RSA extraction: pip install biopython")

    # Maximum ASA per residue type (Tien et al. 2013, empirical values)
    _MAX_ASA = {
        "ALA": 121.0, "ARG": 265.0, "ASN": 187.0, "ASP": 187.0, "CYS": 148.0,
        "GLN": 214.0, "GLU": 214.0, "GLY": 97.0,  "HIS": 216.0, "ILE": 195.0,
        "LEU": 191.0, "LYS": 230.0, "MET": 203.0, "PHE": 228.0, "PRO": 154.0,
        "SER": 143.0, "THR": 163.0, "TRP": 264.0, "TYR": 255.0, "VAL": 165.0,
    }

    result: dict[str, dict[str, np.ndarray]] = {}
    parser = MMCIFParser(QUIET=True)
    _af_re = re.compile(r"AF-([A-Z0-9]+)-F1-model")

    for af_dir in af_dirs:
        af_dir = Path(af_dir)
        if not af_dir.exists():
            continue
        for cif_gz in af_dir.glob("AF-*-F1-model_v4.cif.gz"):
            m = _af_re.search(cif_gz.name)
            if not m:
                continue
            uid = m.group(1)
            if uid not in target_uniprots:
                continue
            if uid in result:
                continue  # already parsed (from another organism dir)
            try:
                with gzip.open(cif_gz, "rt") as fh:
                    struct = parser.get_structure(uid, fh)
                model = next(struct.get_models())
                chain = next(model.get_chains())
                residues = [r for r in chain if r.id[0] == " "]
                if not residues:
                    continue

                # pLDDT is stored as B-factor in AF CIF files
                plddt = np.array(
                    [
                        np.mean([a.bfactor for a in r.get_atoms()])
                        for r in residues
                    ],
                    dtype=np.float32,
                )

                # RSA via DSSP (requires mkdssp on PATH)
                try:
                    import tempfile, subprocess
                    with tempfile.NamedTemporaryFile(suffix=".cif") as tmp:
                        io = MMCIFIO()
                        io.set_structure(struct)
                        io.save(tmp.name)
                        dssp = DSSP(model, tmp.name, dssp="mkdssp")
                    rsa_vals = []
                    for r in residues:
                        key = (chain.id, r.id)
                        if key in dssp:
                            rsa_vals.append(float(dssp[key][3]))
                        else:
                            rsa_vals.append(float("nan"))
                    rsa = np.array(rsa_vals, dtype=np.float32)
                except Exception:
                    # DSSP unavailable — fall back to NaN
                    rsa = np.full(len(residues), np.nan, dtype=np.float32)

                result[uid] = {"plddt": plddt, "rsa": rsa}
            except Exception:
                pass  # skip malformed files silently

    return result


def parse_llps(
    llpsdb_protein_xls: str | Path,
    phasepdb_json: str | Path,
) -> set[str]:
    """Return the set of UniProt IDs annotated as LLPS drivers.

    Sources:
      - LLPSDB Natural proteins: protein.xls, column 'Uniprot ID' (col index 5)
      - PhaSepDB: phasepdb_proteins.json, field 'uniprot_id'

    PhaSePro is excluded (login-gated as of 2026-05-19; PhaSepDB is a superset).

    Returns
    -------
    set[str]  — union of LLPSDB Natural + PhaSepDB UniProt accessions (≈1,957 IDs)
    """
    try:
        import xlrd
    except ImportError:
        raise ImportError("xlrd required for LLPSDB: pip install xlrd")

    llps_ids: set[str] = set()

    # LLPSDB Natural protein.xls — col 5 = UniProt ID
    wb = xlrd.open_workbook(str(llpsdb_protein_xls))
    sh = wb.sheets()[0]
    for i in range(1, sh.nrows):
        uid = str(sh.cell_value(i, 5)).strip()
        if uid and uid.lower() != "uniprot id":
            llps_ids.add(uid)

    # PhaSepDB JSON
    with open(phasepdb_json) as fh:
        entries = json.load(fh)
    for e in entries:
        uid = (e.get("uniprot_id") or "").strip()
        if uid:
            llps_ids.add(uid)

    return llps_ids


def build_llps_labels(
    llps_positive_ids: set[str],
    all_uniprot_ids: set[str],
) -> dict[str, dict[str, np.ndarray]]:
    """Build per-protein llps_driver labels (protein-level binary, stored as length-1 array).

    llps_driver = 1 if the protein is a known LLPS driver, 0 otherwise.
    Stored as a length-1 int8 array so HDF5 layout is consistent with other tracks.
    The dataset loader interprets this as a sequence-level label requiring pooling.

    Parameters
    ----------
    llps_positive_ids : output of parse_llps()
    all_uniprot_ids   : universe of proteins to label (e.g. all disprot UniProt IDs
                        plus all LLPS positive IDs)
    """
    result: dict[str, dict[str, np.ndarray]] = {}
    for uid in all_uniprot_ids | llps_positive_ids:
        label = np.array([1 if uid in llps_positive_ids else 0], dtype=np.int8)
        result[uid] = {"llps_driver": label}
    return result


def parse_elm(
    instances_path: str | Path,
    classes_path: str | Path,
) -> dict[str, dict[str, np.ndarray]]:
    """Parse ELM instances into per-residue motif class arrays.

    Each protein gets an int16 array where 0 = no motif, and positive integers
    encode the ELM class index (1-indexed, sorted by ELMIdentifier).
    Overlapping motifs: last-written wins (rare; ELM rarely overlaps with itself).

    Returns
    -------
    dict[uniprot_id, {"elm_motif_class": np.ndarray (int16)}]
    """
    # Build ELMIdentifier → integer class index (1-indexed, alphabetically sorted).
    # Sorting is mandatory: TSV row order is not guaranteed across ELM releases, so
    # any insertion-order assignment would silently shift class indices when the file
    # is regenerated, making saved HDF5 arrays inconsistent with new model configs.
    elm_ids: list[str] = []
    with open(classes_path) as f:
        for line in f:
            if line.startswith("#") or line.startswith('"Accession"'):
                continue
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            elm_id = parts[1].strip('"')
            if elm_id and elm_id not in elm_ids:
                elm_ids.append(elm_id)
    class_index: dict[str, int] = {eid: i + 1 for i, eid in enumerate(sorted(elm_ids))}

    # Collect instances: group by UniProt primary accession
    protein_instances: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    with open(instances_path) as f:
        for line in f:
            if line.startswith("#") or line.startswith('"Accession"'):
                continue
            parts = line.strip().split("\t")
            if len(parts) < 8:
                continue
            elm_identifier = parts[2].strip('"')
            primary_acc = parts[4].strip('"')
            try:
                start = int(parts[6].strip('"'))
                end = int(parts[7].strip('"'))
            except ValueError:
                continue
            idx = class_index.get(elm_identifier, 0)
            if idx == 0:
                continue
            # Only include "true positive" instances
            logic = parts[10].strip('"') if len(parts) > 10 else ""
            if "true positive" not in logic.lower():
                continue
            protein_instances[primary_acc].append((start - 1, end, idx))

    # Build arrays — we don't know sequence length from ELM alone, so we use max end
    result: dict[str, dict[str, np.ndarray]] = {}
    for uid, instances in protein_instances.items():
        L = max(e for _, e, _ in instances)
        arr = np.zeros(L, dtype=np.int16)
        for s, e, idx in instances:
            arr[s:e] = idx
        result[uid] = {"elm_motif_class": arr}

    return result
