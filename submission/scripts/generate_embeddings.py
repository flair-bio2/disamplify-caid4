#!/usr/bin/env python
"""
Generate the AMPLIFY-120m embeddings the DisAMPLIFY predictor consumes.

This is the easy, one-command script for the CAID organizers (or anyone) to precompute the
embeddings our container takes as input. It reuses the EXACT extractor used to train the
models (caid.features.extractor), so the embeddings match training bit-for-bit.

Dependencies (CPU is fine):
    pip install torch transformers numpy            # + h5py only if you use --h5
The script needs the CAID repo importable (run from the repo, or `pip install -e .`).

Usage:
    # per-protein .npy directory (one set of files per protein):
    python submission/scripts/generate_embeddings.py --fasta TARGETS.fasta --out EMB_DIR

    # OR a single .h5 bundle (one group per protein):
    python submission/scripts/generate_embeddings.py --fasta TARGETS.fasta --out emb.h5 --h5

Output per protein (npy mode):
    <id>.npy            (24, L, 640) fp16   all-24 hidden states, layer-major (see --last-layers)
    <id>_surprisal.npy  (L,)         f32    per-residue MLM surprisal   (used by the model)
    <id>_red.npy        (L,)         f32    Residue Embedding Diversity (used by the model)
    <id>_positions.npy  (L,)         i64    original FASTA index of each embedded residue
    <id>_logits.npy     (L, V)       f32    MLM logits                  (used by the bank trunks)
h5 mode packs these as datasets `hidden,surprisal,red,positions,logits` under group `/<id>`.

DisAMPLIFY's shipped artifacts consume ALL 24 of AMPLIFY's layers: the Phase-1 'bank' trunks
(f6_weighted_sum_all) learn a 24-weight sum over the 24 layers, and the f_combined heads learn
a 34-weight sum over the 24 layers ∪ 10 bank reps (verified against the shipped layer_weights).
So we ship all 24 by default (--last-layers 0). The weighted-sum layer count is NOT reduced by
the predictor, so a 12-layer file does NOT match these weights and will error — keep 24.

Notes:
  * The flair-bio/amplify-120m tokenizer drops ambiguous residues (B/Z/J/U/O/X); `_positions`
    records the surviving residues' FASTA indices so the predictor can interpolate a score for
    the dropped ones. This does NOT crash and every residue still gets a score.
  * Long sequences (> --max-len) are processed with a sliding window (overlap --overlap) and
    overlapping positions are averaged — same as training. Keep --max-len/--overlap at the
    defaults to match how the models were trained.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))

_SIDECARS = ("surprisal", "red", "positions", "logits")


def _trim_layers(npy_dir: Path, ids: list[str], n_last: int) -> None:
    """Slice each protein's hidden-state file to its last `n_last` layers (layer-major axis 0).

    DisAMPLIFY only consumes the last 12; shipping fewer just shrinks the file. Sidecars
    (_surprisal/_red/_positions/_logits) are untouched. No-op if a file already has ≤ n_last.
    """
    import numpy as np

    for pid in ids:
        p = npy_dir / f"{pid}.npy"
        if not p.exists():
            continue
        h = np.load(p)
        if h.ndim == 3 and h.shape[0] > n_last:
            np.save(p, h[-n_last:])


def _pack_h5(npy_dir: Path, ids: list[str], h5_path: Path) -> None:
    import h5py
    import numpy as np

    with h5py.File(h5_path, "w") as f:
        for pid in ids:
            hidden = npy_dir / f"{pid}.npy"
            if not hidden.exists():
                continue
            g = f.create_group(pid)
            g.create_dataset("hidden", data=np.load(hidden), compression="gzip")
            for sc in _SIDECARS:
                p = npy_dir / f"{pid}_{sc}.npy"
                if p.exists():
                    g.create_dataset(sc, data=np.load(p), compression="gzip")


def _fasta_ids(fasta: Path, id_field: int) -> list[str]:
    ids = []
    with open(fasta) as fh:
        for line in fh:
            if line.startswith(">"):
                ids.append(line[1:].split()[0].split("|")[id_field])
    return ids


def main() -> None:
    p = argparse.ArgumentParser(description="Generate AMPLIFY-120m embeddings for DisAMPLIFY.")
    p.add_argument("--fasta", required=True, help="Input FASTA (one or more sequences).")
    p.add_argument("--out", required=True, help="Output directory (.npy mode) or .h5 file (--h5).")
    p.add_argument("--h5", action="store_true", help="Write a single .h5 bundle instead of a .npy dir.")
    p.add_argument("--model", default="flair-bio/amplify-120m", help="HF model id (keep the default).")
    p.add_argument("--device", default="auto", help="'auto' | 'cuda' | 'cpu'.")
    p.add_argument("--max-len", type=int, default=2046, help="Sliding-window length (match training).")
    p.add_argument("--overlap", type=int, default=256, help="Sliding-window overlap (match training).")
    p.add_argument("--id-field", type=int, default=0, help="'|'-delimited FASTA header field that is the id.")
    p.add_argument("--last-layers", type=int, default=0, help="Keep only the last N hidden layers (0 = keep all 24; the shipped DisAMPLIFY artifacts REQUIRE all 24 — do not reduce).")
    args = p.parse_args()

    from caid.features.extractor import extract_and_save  # reuse the training extractor

    out = Path(args.out)
    npy_dir = out.with_suffix("").parent / f"{out.stem}_npy" if args.h5 else out
    npy_dir.mkdir(parents=True, exist_ok=True)

    extract_and_save(
        fasta_path=args.fasta, output_dir=npy_dir, model_name=args.model,
        max_len=args.max_len, overlap=args.overlap, device_str=args.device,
        skip_existing=True, protein_id_field=args.id_field,
    )

    ids = _fasta_ids(Path(args.fasta), args.id_field)
    if args.last_layers and args.last_layers > 0:
        _trim_layers(npy_dir, ids, args.last_layers)

    if args.h5:
        _pack_h5(npy_dir, ids, out)
        print(f"[generate_embeddings] wrote {out} ({len(ids)} proteins). Intermediate npy: {npy_dir}")
    else:
        print(f"[generate_embeddings] embeddings written to {npy_dir}")


if __name__ == "__main__":
    main()
