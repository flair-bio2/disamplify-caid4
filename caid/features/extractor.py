"""
AMPLIFY embedding extractor.

For each protein, saves four files to $SCRATCH/caid2026/embeddings/<model_name>/:

  <id>.npy           — fp16,   (n_layers, L, D)   layer-major hidden states
  <id>_logits.npy    — float32, (L, vocab_size)    raw MLM logits
  <id>_surprisal.npy — float32, (L,)               −log P(observed token)
  <id>_red.npy       — float32, (L,)               Residue Embedding Diversity
  <id>_positions.npy — int64,   (L,)               original 0-based FASTA positions

Layout note: hidden states are stored (n_layers, L, D) — layer-major — so that
any single-layer or layer-subset read is a contiguous memory access regardless of
sequence length. Reading layer k is hidden[k], not hidden[:, k, :].

Long sequences (> max_len residues) are handled with a sliding window of stride
(max_len - overlap); overlapping positions are averaged across windows.

Supported backbones
-------------------
chandar-lab/AMPLIFY_350M, chandar-lab/AMPLIFY_120M:
  - trust_remote_code=True required
  - freqs_cis (RoPE) is not register_buffer'd — must be recomputed on target device
  - attention_mask must be additive (0.0 = attend, -inf = ignore)
  - hidden_states[0] is the first transformer layer (no embedding at index 0)
  - vocab_size=27

flair-bio/amplify-120m:
  - trust_remote_code=True required (custom modeling code)
  - RoPE stored as proper buffers (rope_cos/rope_sin) — no recompute hack needed
  - attention_mask must be binary (model calls .bool() internally; additive breaks it)
  - hidden_states[0] is the embedding layer; transformer layers are at [1:]
  - vocab_size=32
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

from caid.data.aux_parsers import _parse_fasta

log = logging.getLogger(__name__)

# Model names that follow the flair-bio interface conventions.
_FLAIR_PREFIXES = ("flair-bio/",)


def _is_flair(model_name: str) -> bool:
    return any(model_name.startswith(p) for p in _FLAIR_PREFIXES)


# ---------------------------------------------------------------------------
# Model loader
# ---------------------------------------------------------------------------

def _load_amplify_model(
    model_name: str,
    device: torch.device,
) -> tuple[object, object, int, bool]:
    """
    Load an AMPLIFY-family tokenizer and model.

    Returns
    -------
    tokenizer, model, n_layers, needs_additive_mask

    needs_additive_mask : True  → convert binary mask to additive before every forward
                          False → pass binary mask directly (flair-bio convention)
    """
    if _is_flair(model_name):
        return _load_flair(model_name, device)
    else:
        return _load_chandar(model_name, device)


def _load_chandar(model_name: str, device: torch.device):
    """Load chandar-lab/AMPLIFY_* with all four quirk workarounds applied."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_name, trust_remote_code=True)

    # Rule 1: freqs_cis is not register_buffer'd — meta tensor after HF weight load.
    # Recompute explicitly on the target device before moving the model there.
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    precompute_freqs_cis = get_class_from_dynamic_module(
        "rotary.precompute_freqs_cis", model_name
    )
    cfg_m = model.config
    model.freqs_cis = precompute_freqs_cis(
        cfg_m.hidden_size // cfg_m.num_attention_heads, cfg_m.max_length
    ).to(device)

    model.eval().to(device)
    n_layers = model.config.num_hidden_layers
    # Rule 2: attention_mask must be additive (0.0 = attend, -inf = ignore).
    needs_additive_mask = True
    return tokenizer, model, n_layers, needs_additive_mask


def _load_flair(model_name: str, device: torch.device):
    """Load flair-bio/amplify-* via AutoModelForMaskedLM (standard HF interface)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(model_name, trust_remote_code=True)
    model.eval().to(device)
    n_layers = model.config.num_hidden_layers
    # flair model does .bool() on attention_mask internally; pass binary mask directly.
    needs_additive_mask = False
    return tokenizer, model, n_layers, needs_additive_mask


# ---------------------------------------------------------------------------
# hidden_states extraction helpers (per-model convention)
# ---------------------------------------------------------------------------

def _stack_hidden_states(out, model_name: str) -> torch.Tensor:
    """
    Stack hidden_states from a forward pass into (1, seq_with_special, n_layers, D).

    chandar-lab: hidden_states[0] is transformer layer 1 (no embedding at index 0).
    flair-bio  : hidden_states[0] is the embedding; transformer layers start at [1].
    """
    if _is_flair(model_name):
        hs_list = out.hidden_states[1:]   # drop embedding at index 0
    else:
        hs_list = out.hidden_states       # all entries are transformer layers
    return torch.stack(hs_list, dim=2)   # (1, S, n_layers, D)


# ---------------------------------------------------------------------------
# RED score
# ---------------------------------------------------------------------------

def _compute_red(last_layer: np.ndarray) -> np.ndarray:
    """
    Residue Embedding Diversity: RED[i] = 1 − mean cosine similarity of
    position i with all other positions.

    last_layer : (L, D) float32
    Returns    : (L,)   float32
    """
    norms = np.linalg.norm(last_layer, axis=-1, keepdims=True)
    h = last_layer / np.maximum(norms, 1e-8)       # (L, D) unit vectors
    C = h @ h.T                                     # (L, L) pairwise cosines
    L = last_layer.shape[0]
    if L == 1:
        return np.zeros(1, dtype=np.float32)
    mean_sim = (C.sum(axis=1) - 1.0) / (L - 1)    # exclude self-similarity
    return (1.0 - mean_sim).astype(np.float32)


# ---------------------------------------------------------------------------
# FASTA helper
# ---------------------------------------------------------------------------

def _iter_fasta(fasta_path: str | Path) -> Iterator[tuple[str, str]]:
    yield from _parse_fasta(fasta_path).items()


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    """Write a .npy file via same-directory temp + atomic rename."""
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.npy")
    np.save(str(tmp), arr)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Attention mask helper
# ---------------------------------------------------------------------------

def _maybe_additive(mask: torch.Tensor, needs_additive_mask: bool) -> torch.Tensor:
    if needs_additive_mask:
        return torch.where(mask.bool(), 0.0, float("-inf"))
    return mask


def _window_local_position_ids(
    position_ids: torch.Tensor,
    pos: int,
    end: int,
    max_len: int,
) -> tuple[int, torch.Tensor]:
    """
    Build flair-bio window-local position_ids that fit in the RoPE table.

    `position_ids` preserves gaps caused by dropped ambiguous residues. If a
    nominal max_len-token window spans too many original sequence positions,
    shrink `end` until the shifted EOS index is <= max_len + 1.
    """
    while end > pos:
        window_pos = position_ids[:, 1 + pos: 1 + end]
        offset = window_pos[:, 0:1] - 1
        eos_pos = window_pos[:, -1:] - offset + 1
        if int(eos_pos.max().item()) <= max_len + 1:
            chunk_pos = torch.cat([
                torch.zeros(1, 1, dtype=torch.long),
                window_pos - offset,
                eos_pos,
            ], dim=1)
            return end, chunk_pos
        end -= 1
    raise RuntimeError(
        f"Could not build a valid sliding window at token index {pos}; "
        f"max_len={max_len}, tok_len={position_ids.shape[1] - 2}."
    )


# ---------------------------------------------------------------------------
# Sliding-window forward pass
# ---------------------------------------------------------------------------

@torch.no_grad()
def _forward_sliding(
    model,
    model_name: str,
    input_ids: torch.Tensor,       # (1, tok_len+2) includes BOS/EOS
    attention_mask: torch.Tensor,  # (1, tok_len+2) binary
    max_len: int,
    overlap: int,
    device: torch.device,
    n_layers: int,
    needs_additive_mask: bool,
    position_ids: torch.Tensor | None = None,  # (1, tok_len+2) — flair only
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sliding-window forward pass for sequences longer than max_len.

    Windows are defined over the token sequence (BOS/EOS stripped).  For
    flair-bio models, position_ids are sliced per window to preserve the
    original sequence positions of surviving tokens across windows.

    Returns (hidden_states, logits, surprisal):
      hidden_states : (n_layers, tok_len, D) float16  — layer-major
      logits        : (tok_len, vocab_size)  float32
      surprisal     : (tok_len,)             float32
    """
    tok_len = input_ids.shape[1] - 2  # tokens excluding BOS + EOS
    stride = max_len - overlap

    hidden_acc: np.ndarray | None = None
    logit_acc: np.ndarray | None = None
    count = np.zeros(tok_len, dtype=np.float32)

    # For flair: pre-compute per-window position_ids by slicing the full tensor.
    # position_ids layout: [BOS_pos, tok0_pos, tok1_pos, ..., EOS_pos]
    # A window over token slice [pos:end] maps to position_ids[:, 1+pos:1+end].
    use_position_ids = position_ids is not None

    pos = 0
    while pos < tok_len:
        end = min(pos + max_len, tok_len)
        chunk_pos = None
        if use_position_ids:
            end, chunk_pos = _window_local_position_ids(position_ids, pos, end, max_len)

        chunk_ids = torch.cat([
            input_ids[:, :1],
            input_ids[:, 1 + pos: 1 + end],
            input_ids[:, -1:],
        ], dim=1).to(device)
        chunk_mask = torch.cat([
            attention_mask[:, :1],
            attention_mask[:, 1 + pos: 1 + end],
            attention_mask[:, -1:],
        ], dim=1).to(device)
        fwd_mask = _maybe_additive(chunk_mask, needs_additive_mask)

        fwd_kwargs = dict(input_ids=chunk_ids, attention_mask=fwd_mask,
                          output_hidden_states=True)
        if use_position_ids:
            fwd_kwargs["position_ids"] = chunk_pos.to(device)

        out = model(**fwd_kwargs)

        hs = _stack_hidden_states(out, model_name)  # (1, chunk+2, n_layers, D)
        hs = hs[0, 1:-1].cpu().to(torch.float16).numpy()  # (chunk, n_layers, D)
        lg = out.logits[0, 1:-1].cpu().float().numpy()    # (chunk, vocab)

        if hidden_acc is None:
            D, vocab_size = hs.shape[-1], lg.shape[-1]
            hidden_acc = np.zeros((tok_len, n_layers, D), dtype=np.float32)
            logit_acc = np.zeros((tok_len, vocab_size), dtype=np.float32)

        hidden_acc[pos:end] += hs.astype(np.float32)
        logit_acc[pos:end] += lg
        count[pos:end] += 1.0

        if end == tok_len:
            break
        pos += stride

    hidden_acc /= count[:, None, None]
    logit_acc /= count[:, None]

    residue_ids = input_ids[0, 1:-1].numpy()
    log_probs = torch.log_softmax(torch.from_numpy(logit_acc), dim=-1).numpy()
    surprisal = -log_probs[np.arange(tok_len), residue_ids]

    # Transpose to layer-major before returning
    return hidden_acc.transpose(1, 0, 2).astype(np.float16), logit_acc, surprisal


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_and_save(
    fasta_path: str | Path,
    output_dir: str | Path,
    model_name: str = "chandar-lab/AMPLIFY_350M",
    max_len: int = 1022,
    overlap: int = 256,
    device_str: str = "auto",
    skip_existing: bool = True,
    protein_id_field: int = 0,
) -> None:
    """
    Extract AMPLIFY embeddings for all sequences in fasta_path and save to output_dir.

    Hidden states are saved in layer-major order (n_layers, L, D) so that
    per-layer reads are contiguous. All other files remain (L, *).

    Supports chandar-lab/AMPLIFY_350M, chandar-lab/AMPLIFY_120M, and
    flair-bio/amplify-120m — differences in mask convention, hidden_states
    indexing, and RoPE storage are handled transparently by _load_amplify_model.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
        if device_str == "auto" else torch.device(device_str)

    log.info("Loading model %s on %s", model_name, device)
    tokenizer, model, n_layers, needs_additive_mask = _load_amplify_model(model_name, device)
    log.info("n_layers=%d, needs_additive_mask=%s", n_layers, needs_additive_mask)

    processed = skipped = 0
    for header, seq in _iter_fasta(fasta_path):
        parts = header.split("|")
        prot_id = parts[protein_id_field].strip() if len(parts) > protein_id_field else header.split()[0]

        out_path = output_dir / f"{prot_id}.npy"
        pos_path = output_dir / f"{prot_id}_positions.npy"
        if skip_existing and out_path.exists() and pos_path.exists():
            skipped += 1
            continue

        encoding = tokenizer(seq, return_tensors="pt", add_special_tokens=True)
        input_ids = encoding["input_ids"]           # (1, tok_len+2)
        attention_mask = encoding["attention_mask"]
        # tok_len may differ from len(seq) when the tokenizer drops characters
        # (flair-bio removes ambiguous AAs and updates position_ids accordingly).
        tok_len = input_ids.shape[1] - 2

        # flair-bio tokenizer emits position_ids that preserve original sequence
        # positions after dropping ambiguous residues — pass them to every forward
        # call so RoPE sees the correct inter-residue gaps.
        position_ids = encoding.get("position_ids", None)
        if position_ids is not None:
            positions = position_ids[0, 1:-1].cpu().numpy().astype(np.int64) - 1
        else:
            positions = np.arange(tok_len, dtype=np.int64)

        if len(seq) <= max_len:
            fwd_mask = _maybe_additive(attention_mask, needs_additive_mask)
            fwd_kwargs = dict(input_ids=input_ids.to(device),
                              attention_mask=fwd_mask.to(device),
                              output_hidden_states=True)
            if position_ids is not None:
                fwd_kwargs["position_ids"] = position_ids.to(device)
            with torch.no_grad():
                out = model(**fwd_kwargs)
            hs = _stack_hidden_states(out, model_name)         # (1, tok_len+2, n_layers, D)
            hs = hs[0, 1:-1].cpu().to(torch.float16).numpy()  # (tok_len, n_layers, D)
            lg = out.logits[0, 1:-1].cpu().float().numpy()    # (tok_len, vocab)

            residue_ids = input_ids[0, 1:-1].numpy()
            log_probs = torch.log_softmax(torch.from_numpy(lg), dim=-1).numpy()
            surp = -log_probs[np.arange(tok_len), residue_ids]

            hs = hs.transpose(1, 0, 2)   # (n_layers, tok_len, D) — layer-major
        else:
            hs, lg, surp = _forward_sliding(
                model, model_name, input_ids, attention_mask,
                max_len=max_len, overlap=overlap, device=device,
                n_layers=n_layers, needs_additive_mask=needs_additive_mask,
                position_ids=position_ids,
            )
            # hs already (n_layers, tok_len, D) from _forward_sliding

        red = _compute_red(hs[-1].astype(np.float32))   # last layer: (L, D)

        # Publish sidecars first and the hidden-state file last.  Split
        # discovery keys off <id>.npy, so workers cannot see a protein until
        # the large hidden-state file has been fully written and atomically
        # renamed into place.
        _atomic_save_npy(output_dir / f"{prot_id}_logits.npy", lg)
        _atomic_save_npy(output_dir / f"{prot_id}_surprisal.npy", surp)
        _atomic_save_npy(output_dir / f"{prot_id}_red.npy", red)
        _atomic_save_npy(pos_path, positions)
        _atomic_save_npy(out_path, hs)

        processed += 1
        if processed % 50 == 0:
            log.info("Processed %d proteins (skipped %d)", processed, skipped)

    log.info("Done. Processed %d, skipped %d.", processed, skipped)
