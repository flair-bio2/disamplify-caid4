# AMPLIFY embedding extraction guide

The predictor is based on **AMPLIFY-120m** per-residue embeddings. This guide shows how to produce them either with the code **in this image**, or **externally** (standalone).

The image never bundles the AMPLIFY **weights**. It offers two paths chosen at run time:
- **OFFLINE (default, for the sealed CAID run):** consumes precomputed AMPLIFY-120m embeddings.
- **ONLINE (`ONLINE=1` / `--online`, needs internet):** fetches `flair-bio/amplify-120m` from HF and extracts embeddings in-container from the FASTA.

## Model and parameters for embedding generation

> **Model:** `flair-bio/amplify-120m` (AMPLIFY 120M protein language model, HuggingFace; MIT).
>
> **What we need per residue** (all produced by our `generate_embeddings.py`):
> - hidden states from **all 24 of AMPLIFY's transformer layers**, fp16, layer-major `(24, L, 640)`;
> - per-residue **MLM surprisal** `−log p(observed token)`;
> - per-residue **RED** (Residue Embedding Diversity, a cosine-dissimilarity scalar);
> - **MLM logits** `(L, V)`;
> - a **position map** of each embedded residue's original FASTA index.
>
> **Parameters:** eval mode, fp16; sequences longer than **2046** residues are processed with a **sliding window (length 2046, overlap 256)** and overlapping positions are averaged; ambiguous residues (B/Z/J/U/O/X) are dropped by the tokenizer and recorded in the position map (the predictor interpolates a score for them, so nothing crashes and every residue is scored).
>
> **Easiest path:** run the single command in section A/B; it reproduces exactly the embeddings the models were trained on.

## What to produce (the predictor's input schema)

Model: **`flair-bio/amplify-120m`**. Sliding window **`max_len=2046`, `overlap=256`** (overlaps averaged). Ship **all 24** hidden layers. The shipped artifacts learn a weighted sum over all 24 layers (bank trunks: 24-weight; f_combined heads: 34-weight over 24 layers ∪ 10 bank reps), and the predictor does **not** reduce the layer count — a 12-layer file will NOT match these weights and errors out. Per protein, one of:

**`.npy` directory** (one set of files per protein):
```
<id>.npy            (24, L, 640) fp16   all-24 hidden states, layer-major
<id>_logits.npy     (L, 32)      f32    MLM logits         (required — bank trunks)
<id>_surprisal.npy  (L,)         f32    per-residue surprisal (required)
<id>_red.npy        (L,)         f32    Residue Embedding Diversity (required)
<id>_positions.npy  (L,)         i64    0-based FASTA index of each embedded residue
```
**`.h5` bundle**: one group `/<id>` with datasets `hidden, logits, surprisal, red, positions`.

`L` = number of residues the tokenizer keeps. Ambiguous residues (**B Z J U O X**) are dropped by the tokenizer; `_positions` records the surviving indices so the predictor interpolates a score for the dropped ones (nothing crashes; every residue is scored).

---

## A. Using the code in this image

The image bundles the extractor (`caid/features/extractor.py`), the generator CLI (`/opt/caid/submission/scripts/generate_embeddings.py`), and `transformers`. It fetches the AMPLIFY weights from HuggingFace, so this step **needs internet**.

```bash
# per-protein .npy directory
python /opt/caid/submission/scripts/generate_embeddings.py \
    --fasta /data/targets.fasta --out /data/embeddings

# or a single .h5 bundle
python /opt/caid/submission/scripts/generate_embeddings.py \
    --fasta /data/targets.fasta --out /data/emb.h5 --h5
```
Useful flags (defaults match training — keep them): `--max-len 2046`, `--overlap 256`, `--last-layers 0` (0 = keep all 24, which the shipped artifacts require), `--device auto|cpu|cuda`.

> **This image is CPU-only.** It pins `torch==2.5.1+cpu` (the prediction path is CPU-only per the CAID rules), so `torch.cuda.is_available()` is `False` here: `--device auto` runs on CPU and `--device cuda` errors. The extractor *does* have a full GPU path. To use it, extract **externally** with a CUDA-enabled torch (section B), which is much faster for large target sets.

Then run the predictor offline on the result: `EMB_DIR=/data/embeddings` (or `EMB_H5=/data/emb.h5`).

**One-shot alternative** — extract *and* predict in a single call (no reusable embedding files):
```bash
ONLINE=1 <run the container>      # entrypoint sets --online; also needs internet
```

Equivalent library one-liner (same result as the CLI):
```python
from caid.features.extractor import extract_and_save
extract_and_save("targets.fasta", "embeddings",
                 model_name="flair-bio/amplify-120m", max_len=2046, overlap=256)
```

---

## B. Externally (standalone, no container)

The generator is self-contained, as it only needs the `caid/` package + a few deps, not the container. This is the recommended external route because it reuses the exact training extractor (bit-identical embeddings).

```bash
pip install torch transformers numpy        # + h5py only for --h5
git clone <repo> && cd <repo>               # or: pip install -e .
# CPU is fine; on a GPU box install a CUDA torch and add --device cuda (much faster for many targets):
python submission/scripts/generate_embeddings.py --fasta targets.fasta --out embeddings --device auto
```

If you must reimplement it without our code, the essential steps are below (but this does not handle the sliding window for `L > max_len`):
```python
import torch, numpy as np
from transformers import AutoTokenizer, AutoModelForMaskedLM
tok = AutoTokenizer.from_pretrained("flair-bio/amplify-120m", trust_remote_code=True)
mdl = AutoModelForMaskedLM.from_pretrained("flair-bio/amplify-120m", trust_remote_code=True,
                                           output_hidden_states=True).eval()
enc = tok(seq, return_tensors="pt")                       # tokenizer drops B/Z/J/U/O/X
with torch.no_grad():
    out = mdl(**enc)
hs = torch.stack(out.hidden_states[1:], dim=2)[0]         # flair: [0] is embedding → drop it
hidden = hs.to(torch.float16).permute(1, 0, 2).numpy()    # (24, L, 640) layer-major — keep ALL 24
logits = out.logits[0].float().numpy()                    # (L, 32)
surprisal = (-torch.log_softmax(out.logits[0], -1)
             .gather(-1, enc.input_ids[0, :, None]).squeeze(-1)).numpy()   # (L,)
# RED[i] = 1 − mean cosine similarity of the final-layer hidden state at i with all j≠i
last = hs[:, -1, :].numpy().astype(np.float32)            # (L, 640) final AMPLIFY layer
u = last / np.maximum(np.linalg.norm(last, axis=-1, keepdims=True), 1e-8)  # unit vectors
C = u @ u.T                                               # (L, L) pairwise cosine similarities
red = (np.zeros(1, np.float32) if last.shape[0] == 1      # self excluded via (sum−1)/(L−1)
       else (1.0 - (C.sum(1) - 1.0) / (last.shape[0] - 1)).astype(np.float32))   # (L,)
# positions = 0-based FASTA indices of the residues the tokenizer kept (needed for interpolation)
```

---

## Passing embeddings to the predictor
```bash
# offline predictor run (container or scripts/write_submission.py):
--emb-dir  embeddings      # the .npy directory
--emb-h5   emb.h5          # or the .h5 bundle
```
