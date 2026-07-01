#!/usr/bin/env bash
# Container entrypoint: AMPLIFY-120m embeddings → CAID per-protein-per-flavor .caid + timings.csv.
#
# CAID executes the container on the sealed target set (CPU-only, no internet). This wrapper
# reads its inputs from bind-mounted paths (overridable via env vars) and calls
# scripts/write_submission.py. Output: <OUT_DIR>/<flavor>/<id>.caid for each of the 5 tracks
# plus <OUT_DIR>/timings.csv. Score is continuous [0,1] with a blank binary column.
#
# Embedding source (pick ONE; precedence ONLINE > EMB_H5 > EMB_DIR):
#   EMB_DIR    dir of per-protein .npy embeddings   (default /data/embeddings) — CAID-compliant
#   EMB_H5     single .h5 (group/protein) or dir of <id>.h5   (offline, alternative format)
#   ONLINE=1   fetch AMPLIFY from HF + extract embeddings in-container from the FASTA alone.
#              Built into every image (no special build), but needs internet → NOT for the
#              no-internet sealed CAID run; use EMB_DIR/EMB_H5 there.
# Other env:
#   FASTA (/data/targets.fasta)  OUT_DIR (/data/out)  ARTIFACTS (/opt/caid/submission/artifacts)
#   WORK_DIR (/tmp/caid_submission)  FAMILY (submission)  METHOD (DisAMPLIFY)
#   TASKS (all 5)  DEVICE (cpu)  THREADS (24)
set -euo pipefail

FASTA="${FASTA:-/data/targets.fasta}"
OUT_DIR="${OUT_DIR:-/data/out}"
ARTIFACTS="${ARTIFACTS:-/opt/caid/submission/artifacts}"
WORK_DIR="${WORK_DIR:-/tmp/caid_submission}"
FAMILY="${FAMILY:-submission}"
METHOD="${METHOD:-DisAMPLIFY}"
DEVICE="${DEVICE:-cpu}"           # CAID runs on CPU machines
THREADS="${THREADS:-24}"          # CAID allows ≤ 24 threads
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

args=(--fasta "$FASTA" --out-dir "$OUT_DIR" --artifacts-dir "$ARTIFACTS"
      --work-dir "$WORK_DIR" --family "$FAMILY" --method-name "$METHOD"
      --device "$DEVICE" --threads "$THREADS")

if [ -n "${ONLINE:-}" ]; then
    args+=(--online)
elif [ -n "${EMB_H5:-}" ]; then
    args+=(--emb-h5 "$EMB_H5")
else
    args+=(--emb-dir "${EMB_DIR:-/data/embeddings}")
fi
[ -n "${TASKS:-}" ] && args+=(--tasks "$TASKS")

exec python "$ROOT/scripts/write_submission.py" "${args[@]}"
