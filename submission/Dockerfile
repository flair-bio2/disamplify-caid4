# CAID submission predictor — ships BOTH inference paths so the organizer picks at run time.
# Consumes the collected artifacts and writes CAID-format .caid files. See README.md.
#
#   OFFLINE (default): embeddings are an INPUT (.npy/.h5) → fully offline, CPU-only, no internet.
#                      This is the path for the sealed CAID run.
#   ONLINE  (ONLINE=1 / --online): extract AMPLIFY-120m embeddings in-container from the FASTA.
#                      Fetches flair-bio/amplify-120m from HuggingFace AT RUN TIME → needs internet,
#                      so it is NOT usable in a no-internet sealed run. Provided so an organizer who
#                      does NOT precompute embeddings can run end-to-end from a FASTA alone.
#
# The pLM *library* (transformers/accelerate) is always installed and the extractor code is always
# present; only the AMPLIFY *weights* are never bundled (fetched from HF on demand). The choice
# between paths is made at run time via the ONLINE env var / --online flag — NOT at build time.
#
# BUILD FROM THE REPO ROOT (build context must include caid/ + the 3 prediction scripts):
#   docker build -f submission/Dockerfile -t disamplify:latest .
#
# CAID runs Singularity; convert with:
#   singularity build disamplify.sif docker-daemon://disamplify:latest
# (or build the native submission/Singularity.def directly).

FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/opt/caid

WORKDIR /opt/caid

# libgomp1: OpenMP runtime for the torch CPU kernels. (Note: recent torch CPU wheels bundle
# libgomp.so.1, so this is belt-and-suspenders; it also needs network, which some rootless
# builders sandbox — use `-o APT::Sandbox::User=root` there, or drop this line.)
RUN apt-get -o APT::Sandbox::User=root update \
 && apt-get -o APT::Sandbox::User=root install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# requirements.txt installs BOTH the core deps and the pLM deps (transformers/accelerate) so the
# online path is always available. AMPLIFY weights are NOT installed here (fetched at run time).
#
# torch: pin the CPU-only wheel (CAID runs CPU-only) — ~10x smaller image than the default CUDA
# wheel (which drags in ~2.5 GB of nvidia deps). Install torch from the CPU index FIRST; the rest
# (numpy/scipy/transformers/...) then come from PyPI and see torch>=2.2 already satisfied, so they
# never pull the CUDA build. To build a GPU image instead, drop this line (requirements.txt's
# torch>=2.2 pulls the default CUDA wheel from PyPI).
COPY submission/requirements.txt /tmp/requirements.txt
RUN pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
 && pip install -r /tmp/requirements.txt

# What prediction needs: the caid package, the 3 prediction scripts, the artifacts, the entrypoint.
# NO configs/ (runtime reads the resolved cfg baked into each checkpoint), NO training/sweep scripts.
# caid/features/extractor.py IS kept — it is the online path's extraction+windowing engine.
COPY caid/ /opt/caid/caid/
COPY scripts/write_submission.py scripts/predict.py scripts/extract_bank.py /opt/caid/scripts/
COPY submission/artifacts/ /opt/caid/submission/artifacts/
# entrypoint + the standalone embedding generator (online path / self-service) + the guide.
COPY submission/scripts/predict_targets.sh submission/scripts/generate_embeddings.py /opt/caid/submission/scripts/
COPY submission/EMBEDDING_EXTRACTION_GUIDE.md /opt/caid/submission/EMBEDDING_EXTRACTION_GUIDE.md

# Prune only the training/sweep modules the predictor never imports (NOT the extractor — the
# online path uses it). rm -f is idempotent; the import guards below catch any mistake.
RUN rm -f caid/losses.py caid/data/harmonize.py caid/data/aux_clustering.py \
          caid/training/trainer.py caid/training/callbacks.py \
          caid/training/collator.py caid/training/staging.py \
 && chmod +x /opt/caid/submission/scripts/predict_targets.sh

# Build-time guards for BOTH paths: the offline entry closure must import, and the online
# extractor (with transformers) must import. Fails the build otherwise.
RUN python -c "import scripts.write_submission" && echo "offline import OK" \
 && python -c "import caid.features.extractor"  && echo "online (extractor) import OK"

ENTRYPOINT ["/opt/caid/submission/scripts/predict_targets.sh"]
