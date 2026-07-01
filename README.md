# DisAMPLIFY: predictor usage guide

This software predicts intrinsic disorder and related residue properties for protein sequences. For every residue it produces a score for each of the five CAID tracks, namely `disorder_pdb`, `disorder_nox`, `binding`, `binding_idr`, and `linker`. The predictor runs on CPU and needs no internet access at prediction time. It stays within 48 GB of RAM and 24 threads and completes well under 6 hours per sequence.

## Inputs

The predictor takes two inputs.

1. A FASTA file with the target sequences.
2. Precomputed AMPLIFY-120m embeddings for those sequences, given either as a directory of per protein `.npy` files or as a single `.h5` bundle.

The procedure for generating the embeddings, and the exact format the predictor expects, is described in [EMBEDDING_EXTRACTION_GUIDE.md](EMBEDDING_EXTRACTION_GUIDE.md). Please consult that guide before running the predictor.

## Building the container

Build the image from the repository root. Singularity is the primary target and Docker is also supported.

```bash
singularity build disamplify.sif submission/Singularity.def
```

To build with Docker instead, build the image and then convert it.

```bash
docker build -f submission/Dockerfile -t disamplify:latest .
singularity build disamplify.sif docker-daemon://disamplify:latest
```

## Running the predictor

Bind the FASTA file, the embeddings, and an output directory, then run the image.

```bash
singularity run \
    -B targets.fasta:/data/targets.fasta \
    -B /path/to/embeddings:/data/embeddings \
    -B /path/to/out:/data/out \
    disamplify.sif
```

The default locations inside the container are `/data/targets.fasta` for the sequences, `/data/embeddings` for the embeddings, and `/data/out` for the results. You can change these and other options through environment variables. `FASTA` sets the input FASTA path. `EMB_DIR` sets the embeddings directory, and `EMB_H5` sets a single `.h5` bundle instead. `OUT_DIR` sets the output directory. `THREADS` sets the thread count and defaults to 24. `DEVICE` defaults to `cpu`.

## Output

The predictor writes one file per protein per track under the output directory, named `<track>/<id>.caid`. Each file lists, for every residue, the sequence position, the residue letter, a continuous score between 0 and 1, and a binary state label. The predictor also writes `timings.csv`, which records the running time for each sequence. This layout follows the CAID output specification.
