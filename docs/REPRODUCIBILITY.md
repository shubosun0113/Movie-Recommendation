# Reproducibility and verification

## What is preserved and what was rerun

`runs/movielens_cpu/` holds the original experiment JSON, checkpoint, and profiler output supplied with the project. Those three files are unchanged. `runs/reproduced_cpu/` records the separate November 28, 2026 CPU verification.

The new full MovieLens run reproduced all five models' test HR@10, NDCG@10, and catalog coverage values exactly, and again selected retrieval-only by validation NDCG@10. This is replication of one seed/configuration, not evidence of general performance stability across seeds.

Latency varied across environments. The original compiled-student ranking result was **3.41×**; the new run measured **1.14×**. The original retrieval-plus-ranking latency reduction was **9.96%**, compared with **4.15%** in the new run. Both reports are retained; no timing result was substituted for the other.

## Install

For the verified Linux CPU configuration, use Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu-lock.txt
python -m pip install --no-deps -e .
```

On Windows, activate with `.venv\Scripts\Activate.ps1`. The pinned file records the Linux CPU verification environment; a different OS or GPU may need different wheels. The general setup in the README uses compatible dependency ranges. Select a GPU build through the [official PyTorch installer](https://pytorch.org/get-started/locally/) rather than installing the CPU lock for CUDA.

The verification used Python **3.12.14**, NumPy **2.5.5**, PyTorch **2.15.0+cpu**, Faiss **1.16.0**, and **two PyTorch CPU threads**. The [full environment snapshot](verification-environment.txt) also includes notebook dependencies. These are new-run versions; unspecified historical dependencies remain unknown.

## Checks without data downloads

```bash
python -m unittest discover -s tests -v
python scripts/summarize_results.py --check
python -m recsys.recommend --history 50 172 1 --seen-items 99 --top-n 5
python -m recsys.run --demo --epochs 1 --max-train 512 \
  --repeats 5 --device cpu --out runs/my_smoke
```

The tests exercise timestamps, complete seen-item filtering, negative-sampling eligibility, exact metric arithmetic, an unretrieved-target miss, padding/vectorization, index-version mismatches, and offline inference fallback. They do not establish GPU or distributed execution. Synthetic data is only a software check.

## Full experiment

Read the [MovieLens terms](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) and then download locally:

```bash
python -m recsys.download --out data/ml-100k
python -m recsys.run --data data/ml-100k/u.data --device cpu \
  --seed 7 --epochs 3 --batch-size 256 --threads 2 \
  --max-history 20 --candidates 100 --negatives 8 --repeats 100 \
  --compile --ann --out runs/my_reproduction
python scripts/summarize_results.py runs/my_reproduction/results.json --check
```

The downloader stores only the ratings file and its original README locally. `data/` is ignored by Git. Verified ratings SHA-256:

```text
06416e597f82b7342361e41163890c81036900f418ad91315590814211dca490
```

Training writes a `results.json` and `checkpoint.pt`. The report captures arguments, split counts, losses, quality metrics, validation selection, latency scope, library versions, data checksum, and Python source hashes. New runs require a new output directory unless `--overwrite` is explicitly requested. Never overwrite the preserved run when experimenting.

### Fixed training settings

| Setting | Value |
|---|---|
| Global timestamp cutoffs | 80th and 90th percentiles of all raw events |
| Positive threshold / maximum history | Rating >= 4 / 20 positive items |
| Retriever dimensions | Item/query width 32, hidden width 64 |
| GRU dimensions | Embeddings 32, recurrent hidden width 64 |
| Student dimensions | Embeddings 16, MLP hidden width 32 |
| Training | 3 epochs per model; batch 256; seed 7 |
| Optimizer | AdamW, learning rate 0.001, weight decay 0.0001 |
| Gradient clipping | Norm 1 |
| Retrieval objective | Full eligible-catalog softmax, temperature 0.1 |
| Ranking negatives | Up to 8 distinct unobserved items: hard + uniform |
| Distillation | 0.5 * pairwise loss + 0.5 * temperature-squared KL, temperature 2 |
| Evaluation | Top 100 retrieved candidates; HR@10/NDCG@10 |

See [methodology](METHODOLOGY.md) for the precise objectives and eligibility rules. GPU count changes global batch size unless adjusted, so distributed runs are not automatically comparable to this configuration.

## Timing protocol

Timing uses the first 16 eligible validation examples, up to 20 history IDs, and 100 candidate IDs. Calls are serial and warmed. Most variants use 10 warmups and 100 measurements; the intentionally redundant teacher loop uses 2 and 20. Median/p95/p99 are milliseconds **per batch**, excluding request queues, networking, and HTTP serialization. Compilation's first-call time is recorded separately.

Both original and new benchmarks use CPU, but shared-host load and processor differences can affect microsecond-scale measurements. The original report did not record a useful processor model. Do not interpret either run as production tail latency, server capacity, or guaranteed acceleration.

## Notebook

```bash
python -m pip install -e '.[notebook]'
python -m ipykernel install --user --name movie-recommendation \
  --display-name 'Movie Recommendation'
```

Open `Walkthrough.ipynb` in Jupyter or VS Code and select that kernel. The notebook inspects saved metrics, visualizes the recorded results, runs an offline recommendation, and checks inference invariants. Training commands are displayed explicitly; opening the notebook does not start a new full experiment.

## Optional experiments

```bash
# Optional CPU profiler; uses synthetic inference tensors, not quality data.
python -m recsys.profile --checkpoint runs/movielens_cpu/checkpoint.pt --out runs/local_profile.txt

# Implemented CUDA path; requires a compatible GPU installation.
python -m recsys.run --data data/ml-100k/u.data --device cuda --amp --out runs/gpu

# Implemented DDP path; not validated by the recorded CPU runs.
torchrun --standalone --nproc_per_node=2 -m recsys.run \
  --data data/ml-100k/u.data --device cuda --amp --out runs/ddp
```

The current verification covers single-process CPU training, inference, compilation, and optional HNSW execution. It does not verify CUDA, AMP, NCCL, multi-GPU scaling, or concurrent service load.

## Verification record

The machine-readable [verification record](../runs/reproduced_cpu/verification.json) records completed checks, file hashes, and original-versus-reproduced metric comparisons. The [CI workflow](../.github/workflows/ci.yml) exercises core tests and a synthetic run on GitHub; it does not rerun the complete latency benchmark.
