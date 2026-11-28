# Neural Movie Recommendation

**Retrieval, sequence ranking, knowledge distillation, and measured inference trade-offs.**

A reproducible PyTorch research project on MovieLens 100K. It compares a popularity baseline with a two-tower retriever, a GRU reranker, and a smaller mean-pooling student. The central question is whether richer ranking models improve recommendation quality enough to justify their computation.

**The recorded experiment selected retrieval-only.** It achieved **11.17% test Hit Rate@10**, versus **8.55%** for popularity. The GRU reranker did not improve quality. Distillation helped the small student relative to the same student trained without distillation; compilation reduced its CPU inference time. These are separate findings, reported with their baselines and limitations.

## Start here

**[Read the 11-page technical report (PDF)](output/pdf/Neural_Movie_Recommendation_Technical_Report.pdf)** for the complete modeling, evaluation, results, and reproducibility narrative. Its [editable source and build instructions](docs/report/README.md) are also included.

| Reader | Useful starting point |
|---|---|
| Reviewing the work sample | [Results and interpretation](docs/RESULTS.md), then [model implementation](recsys/models.py) |
| Running the project | [Quickstart](#quickstart) and [reproducibility guide](docs/REPRODUCIBILITY.md) |
| Inspecting scientific choices | [Methodology](docs/METHODOLOGY.md), [evaluation code](recsys/evaluation.py), and [model card](docs/MODEL_CARD.md) |
| Exploring interactively | [Walkthrough notebook](Walkthrough.ipynb) |

## What is implemented

- **Data preparation:** global chronological train/validation/test periods, rolling positive-rating histories, full prior-rating exclusion, and explicit cold-item exclusions.
- **Retrieval:** two-tower model with normalized embeddings and masked full-catalog softmax training; cached exact search as the reference.
- **Reranking:** GRU history encoder with candidate interaction features and pairwise ranking loss; a mix of hard and uniform unobserved negatives.
- **Compression:** a mean-pooling student trained with and without teacher distillation from the same initialization.
- **Evaluation:** full eligible-catalog retrieval, no inserted target, event-weighted HR@10/NDCG@10, validation-based model selection, and separate quality checks for accelerated variants.
- **Inference experiments:** vectorization, cached item embeddings, optional HNSW, CPU Linear INT8, and `torch.compile`. An offline CLI returns recommendations from saved weights.

```mermaid
flowchart TD
    A["Timestamped ratings"] --> B["Chronological examples and full seen masks"]
    B --> C["Popularity baseline"]
    B --> D["Two-tower retrieval"]
    D --> E["Retrieved candidates"]
    E --> F["Retrieval-only ordering"]
    E --> G["GRU or student reranking"]
    C --> H["Validation selection and held-out evaluation"]
    F --> H
    G --> H
```

## Recorded results

Source: the preserved [experiment JSON](runs/movielens_cpu/results.json), using seed 7, three epochs per model, 42,740 training examples, 5,406 eligible test events, and a 1,616-item warm catalog.

| Model | Test HR@10 | Test NDCG@10 |
|---|---:|---:|
| Popularity | 8.55% | 0.043120 |
| **Two-tower retrieval only** | **11.17%** | **0.055661** |
| GRU reranker | 5.55% | 0.025865 |
| Student without distillation | 4.99% | 0.023587 |
| Distilled student | 5.23% | 0.025025 |

![Recorded recommendation quality and CPU inference comparisons](docs/assets/results.svg)

### Measured trade-offs

| Comparison | Recorded result | Scope |
|---|---:|---|
| Retrieval HR@10 versus popularity | +30.74% relative | Retrieval alone; +2.63 percentage points |
| Distilled versus plain student NDCG@10 | +6.10% relative | Same student architecture and initialization |
| Student versus GRU checkpoint | 64.60% smaller | Saved state-dictionary bytes, not runtime memory |
| Compiled versus eager student ranking | 3.41× speedup | CPU median per batch of 16, 100 candidates |
| Compiled versus eager student pipeline | 9.96% lower latency | In-process retrieval plus ranking |

A separate CPU rerun reproduced all five models’ test quality metrics exactly; its compiled-student ranking speedup was 1.14×. See [the reproduction record](docs/REPRODUCIBILITY.md) for both timing runs.

The full [results report](docs/RESULTS.md) also records unsuccessful optimizations: HNSW was slower than exact search on this small catalog, and Linear INT8 did not improve complete-pipeline latency. One fixed seed/configuration does not establish statistical significance.

## Quickstart

Run commands from the repository root. Python 3.11+ is required; the documented verification environment uses Python 3.12 and CPU PyTorch.

```bash
python -m venv .venv
source .venv/bin/activate
# On Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -m unittest discover -s tests -v
```

For a GPU environment, choose the matching PyTorch wheel using the [official installation selector](https://pytorch.org/get-started/locally/). The recorded results are CPU measurements; optional CUDA/AMP/DDP code paths do not establish GPU speedups.

### Try saved weights without downloading ratings

```bash
python -m recsys.recommend --history 50 172 1 --seen-items 99 --top-n 5
python scripts/summarize_results.py
```

The history arguments are original MovieLens IDs for earlier positive ratings, in chronological order. Supply other previously rated items through `--seen-items`. The output contains unseen item IDs and relative scores. An empty recognized history falls back to training-period popularity. No web service is needed.

### Train on synthetic data to check execution

```bash
python -m recsys.run --demo --epochs 1 --max-train 512 \
  --repeats 5 --device cpu --out runs/smoke
```

Synthetic results test the software only. They are not MovieLens quality measurements. Choose a new output directory for another run; existing results are protected unless `--overwrite` is explicitly supplied.

### Run the MovieLens experiment

Read the [dataset terms](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) before downloading. Raw ratings are not included in this repository.

```bash
python -m recsys.download --out data/ml-100k
python -m recsys.run --data data/ml-100k/u.data --device cpu \
  --seed 7 --epochs 3 --batch-size 256 --threads 2 \
  --max-history 20 --candidates 100 --negatives 8 --repeats 100 \
  --compile --out runs/my_movielens
```

Add `python -m pip install -r requirements-optional.txt` and the `--ann` flag to include the optional Faiss comparison. See [reproducibility](docs/REPRODUCIBILITY.md) for recorded configuration, pinned dependencies, benchmark boundaries, and the separate verification run.

## Repository guide

| Path | Purpose |
|---|---|
| `recsys/data.py` | Timestamp splits, histories, exclusion masks, and synthetic data |
| `recsys/models.py`, `recsys/training.py` | Model definitions, objectives, negative sampling, optional AMP/DDP |
| `recsys/evaluation.py` | Ranking metrics and acceleration comparisons |
| `recsys/serving.py`, `recsys/ann.py` | In-process retrieval, reranking, caching, and optional ANN |
| `recsys/run.py`, `recsys/recommend.py` | Experiment and offline recommendation commands |
| `tests/` | Data/evaluation invariants and checkpoint inference checks |
| `runs/movielens_cpu/` | Preserved recorded metrics, weights, and profile |
| `runs/reproduced_cpu/` | Separate verification metrics and provenance |
| `docs/` | Methodology, results, reproducibility, model card, and provenance |
| `output/pdf/`, `docs/report/` | 11-page technical report, editable content, and artifact-derived figures |
| `.github/workflows/ci.yml` | Automated CPU tests and a synthetic smoke run |

## Interpretation and next steps

The negative reranking result is the main modeling lesson. Before scaling hardware, useful next experiments are validation-only diagnosis of the candidate distribution, adding the retrieval score to the ranker, and testing stronger baselines and multiple seeds. Cold-item content features and larger-catalog retrieval require separate experiments.

MovieLens contains rating timestamps, not verified viewing histories or ad impressions. Scores are not calibrated click probabilities. This research prototype does not demonstrate advertising bidding, budget pacing, production deployment, online A/B testing, or measured distributed scaling. Its relevance to applied ML work is in model development, careful evaluation, and measured efficiency.

## Attribution and project history

Maintained by **Shubo Sun**. The project was developed in a coursework learning context and subsequently extended; this publication preserves the November 2026 experiment artifacts and uses current commit dates. The original archive credits [cesinata/recommender-systems](https://github.com/cesinata/recommender-systems) as a learning reference. Its metrics use a different evaluation protocol and are not directly comparable.

MovieLens attribution: F. Maxwell Harper and Joseph A. Konstan (2015), *The MovieLens Datasets: History and Context*, [DOI: 10.1145/2827872](https://doi.org/10.1145/2827872). See [third-party notices](THIRD_PARTY_NOTICES.md), [provenance](docs/PROVENANCE.md), and [contribution instructions](CONTRIBUTING.md).
