# Model card: Neural movie recommendation

## Summary

This is an educational research prototype for **next positive-rating recommendation** on MovieLens. It compares popularity, two-tower retrieval, GRU reranking, a compact mean-pooling student, and student distillation. It also measures selected inference optimizations under a controlled CPU workload.

The preserved run selects **retrieval-only** by validation NDCG@10. Reranking did not improve recommendation quality in that experiment. The purpose of publishing all variants is to make the modeling and efficiency trade-offs inspectable.

| Field | Scope |
|---|---|
| Maintainer | Shubo Sun |
| Framework | Python and PyTorch |
| Task | Rank a user's next movie rating of at least 4 |
| Inputs | Prior positive movie IDs and a full set of previously rated IDs |
| Outputs | Ranked movie IDs and relative relevance scores |
| Preserved evaluation | One seed, global chronological split, fixed warm catalog |
| Inference selection | Highest validation NDCG@10; retrieval-only in the preserved run |
| Deployment status | Offline prototype; no production deployment claim |

Implementation details are in [METHODOLOGY.md](METHODOLOGY.md). Numerical evidence is preserved in [`results.json`](../runs/movielens_cpu/results.json), with a summary in [`EXPERIMENT_RESULTS.md`](../EXPERIMENT_RESULTS.md).

## Intended use

The repository supports inspection, reproduction, and extension of a small recommendation experiment. Appropriate uses include studying candidate generation versus reranking, evaluating history and candidate masking, comparing supervised and distilled students, and measuring inference cost under stated conditions.

It is a work sample of model implementation and scientific evaluation. It does not demonstrate advertising bidding, budget pacing, auction design, online revenue improvement, or operation at a commercial platform's scale. Scores should not be interpreted as calibrated click, conversion, or watch probabilities.

## Data and eligibility

The recorded dataset is [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/). The raw data is downloaded separately and remains subject to its original terms. Models use rating events and IDs, without demographics or movie content features.

The global 80th and 90th timestamp quantiles separate training, validation, and test. Histories contain only events with strictly earlier timestamps. Equal-time events cannot predict one another. The neural input uses at most 20 prior positive movies; exclusion filtering uses **every** previously rated movie, including low ratings and older history.

The catalog is fixed to 1,616 training-period movies. Cold-item targets, events without prior positive history, repeated targets, and cases without eligible negatives are excluded and counted. The resulting run has 42,740 training examples, 5,414 validation examples, and 5,406 test examples. These metrics therefore describe eligible warm-catalog events, not all user requests.

Rating timestamps may differ from when a movie was watched. Low ratings are excluded from subsequent recommendations but are not used as explicit negative preference labels. Sampled unobserved items are not known dislikes.

## Recorded quality results

All rows below use the same held-out test queries. Rerankers see only the retriever's top 100 eligible candidates, and the target is never inserted into that set.

| Variant | Test HR@10 | Test NDCG@10 |
|---|---:|---:|
| Popularity | 8.546% | 0.043120 |
| Two-tower retrieval-only | **11.173%** | **0.055661** |
| GRU reranker | 5.549% | 0.025865 |
| Student without distillation | 4.994% | 0.023587 |
| Distilled student | 5.235% | 0.025025 |

Retrieval improves HR@10 by about **30.7% relative to popularity**, or **2.627 percentage points**. Distillation improves NDCG@10 by about **6.1% relative to the same student architecture without distillation**. It does not outperform the teacher or retrieval-only. The retriever contains the test target in its top 100 for about 47.37% of queries, which bounds the opportunity available to these rerankers.

The experiment uses one seed and three training epochs per model. It does not establish statistical significance, optimized benchmark performance, or general superiority of one architecture across datasets. Model selection uses validation results; the test figures document the selected configuration and experimental comparisons.

## Efficiency evidence

The preserved report records a single-process CPU run with two PyTorch threads, PyTorch `2.15.0+cpu`, batch size 16, history length 20, and 100 retrieved candidates. The processor model was not recorded. These are the original artifact's environment fields, not a promise that another installation will reproduce identical timings.

| Comparison | Recorded observation | Interpretation |
|---|---|---|
| Compiled versus eager student ranking | 0.314918 ms to 0.092221 ms median per batch | About 3.41× warm ranking speedup |
| Compiled versus eager retrieval-plus-student pipeline | 0.562329 ms to 0.506311 ms median per batch | About 10.0% lower warm pipeline latency |
| Student versus GRU state dictionary | 116,049 versus 327,810 bytes | About 64.6% smaller serialized model |
| HNSW versus cached exact retrieval | 1.626401 versus 0.300202 ms median per batch | HNSW was slower for this catalog and workload |

Compilation timing excludes the first call, which is recorded separately. Latencies are serial, in-process batch timings with no request queue, network, or feature-service overhead. Derived examples per second do not establish concurrent production throughput. Checkpoint reduction is not a measurement of runtime memory reduction.

CUDA, automatic mixed precision, and DDP training paths are implemented, but the preserved run contains **no GPU or multi-GPU benchmark**. Optional code support should be distinguished from measured acceleration.

## Known limitations

- **Data coverage:** The dataset and positive-rating formulation do not represent contemporary traffic, ad exposures, or all forms of preference. Results do not generalize automatically to another audience or product.
- **Cold start:** Unknown movie IDs have no trained embedding. Evaluation excludes history-free and cold-item cases rather than establishing quality on them.
- **Popularity and coverage:** Event-weighted evaluation can emphasize active users. The preserved retrieval-only top-10 lists cover about 9.90% of the catalog; the distilled student's lists cover about 4.52%. Aggregate ranking quality does not establish balanced exposure.
- **Sequence meaning:** GRU inputs follow recorded rating order, and prior timestamp ties have a deterministic representation. They do not establish actual consumption order.
- **Scaling:** Full-catalog objectives, dense masks, replicated embeddings, and local candidate scoring are small-data reference choices. Larger catalogs require a new systems evaluation.
- **Evaluation scope:** No online A/B experiment, counterfactual evaluation, calibrated probability assessment, or causal effect estimate is provided.
- **Operational scope:** The repository does not supply a production feature store, availability guarantees, model-monitoring service, or an externally deployed recommendation API.

## Use and extension guidance

Keep data preprocessing, item-ID mapping, model weights, and cached item vectors consistent. Rebuild the index after weight changes. Preserve the complete past-only exclusion set when truncating neural history, and evaluate retrieval misses as misses instead of inserting the held-out answer.

For a new dataset or deployment setting, establish its own data permissions, split protocol, baseline, cold-start policy, quality criteria, and workload measurements. Tune on validation data, reserve test data for final comparisons, and report unsuccessful interventions alongside successful ones. This project makes those decisions inspectable; it does not replace validation for a different application.
