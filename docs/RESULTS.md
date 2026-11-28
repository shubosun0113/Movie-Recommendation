# Recorded experiment results

**Two-tower retrieval was the best model in this experiment.** Its test Hit Rate@10
was 11.173%, compared with 8.546% for popularity. Adding the GRU reranker reduced
quality. Distillation improved the compact student relative to its nondistilled
counterpart, and compilation accelerated student inference, but neither made the
student competitive with retrieval-only recommendation quality.

The tables below are derived from the preserved
[recorded CPU report](../runs/movielens_cpu/results.json). They describe one
configuration and seed, rather than a tuned benchmark or evidence of statistical
significance. Current verification runs are documented separately; they do not
overwrite these original measurements.

![Recorded model quality and CPU inference measurements](assets/results.svg)

*Left: test NDCG@10 for the base model comparisons. Right: warm median latency
per batch of 16 for ranking alone and retrieval plus ranking. The timing panel
compares the experimental rankers, not the validation-selected retrieval-only
configuration. Source: the recorded JSON report linked above.*

## 1. Experiment and evidence

| Setting | Recorded value |
|---|---|
| Dataset | MovieLens 100K rating events |
| Raw ratings / users | 100,000 / 943 |
| Positive events | 55,375 ratings of at least 4 |
| Training / validation / test examples | 42,740 / 5,414 / 5,406 |
| Warm catalog | 1,616 training-period items |
| Split | Global timestamp quantiles, approximately 80% / 10% / 10% |
| History / candidate limit | 20 positive events / 100 retrieved items |
| Training | Seed 7; 3 epochs per model; batches of 256; 8 negative candidates |
| Runtime | Linux x86-64; PyTorch 2.15.0+cpu; 2 PyTorch CPU threads; 1 process |
| Model selection | Highest validation NDCG@10; selected `retrieval_only` |

The source records nine logical CPUs, but does not identify the CPU model. It also
does not record the original Python, NumPy, or Faiss versions, or a dataset
checksum. These omissions limit exact environment reconstruction. Local paths in
the original report are historical provenance, not required directory locations.

Metrics are averaged over eligible events. Histories contain only earlier
positive events; the exclusion set contains **all** earlier rated items. Test
targets are not inserted into retrieval candidates. Model weights remain frozen
as histories advance through validation and test. The test excludes 66 cold-item
targets and 157 targets with no earlier positive history; it does not evaluate
cold-start quality. See [Methodology](METHODOLOGY.md) for the complete protocol.

The preserved report's SHA-256 is:

```text
be3bd1c61cbb56e8407786e5cd658934dbf0c528ac0b001c45220f24da59680a
```

Recompute the tables and derived comparisons with a standard-library-only script:

```bash
python scripts/summarize_results.py --check
python scripts/summarize_results.py runs/my_run/results.json --check
```

The check verifies report consistency; it does not retrain or evaluate models.

## 2. Recommendation quality

HR@10 is the fraction of eligible next-positive targets appearing among the ten
recommendations. With one target per query, NDCG@10 is zero for a miss and
`1 / log2(rank + 1)` for a hit. Catalog coverage is the fraction of the 1,616-item
catalog appearing in at least one recommended top ten across the evaluated
queries. Higher coverage does not by itself establish better recommendations.

| Model | Validation HR@10 | Validation NDCG@10 | Test HR@10 | Test NDCG@10 | Test coverage@10 |
|---|---:|---:|---:|---:|---:|
| Popularity | 9.088% | 0.047305 | 8.546% | 0.043120 | 5.507% |
| **Two-tower retrieval only** | **11.544%** | **0.060059** | **11.173%** | **0.055661** | 9.901% |
| GRU reranker | 5.079% | 0.025501 | 5.549% | 0.025865 | 8.168% |
| Student without distillation | 4.895% | 0.022350 | 4.994% | 0.023587 | 6.869% |
| Distilled student | 5.042% | 0.025537 | 5.235% | 0.025025 | 4.517% |
| Distilled student, INT8 Linear | — | — | 5.198% | 0.024827 | 4.517% |
| Distilled student, compiled | — | — | 5.235% | 0.025025 | 4.517% |

The final two rows are separately evaluated inference variants. A dash means
that a validation result was not recorded for that variant; neither variant was
used to select the default model.

The test target appears in the retriever's top 100 on **47.373%** of queries.
Rerankers can only reorder those candidates; they cannot recover omitted targets.
The GRU nevertheless performs worse than the retriever's original top-ten
ordering, so candidate recall alone does not explain its quality loss. A useful
next experiment is to inspect candidate ranking, negative sampling, and whether
the learned ranker should incorporate the retrieval score. These are proposed
experiments, not demonstrated fixes.

### Relative improvements and their denominators

The script computes these ratios using unrounded source values:

| Comparison | Formula | Result |
|---|---|---:|
| Retrieval HR@10 versus popularity | `100 × (retrieval HR / popularity HR − 1)` | **30.7359% relative gain** |
| Retrieval HR@10 absolute change | `100 × (retrieval HR − popularity HR)` | **2.6267 percentage points** |
| Distilled versus nondistilled student NDCG@10 | `100 × (distilled NDCG / plain-student NDCG − 1)` | **6.0974% relative gain** |
| Student versus teacher checkpoint size | `100 × (1 − 116049 / 327810)` | **64.5987% smaller** |

The distillation gain compares **the same small architecture with and without
distillation**. It is not a gain over the teacher or retrieval-only model. The
size comparison uses serialized state-dictionary bytes, not peak memory or
parameter count.

## 3. Inference measurements

All main timings use a fixed batch of **16** validation queries, histories of up
to **20** items, and **100** candidates, with **10 warmup calls and 100 timed
calls**. Measurements are serial and in-process. The unit is milliseconds per
batch, not per user request. Queueing, network, request serialization, and
concurrent production load are outside the measured workload.

| Variant | Ranking median, ms/batch | Retrieval + ranking median, ms/batch | State dictionary, bytes |
|---|---:|---:|---:|
| GRU teacher | 1.184846 | 1.353784 | 327,810 |
| Distilled student, eager | 0.314918 | 0.562329 | 116,049 |
| Distilled student, INT8 Linear | 0.244420 | 0.675665 | 111,100 |
| Distilled student, compiled | 0.092221 | 0.506311 | Not separately recorded |

Compilation reduced student ranking median time by a factor of **3.4148×**:

```text
ranking speedup = eager_student_ranker_median / compiled_student_ranker_median
```

Its retrieval-plus-ranking median latency reduction was **9.9617%**:

```text
pipeline reduction (%) = 100 × (1 − compiled_pipeline_median / eager_pipeline_median)
```

The different gains reflect the broader workload in the pipeline measurement.
The recorded first compiled call took **1.173619 seconds**, including compilation,
and is reported separately from warmed execution. Compiled and eager students
have identical reported test HR@10 and NDCG@10 in this run; this is not a guarantee
for every backend, model, or input shape.

INT8 quantizes Linear layers only. It improved the isolated ranking microbenchmark
but **worsened pipeline latency** and slightly reduced test quality in this run.
There is therefore no supported claim that INT8 improved overall inference here.

### Additional systems comparisons

| Experiment | Median, ms/batch | Interpretation |
|---|---:|---|
| Teacher, redundant candidate loop | 82.760254 | Recomputes history for each candidate; 2 warmups and 20 timed calls |
| Teacher, vectorized candidates | 1.184846 | Shares history computation; numerical agreement checked before timing |
| Exact retrieval, recomputed item tower | 0.340006 | Computes catalog vectors during each call |
| Exact retrieval, cached item vectors | 0.300202 | Reuses model-version-specific vectors |
| HNSW approximate retrieval | 1.626401 | Slower than cached exact search on this small catalog |

The deliberately redundant teacher loop illustrates removal of repeated work;
it is not a competitive external baseline. HNSW's mean overlap with exact top-100
neighbors was 100% on the 16 timed queries. That number is **neighbor overlap**,
not relevant-item recall. Its recorded full-test relevance metrics match exact
retrieval for the evaluated variants, but these small-catalog observations do
not establish scaling performance.

## 4. What the experiment supports

- A two-tower model improves next-positive-rating retrieval over popularity under
  the specified chronological, warm-catalog protocol.
- A more complex reranker can perform worse; validation determines the default.
- Distillation improves this compact student's ranking quality relative to its
  controlled baseline while using a smaller checkpoint than the teacher.
- Compilation and quantization must be evaluated on complete workloads as well
  as isolated model kernels.

Only one seed and configuration are recorded. No multi-seed variability,
confidence interval, randomized online experiment, business uplift, or production
deployment is measured. Rating timestamps are not verified viewing order or ad
impression logs. Scores are not calibrated click or conversion probabilities.
The dataset and objective do not establish performance on advertising bidding,
budget pacing, or modern streaming catalogs. Optional CUDA/AMP/DDP interfaces are
implementation features; the recorded evidence is single-process CPU execution.

See [Model Card](MODEL_CARD.md) for intended use and limitations, and
[Reproducibility](REPRODUCIBILITY.md) for commands and the current verification
record.
