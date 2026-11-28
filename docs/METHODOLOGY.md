# Methodology

This project studies two related questions: how to rank the next positive movie-rating event, and how model choice changes inference cost. It compares a popularity baseline, a two-tower retriever, a GRU reranker, and two compact student rankers. Recommendation quality and inference performance are evaluated separately.

The implementation is an offline research prototype. Its relevance scores are not calibrated click probabilities, and its rating timestamps are not verified movie-viewing order. The preserved experiment and configuration are in [`runs/movielens_cpu/results.json`](../runs/movielens_cpu/results.json).

## 1. Data and prediction task

[`recsys/data.py`](../recsys/data.py) reads MovieLens `u.data` or a compatible ratings CSV. Each input event contains a user ID, movie ID, rating, and timestamp. The recorded experiment uses MovieLens 100K: 100,000 rating events from 943 users. No user demographics, movie text, or image features enter the models.

A rating of at least 4 is a positive event. At a positive event's timestamp, the model must rank that movie among eligible catalog items using information available strictly before the event. One event supplies one relevant target; metrics average over eligible events rather than giving each user equal weight.

### Global chronological partition

The 80th and 90th percentiles of all rating timestamps determine global training and validation cutoffs. An event belongs to training when its timestamp is at or before the first cutoff, validation when it is after that cutoff and at or before the second, and test otherwise. Ties can make the event counts differ from an exact 80/10/10 division.

This is a global temporal split, not random interaction splitting or per-user leave-one-out. Model weights are trained only on training examples. During validation and test, histories incorporate earlier observed events while the weights remain frozen.

The catalog contains every movie ID observed by the training cutoff, including movies with only low ratings. This provides a fixed warm catalog; it does not reconstruct the catalog available at each historical movie-release date.

### History, exclusions, and timestamp ties

For user $u$ immediately before timestamp $t$:

- The neural history contains up to the last 20 distinct positively rated movies, in rating-event order, right-padded with ID 0.
- The exclusion set contains **all** previously rated catalog items, at every rating level, including items older than the truncated neural history.
- Events sharing a timestamp are all queried before any event in that timestamp group updates history. An equal-time rating cannot predict another equal-time rating.
- Earlier tied groups use deterministic item-ID ordering in the GRU input. This is an encoding convention, not evidence of their actual viewing sequence.

The pipeline skips cold-item targets, events with no past positive history, targets previously rated by the user, and cases without an eligible negative. It records skip counts by split. Unknown items do not acquire an embedding from future validation or test data.

| Quantity | Preserved MovieLens run |
|---|---:|
| Raw ratings | 100,000 |
| Ratings at least 4 | 55,375 |
| Training-period catalog items | 1,616 |
| Eligible training examples | 42,740 |
| Eligible validation examples | 5,414 |
| Eligible test examples | 5,406 |
| Training cutoff, Unix timestamp | 889237269 |
| Validation cutoff, Unix timestamp | 891382271 |

These counts describe this preprocessing configuration, not every possible MovieLens protocol. The data and its terms remain available from [GroupLens](https://grouplens.org/datasets/movielens/100k/); the raw dataset is downloaded separately.

## 2. Retrieval and optional reranking

```mermaid
flowchart TD
    A[Past positive history] --> B[Query tower]
    C[Catalog movie IDs] --> D[Item tower and cached vectors]
    B --> E[Exact retrieval with seen-item filtering]
    D --> E
    E --> F[Retrieval top 10]
    E --> G[Top 100 candidates]
    G --> H[Optional GRU or student reranker]
    H --> I[Reranked top 10]
```

Retrieval-only and reranked outputs are separate evaluated variants. A target missing from the retrieved top 100 remains a miss for every reranker. Evaluation never inserts the answer into the candidate set.

### Popularity baseline

The baseline counts positive rating events within the training period and recommends the most frequent eligible items. It uses the same full seen-item exclusion rule as the neural models. Its counts remain fixed during evaluation.

### Two-tower retriever

[`TwoTower`](../recsys/models.py) has a shared movie-embedding table and two independent multilayer perceptrons: one for the history query and one for catalog items. The query begins with a masked mean of historical movie embeddings. Both towers output normalized 32-dimensional vectors; each uses a 64-unit hidden layer with ReLU.

For history $H$ and movie $i$, let $z_H$ and $v_i$ denote the normalized query and item vectors. Training uses

$$
s(H,i)=z_H^\top v_i/\tau,\qquad \tau=0.1,
$$

and exact full-catalog cross-entropy over eligible items $A(H)$:

$$
\mathcal{L}_{\mathrm{retrieval}}
=-\log\frac{\exp s(H,i^+)}{\sum_{j\in A(H)}\exp s(H,j)}.
$$

The full seen set is masked in the denominator, and the target is retained. Both towers and the shared embedding table receive gradients. Full-catalog training is practical for this experiment's 1,616 movies; it is not a large-catalog sampled-softmax implementation.

There is no user-ID embedding table. A new user can therefore be encoded from recognized positive movie history, but an unseen movie has no learned representation. Item vectors are cacheable only after model weights are fixed. `ExactRetriever` caches the item tower, scores the catalog by matrix multiplication, and applies exclusions before selecting candidates. Omitting the positive temperature scale during inference preserves ranking order.

### GRU ranker

[`SequenceRanker`](../recsys/models.py) owns a separate 32-dimensional embedding table. A single-layer, unidirectional GRU with 64 hidden units encodes the history. The model selects the last valid sequence output and projects it to a 32-dimensional query. Trailing padding cannot replace that selected state.

For query $q$ and candidate embedding $e_i$, the scoring network receives

$$
[q;\ e_i;\ q\odot e_i;\ |q-e_i|]
$$

and applies a 128-to-64-to-1 MLP to produce an unrestricted relevance logit. Candidate scoring computes the history representation once per query, then scores all candidates in a vectorized operation. The nonlinear interaction scorer cannot be replaced by an independently cached item vector and a single dot product.

## 3. Ranking objective and negative sampling

[`fit_ranker`](../recsys/training.py) places the observed positive first in each training candidate list. The default list adds eight unique unobserved items. With the frozen retriever available, half are its highest-scoring eligible candidates and half are uniformly sampled from the remaining eligible items, without replacement. If a batch row has fewer eligible candidates, the negative count is reduced to the batch's minimum available count.

Sampling excludes the target and all previously rated items. It does not consult future positive labels. An unobserved sampled item is a comparison candidate, not a confirmed dislike.

The teacher and undistilled student minimize the mean pairwise logistic loss:

$$
\mathcal{L}_{\mathrm{pair}}
=\frac{1}{BK}\sum_{b=1}^{B}\sum_{j=1}^{K}
\log\left(1+\exp(a_{b,j}^{-}-a_b^{+})\right).
$$

This trains relative ordering between an observed positive and sampled alternatives. It does not estimate impression-conditioned click-through or conversion probabilities.

## 4. Compact student and controlled distillation comparison

[`PooledRanker`](../recsys/models.py) replaces the GRU with masked mean pooling, uses 16-dimensional embeddings, and reduces the interaction MLP's hidden width to 32. The student cannot represent history order. Its compact architecture, rather than distillation alone, creates the model-size reduction.

[`recsys/run.py`](../recsys/run.py) creates two students from identical initial weights. They share the architecture, training examples, sampling procedure, epoch count, and optimizer settings:

1. The plain student trains only on the pairwise objective.
2. The distilled student also matches the frozen GRU teacher's score distribution over the same positive-and-negative candidate list.

With temperature $T=2$ and weight $\lambda=0.5$:

$$
p_T=\operatorname{softmax}(a_T/T),\qquad
p_S=\operatorname{softmax}(a_S/T),
$$

$$
\mathcal{L}_{\mathrm{student}}
=(1-\lambda)\mathcal{L}_{\mathrm{pair}}
+\lambda T^2D_{\mathrm{KL}}(p_T\Vert p_S).
$$

Teacher logits are computed without gradients; the teacher is in evaluation mode. The controlled comparison isolates the addition of this distillation term within the recorded setup. One seed does not establish a general or statistically significant improvement.

## 5. Training and model selection

The recorded configuration uses three epochs per model, batch size 256, AdamW with learning rate 0.001 and weight decay 0.0001, and gradient-norm clipping at 1. The seed is 7. Training proceeds through retrieval, GRU teacher, plain student, and distilled student.

Validation NDCG@10 chooses the default inference variant after training. In the preserved run, **retrieval-only wins**. The GRU and both students perform worse than retrieval-only on validation and test. They remain useful comparisons for studying modeling failures, compression, and inference cost; they are not presented as quality improvements over the retriever.

The training module also exposes CUDA, mixed precision, and DistributedDataParallel paths. In DDP, batch size is per process, examples are partitioned, gradients synchronize, and incomplete global batches are dropped to keep step counts equal. Model and item-embedding weights are replicated rather than sharded. These paths are separate from the preserved single-process CPU measurements; no GPU speedup or distributed scaling follows from those measurements.

## 6. Quality metrics and measurement boundaries

[`recsys/evaluation.py`](../recsys/evaluation.py) reports full-pipeline metrics over the same eligible queries. With one relevant target and one-based target rank $r$:

$$
\mathrm{HR}@K=\mathbf{1}\{r\leq K\},\qquad
\mathrm{NDCG}@K=\frac{\mathbf{1}\{r\leq K\}}{\log_2(r+1)}.
$$

Each query's ideal DCG equals 1. Missing targets contribute zero. Metrics average over events. Catalog coverage is the fraction of warm-catalog movies appearing at least once among recommendations. Retrieval Hit Rate@100 measures target availability before reranking; it is distinct from final HR@10 and from ANN overlap with exact neighbors.

Timing uses a fixed batch of 16 validation queries with up to 20 history items and 100 candidates. Normal paths use 10 warmups and 100 measured serial calls. The intentionally redundant candidate-loop baseline uses two warmups and at most 20 measured calls. Median batch latency excludes network, request queues, and feature services. Compilation's first call is recorded separately from warm timing.

`torch.compile` wraps the actual `score_candidates` method. The optional CPU INT8 experiment changes Linear layers only. Optional Faiss HNSW is compared with exact retrieval on the same cached item vectors; it does not supply evidence of faster retrieval at this small catalog size. Checkpoint bytes measure serialized state dictionaries, not peak RAM or device memory.

## 7. Boundaries and next experiments

The experiment provides an auditable modeling and inference comparison, with several limits:

- A single configuration and seed provide no confidence interval or significance claim.
- A rating dataset cannot measure exposure, clicks, watch duration, advertiser outcomes, or online business impact.
- Warm-catalog filtering excludes cold-item and history-free cases from the reported ranking metrics.
- Dense catalog scoring, dense seen masks, and replicated embeddings limit training scalability.
- Cached vectors require explicit rebuilding after weight changes; version labels are not automatic integrity proofs.
- Better sequence or student models must first beat retrieval-only on validation before an efficiency gain is relevant to selecting them.

Useful follow-up experiments include multiple seeds, validation-based tuning of negative sampling and retrieval-score features, explicit cold-start evaluation, and latency/quality sweeps over candidate count. None is claimed as a completed result here.
