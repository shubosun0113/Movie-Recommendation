"""Full-pipeline recommendation metrics and controlled serving comparisons."""
from __future__ import annotations

import io
import time
import numpy as np
import torch

from .data import batch_tensors
from .serving import ExactRetriever, Recommender, benchmark_callable, optimize_ranker


def metric_sums(recommendations, targets, k=10):
    recs = recommendations[:, :k]
    hits = recs.eq(targets[:, None])
    weights = 1.0 / torch.log2(torch.arange(2, recs.shape[1] + 2, device=recs.device).float())
    return float(hits.any(1).float().sum()), float((hits * weights).sum())


@torch.inference_mode()
def evaluate(examples, num_items, popularity, retriever, rankers, *,
             candidate_k=100, top_n=10, batch_size=128, device="cpu"):
    """No positive injection: an unretrieved target is a miss in final metrics."""
    accum = {name: [0., 0.] for name in ["popularity", "retrieval_only", *rankers]}
    covered = {name: set() for name in accum}
    target_retrieved = 0
    pop = torch.tensor(popularity, device=device)
    for start in range(0, len(examples), batch_size):
        ix = np.arange(start, min(start + batch_size, len(examples)))
        h, target, seen = batch_tensors(examples, ix, num_items, device)
        candidates, _ = retriever.retrieve(h, candidate_k, seen)
        target_retrieved += int(candidates.eq(target[:, None]).any(1).sum())
        pop_scores = pop[None, :].expand(len(ix), -1).masked_fill(seen, -torch.inf)
        pop_values, pop_ids = pop_scores.topk(min(top_n, num_items), dim=1)
        pop_ids = pop_ids.masked_fill(~torch.isfinite(pop_values), 0)
        outputs = {"popularity": pop_ids, "retrieval_only": candidates[:, :top_n]}
        for name, ranker in rankers.items():
            ranker.eval()
            scores = ranker.score_candidates(h, candidates).masked_fill(candidates == 0, -torch.inf)
            vals, order = scores.topk(min(top_n, candidates.shape[1]), dim=1)
            outputs[name] = candidates.gather(1, order).masked_fill(~torch.isfinite(vals), 0)
        for name, ids in outputs.items():
            hit, ndcg = metric_sums(ids, target, top_n)
            accum[name][0] += hit
            accum[name][1] += ndcg
            covered[name].update(ids[ids > 0].cpu().flatten().tolist())
    n = len(examples)
    return {"queries": n, "candidate_k": candidate_k,
            "retrieval_hit_rate_at_k": target_retrieved / n,
            "metrics": {name: {f"hit_rate_at_{top_n}": hit/n,
                               f"ndcg_at_{top_n}": ndcg/n,
                               f"catalog_coverage_at_{top_n}": len(covered[name])/num_items}
                        for name, (hit, ndcg) in accum.items()},
            "protocol": "full warm-catalog retrieval; no target injection; single next-positive-rating target per query"}


def serialized_model_bytes(model):
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    return stream.tell()


@torch.inference_mode()
def performance_suite(examples, num_items, retriever, teacher, student, *,
                      candidate_k=100, batch_size=16, repeats=100,
                      device="cpu", include_compile=False):
    """Benchmark fixed query inputs; results exclude network/queue latency.

    Results are not measured under concurrent request arrivals. Both naive and
    vectorized paths perform the same scoring computation and are compared for
    output equality before timing. Approximate variants require separate quality
    evaluation. Compile startup is reported separately.
    """
    ix = np.arange(min(batch_size, len(examples)))
    h, _, seen = batch_tensors(examples, ix, num_items, device)
    candidates, _ = retriever.retrieve(h, candidate_k, seen)
    teacher.eval(); student.eval()
    naive = lambda: torch.stack([teacher(h, candidates[:, j]) for j in range(candidates.shape[1])], 1)
    vectorized = lambda: teacher.score_candidates(h, candidates)
    torch.testing.assert_close(naive(), vectorized(), rtol=1e-5, atol=1e-6)
    options = dict(device=device, batch_size=len(ix), repeats=repeats, warmup=10)
    # Keep the deliberately redundant baseline brief, but report its count.
    rows = {"teacher_naive_candidate_loop": benchmark_callable(naive, **{**options, "repeats": min(20, repeats), "warmup": 2}),
            "teacher_vectorized": benchmark_callable(vectorized, **options),
            "student_vectorized": benchmark_callable(lambda: student.score_candidates(h, candidates), **options)}
    sizes = {"teacher": serialized_model_bytes(teacher), "student": serialized_model_bytes(student)}
    variants = {}
    if torch.device(device).type == "cpu":
        try:
            quantized = optimize_ranker(student, "int8_cpu")
            _ = quantized.score_candidates(h, candidates)
            variants["student_int8_linear"] = quantized
            rows["student_int8_linear"] = benchmark_callable(lambda: quantized.score_candidates(h, candidates), **options)
            sizes["student_int8_linear"] = serialized_model_bytes(quantized)
        except (RuntimeError, AttributeError, ImportError, NotImplementedError) as exc:
            rows["student_int8_linear"] = {"status": "unsupported", "reason": str(exc)}
    if include_compile:
        try:
            compiled = optimize_ranker(student, "compile")
            if torch.device(device).type == "cuda": torch.cuda.synchronize()
            begin = time.perf_counter()
            scores = compiled.score_candidates(h, candidates)
            if torch.device(device).type == "cuda": torch.cuda.synchronize()
            cold_seconds = time.perf_counter() - begin
            torch.testing.assert_close(scores, student.score_candidates(h, candidates), rtol=1e-4, atol=1e-5)
            rows["student_compiled"] = benchmark_callable(lambda: compiled.score_candidates(h, candidates), **options)
            rows["student_compiled"]["first_call_seconds_including_compile"] = cold_seconds
            variants["student_compiled"] = compiled
        except Exception as exc:
            # Compiler failures must stay visible; never report an eager fallback.
            rows["student_compiled"] = {"status": "failed", "reason": str(exc)[:1500]}
    all_ids = torch.arange(1, num_items + 1, device=device)
    def uncached_retrieval():
        q = retriever.model.encode_user(h)
        v = retriever.model.encode_items(all_ids)
        return (q @ v.T).masked_fill(seen[:, 1:], -torch.inf).topk(min(candidate_k, num_items), 1)
    rows["retrieval_recompute_item_tower"] = benchmark_callable(uncached_retrieval, **options)
    rows["retrieval_cached_item_vectors"] = benchmark_callable(lambda: retriever.retrieve(h, candidate_k, seen), **options)
    for name, ranker in {"teacher": teacher, "student": student, **variants}.items():
        pipe = Recommender(retriever, ranker)
        rows["pipeline_" + name] = benchmark_callable(lambda p=pipe: p.recommend(h, candidate_k, 10, seen), **options)
    return {"candidate_k": candidates.shape[1], "history_length": h.shape[1],
            "latency": rows, "serialized_state_dict_bytes": sizes,
            "notes": ["CPU/CUDA wall-clock timings on a fixed batch after warmup.",
                      "Serial in-process timings exclude feature RPC, service queues, serialization, and network.",
                      "INT8 mode quantizes Linear layers only; embeddings remain FP32.",
                      "No concurrent-QPS or distributed-scaling claim follows from this benchmark."]}, variants
