"""Exact retrieval, two-stage inference, and reproducible latency measurements.

This is an offline research serving reference, not a production web server.
Item IDs are 1..num_items; zero denotes padding and is never recommended.
An exact index is intentionally used as the quality baseline before adding ANN.
"""

from __future__ import annotations

import copy
import math
import statistics
import time
from typing import Any, Callable

import torch
from torch import nn
from torch.nn import functional as F


def _model_device(model: nn.Module) -> torch.device:
    """Locate model parameters without assuming a particular wrapper type."""
    parameter = next(model.parameters(), None)
    if parameter is not None:
        return parameter.device
    buffer = next(model.buffers(), None)
    return buffer.device if buffer is not None else torch.device("cpu")


class ExactRetriever:
    """Precompute item vectors once, then score all items for each query.

    ``model_version`` is an explicit consistency contract. Call rebuild_index
    after training or loading different weights. Updating query weights while
    retaining vectors produced by old item weights creates an invalid index.
    ``expected_version`` optionally makes a caller's deployment version check
    explicit; it is not an automatic hash of model parameters.
    """

    def __init__(
        self,
        model: nn.Module,
        num_items: int,
        model_version: str,
        index_batch_size: int = 4096,
    ) -> None:
        if num_items < 1:
            raise ValueError("num_items must be positive")
        if index_batch_size < 1:
            raise ValueError("index_batch_size must be positive")
        self.model = model
        self.num_items = int(num_items)
        self.index_batch_size = int(index_batch_size)
        self.model_version = ""
        self.item_vectors: torch.Tensor
        self.rebuild_index(model_version)

    @torch.inference_mode()
    def rebuild_index(self, model_version: str) -> None:
        """Rebuild all item vectors; callers must version weights and index together."""
        if not isinstance(model_version, str) or not model_version:
            raise ValueError("A nonempty model_version is required")
        self.model.eval()
        device = _model_device(self.model)
        vectors = []
        for begin in range(1, self.num_items + 1, self.index_batch_size):
            ids = torch.arange(
                begin,
                min(begin + self.index_batch_size, self.num_items + 1),
                device=device,
            )
            encoded = self.model.encode_items(ids)
            vectors.append(F.normalize(encoded, p=2, dim=-1).detach())
        self.item_vectors = torch.cat(vectors, dim=0).contiguous()
        self.model_version = model_version

    @torch.inference_mode()
    def retrieve(
        self,
        history: torch.Tensor,
        k: int,
        seen_mask: torch.Tensor | None = None,
        expected_version: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return candidate IDs and cosine scores, both shape [batch, min(k, N)].

        History contains right-padded item IDs and is always excluded. A
        ``seen_mask`` of shape [batch, N+1] can additionally exclude interactions
        omitted from a truncated history. It must contain only information
        available at the prediction time. Do not build it from future events.

        When a user has fewer eligible items than k, remaining positions are
        filled with ID 0 and score -inf. Downstream ranking must retain this mask.
        """
        if k < 1:
            raise ValueError("k must be positive")
        if history.ndim != 2:
            raise ValueError("history must have shape [batch, history_length]")
        if expected_version is not None and expected_version != self.model_version:
            raise ValueError(
                f"Index version {self.model_version!r} differs from "
                f"requested model version {expected_version!r}"
            )
        device = self.item_vectors.device
        if _model_device(self.model) != device:
            raise ValueError("Model device changed: rebuild the item index")
        history = history.to(device=device, dtype=torch.long)
        if torch.any(history < 0) or torch.any(history > self.num_items):
            raise ValueError("history contains an out-of-catalog item ID")
        self.model.eval()
        queries = F.normalize(self.model.encode_user(history), p=2, dim=-1)
        scores = queries @ self.item_vectors.T

        excluded = torch.zeros(
            (history.shape[0], self.num_items + 1),
            device=device,
            dtype=torch.bool,
        )
        excluded[:, 0] = True
        excluded.scatter_(1, history, True)
        if seen_mask is not None:
            if seen_mask.shape != excluded.shape:
                raise ValueError("seen_mask must have shape [batch, num_items + 1]")
            excluded |= seen_mask.to(device=device, dtype=torch.bool)
        scores.masked_fill_(excluded[:, 1:], -torch.inf)

        candidate_scores, zero_based_ids = scores.topk(
            k=min(int(k), self.num_items), dim=1
        )
        candidate_ids = zero_based_ids + 1
        candidate_ids.masked_fill_(~torch.isfinite(candidate_scores), 0)
        return candidate_ids, candidate_scores


class Recommender:
    """Retrieve a candidate set, then rank only those items.

    The retriever and ranker are different trained models. Their item-ID mapping
    must be identical. This reference requires both stages on the same device.
    """

    def __init__(self, retriever: ExactRetriever, ranker: nn.Module) -> None:
        self.retriever = retriever
        self.ranker = ranker.eval()

    @torch.inference_mode()
    def recommend(
        self,
        history: torch.Tensor,
        candidate_k: int = 100,
        top_n: int = 10,
        seen_mask: torch.Tensor | None = None,
        expected_version: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return recommended IDs and relevance logits, padding invalid IDs with zero."""
        if top_n < 1:
            raise ValueError("top_n must be positive")
        device = self.retriever.item_vectors.device
        if _model_device(self.ranker) != device:
            raise ValueError("Retriever and ranker must be on the same device")
        history = history.to(device=device, dtype=torch.long)
        candidates, _ = self.retriever.retrieve(
            history, candidate_k, seen_mask, expected_version
        )
        self.ranker.eval()
        scores = self.ranker.score_candidates(history, candidates)
        # A padded candidate can have a finite neural score: mask it explicitly.
        scores = scores.masked_fill(candidates == 0, -torch.inf)
        ranked_scores, order = scores.topk(
            k=min(int(top_n), candidates.shape[1]), dim=1
        )
        ranked_ids = candidates.gather(1, order)
        ranked_ids.masked_fill_(~torch.isfinite(ranked_scores), 0)
        return ranked_ids, ranked_scores

    __call__ = recommend


def _percentile(sorted_values: list[float], q: float) -> float:
    position = (len(sorted_values) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    return sorted_values[lo] + (position - lo) * (
        sorted_values[hi] - sorted_values[lo]
    )


def benchmark_callable(
    fn: Callable[[], Any],
    *,
    warmup: int = 20,
    repeats: int = 100,
    device: torch.device | str = "cpu",
    batch_size: int = 1,
) -> dict[str, Any]:
    """Measure warm, serial, in-process execution; exclude compile/startup costs.

    CUDA is synchronized before and after every timed call. Times include only
    the work in ``fn``: wrap the full pipeline to measure end-to-end execution,
    or wrap a single model for a microbenchmark. Service/network/queue latency
    is absent. The derived throughput is closed-loop batch throughput and must
    not be reported as maximum concurrent production QPS.

    Warmup can trigger compilation, which should be measured separately when
    cold-start latency matters. CPU threads, hardware and batch size should be
    recorded alongside results. This function never changes thread settings.
    """
    if warmup < 0 or repeats < 1 or batch_size < 1:
        raise ValueError("warmup >= 0, repeats >= 1 and batch_size >= 1 are required")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA timing was requested but CUDA is unavailable")

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    elapsed_ms: list[float] = []
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        synchronize()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(repeats):
            synchronize()
            start = time.perf_counter()
            fn()
            synchronize()
            elapsed_ms.append((time.perf_counter() - start) * 1000.0)

    values = sorted(elapsed_ms)
    mean_ms = statistics.fmean(values)
    result = {
        "mean_ms": mean_ms,
        "p50_ms": _percentile(values, 0.50),
        "p95_ms": _percentile(values, 0.95),
        "p99_ms": _percentile(values, 0.99),
        "batch_size": int(batch_size),
        "closed_loop_examples_per_second": batch_size * 1000.0 / mean_ms,
        "warmup_iterations": int(warmup),
        "measured_iterations": int(repeats),
        "device": str(device),
        "torch_version": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
        "measurement_scope": "warm_serial_in_process",
    }
    if device.type == "cuda":
        result["peak_allocated_gpu_bytes"] = torch.cuda.max_memory_allocated(device)
        result["device_name"] = torch.cuda.get_device_name(device)
    return result


class CompiledCandidateRanker(nn.Module):
    """Compile the method actually invoked by the recommender.

    Compiling only Module.forward does not accelerate an unrelated custom
    score_candidates method. This wrapper compiles score_candidates explicitly.
    Shape changes can trigger recompilation, so benchmark each serving bucket.
    """

    def __init__(self, ranker: nn.Module, mode: str = "default") -> None:
        super().__init__()
        if not hasattr(torch, "compile"):
            raise RuntimeError("This PyTorch build does not provide torch.compile")
        self.ranker = ranker.eval()
        self._compiled_candidates = torch.compile(ranker.score_candidates, mode=mode)

    def forward(self, history: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        return self.ranker(history, item_ids)

    def score_candidates(
        self, history: torch.Tensor, candidates: torch.Tensor
    ) -> torch.Tensor:
        return self._compiled_candidates(history, candidates)


def optimize_ranker(ranker: nn.Module, mode: str = "eager") -> nn.Module:
    """Return an independent inference variant for controlled comparisons.

    ``compile`` compiles candidate scoring and can still contain graph breaks
    (notably around recurrent operators). It is a benchmark option, not a
    promised acceleration. ``int8_cpu`` uses PyTorch's legacy dynamic Linear
    quantization for this small reference model; it leaves embeddings and GRU
    floating point. For a maintained production quantization path evaluate
    torchao or an appropriate backend, then remeasure ranking quality.
    """
    if mode not in {"eager", "compile", "int8_cpu"}:
        raise ValueError("mode must be eager, compile, or int8_cpu")
    variant = copy.deepcopy(ranker).eval()
    if mode == "eager":
        return variant
    if mode == "compile":
        return CompiledCandidateRanker(variant)
    variant = variant.cpu()
    if not hasattr(torch, "ao") or not hasattr(torch.ao, "quantization"):
        raise RuntimeError("Legacy dynamic CPU quantization is unavailable")
    return torch.ao.quantization.quantize_dynamic(
        variant, {nn.Linear}, dtype=torch.qint8, inplace=False
    )
