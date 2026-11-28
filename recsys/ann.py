"""Optional CPU Faiss HNSW retrieval with an exact-search comparison metric.

HNSW is approximate. The existing ExactRetriever remains the quality baseline.
This reference can transfer queries from a CUDA model to its CPU index, but
such transfers must be included in an end-to-end performance measurement.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from .serving import ExactRetriever, _model_device


class FaissHNSWRetriever:
    """Build a CPU HNSW index from a versioned ExactRetriever's item cache.

    The underlying index uses inner product on the same normalized item vectors
    as exact retrieval. It does not use IndexFlatIP. Search overfetches, removes
    already-seen items, and doubles the search result count until enough eligible
    candidates are found or the whole catalogue has been requested.

    The effective efSearch is max(configured ef_search, requested result count).
    This reference mutates that search parameter temporarily and is intended for
    serial benchmarking. A concurrent service should use per-query search
    parameters supported by its Faiss version, or synchronize this operation.

    Rebuild the exact cache first after a model update, then rebuild this index.
    Query weights, item vectors, and the item-ID map form one deployment version.
    """

    def __init__(
        self,
        exact_retriever: ExactRetriever,
        *,
        m: int = 32,
        ef_construction: int = 64,
        ef_search: int = 64,
        overfetch_factor: float = 2.0,
    ) -> None:
        try:
            import faiss
        except ImportError as exc:
            raise ImportError(
                "Faiss HNSW is optional. Install the CPU dependency with "
                "'python -m pip install faiss-cpu' to enable this retriever."
            ) from exc
        if min(m, ef_construction, ef_search) < 1:
            raise ValueError("m, ef_construction, and ef_search must be positive")
        if not math.isfinite(overfetch_factor) or overfetch_factor < 1:
            raise ValueError("overfetch_factor must be finite and >= 1")
        self._faiss = faiss
        self.exact_retriever = exact_retriever
        self.m = int(m)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.overfetch_factor = float(overfetch_factor)
        self.last_search_stats: dict[str, Any] = {}
        self.rebuild_index()

    def rebuild_index(self, exact_retriever: ExactRetriever | None = None) -> None:
        """Index the current exact cache, optionally replacing its source."""
        if exact_retriever is not None:
            self.exact_retriever = exact_retriever
        source = self.exact_retriever
        self.model = source.model
        self.num_items = source.num_items
        self.model_version = source.model_version
        # Keep the same device marker used by Recommender. Faiss holds its own
        # CPU float32 copy, while query and ranking models may live on a GPU.
        self.item_vectors = source.item_vectors
        self._source_data_pointer = source.item_vectors.data_ptr()
        vectors = np.ascontiguousarray(
            source.item_vectors.detach().float().cpu().numpy(), dtype=np.float32
        )
        if vectors.ndim != 2 or vectors.shape[0] != self.num_items:
            raise ValueError("Exact item cache has an invalid shape")
        self.index = self._faiss.IndexHNSWFlat(
            vectors.shape[1], self.m, self._faiss.METRIC_INNER_PRODUCT
        )
        self.index.hnsw.efConstruction = self.ef_construction
        self.index.hnsw.efSearch = self.ef_search
        self.index.add(vectors)
        self.last_search_stats = {}

    @torch.inference_mode()
    def retrieve(
        self,
        history: torch.Tensor,
        k: int,
        seen_mask: torch.Tensor | None = None,
        expected_version: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return IDs/scores [B,min(k,N)] with the exact retriever's mask rules.

        Only genuinely exhausted candidate slots receive ID 0 / score -inf.
        Seen masks must contain pre-query information, never future events.
        Faiss's internal -1 missing-neighbor sentinel is never exposed as an ID.
        """
        if k < 1:
            raise ValueError("k must be positive")
        if history.ndim != 2 or history.shape[1] < 1:
            raise ValueError("history must have shape [batch, length >= 1]")
        source = self.exact_retriever
        if (
            source.model_version != self.model_version
            or source.item_vectors.data_ptr() != self._source_data_pointer
        ):
            raise ValueError("Exact cache changed: rebuild the HNSW index")
        if expected_version is not None and expected_version != self.model_version:
            raise ValueError("Requested version differs from the HNSW index version")
        device = self.item_vectors.device
        if _model_device(self.model) != device:
            raise ValueError("Model device changed: rebuild both item indexes")
        history = history.to(device=device, dtype=torch.long)
        if torch.any(history < 0) or torch.any(history > self.num_items):
            raise ValueError("history contains an out-of-catalog item ID")
        batch_size = history.shape[0]
        output_width = min(int(k), self.num_items)
        blocked = [set(int(x) for x in row if x > 0) for row in history.cpu().tolist()]
        if seen_mask is not None:
            if seen_mask.shape != (batch_size, self.num_items + 1):
                raise ValueError("seen_mask must have shape [batch, num_items + 1]")
            mask = seen_mask.detach().to(device="cpu", dtype=torch.bool).numpy()
            for b in range(batch_size):
                blocked[b].update(int(x) for x in np.flatnonzero(mask[b]) if x > 0)

        target_counts = np.asarray(
            [min(output_width, self.num_items - len(ids)) for ids in blocked],
            dtype=np.int64,
        )
        result_ids = np.zeros((batch_size, output_width), dtype=np.int64)
        result_scores = np.full((batch_size, output_width), -np.inf, dtype=np.float32)
        pending = np.flatnonzero(target_counts > 0)
        probe = min(self.num_items, max(output_width, math.ceil(output_width * self.overfetch_factor)))
        search_calls = 0
        max_requested = 0

        self.model.eval()
        queries = F.normalize(self.model.encode_user(history), p=2, dim=-1)
        queries_np = np.ascontiguousarray(queries.float().cpu().numpy(), dtype=np.float32)
        try:
            while len(pending):
                self.index.hnsw.efSearch = max(self.ef_search, probe)
                distances, zero_based = self.index.search(queries_np[pending], probe)
                search_calls += 1
                max_requested = max(max_requested, probe)
                unresolved = []
                for local, b in enumerate(pending):
                    accepted_ids = []
                    accepted_scores = []
                    deduplicated = set()
                    for candidate, score in zip(zero_based[local], distances[local]):
                        item_id = int(candidate) + 1
                        if candidate < 0 or item_id in blocked[b] or item_id in deduplicated:
                            continue
                        deduplicated.add(item_id)
                        accepted_ids.append(item_id)
                        accepted_scores.append(float(score))
                        if len(accepted_ids) == target_counts[b]:
                            break
                    count = len(accepted_ids)
                    result_ids[b, :] = 0
                    result_scores[b, :] = -np.inf
                    result_ids[b, :count] = accepted_ids
                    result_scores[b, :count] = accepted_scores
                    if count < target_counts[b]:
                        unresolved.append(int(b))
                if unresolved and probe == self.num_items:
                    raise RuntimeError(
                        "HNSW returned too few eligible candidates after a full-catalogue "
                        "search. Inspect index integrity; no exact-search fallback was hidden."
                    )
                pending = np.asarray(unresolved, dtype=np.int64)
                probe = min(self.num_items, max(probe + 1, probe * 2))
        finally:
            self.index.hnsw.efSearch = self.ef_search
        self.last_search_stats = {
            "search_calls": search_calls,
            "maximum_requested_neighbors": max_requested,
            "configured_ef_search": self.ef_search,
            "effective_max_ef_search": max(self.ef_search, max_requested),
            "returned_eligible_per_query": target_counts.tolist(),
            "index_kind": "HNSW_inner_product",
            "model_version": self.model_version,
        }
        return (
            torch.from_numpy(result_ids).to(device=device),
            torch.from_numpy(result_scores).to(device=device),
        )


def ann_topk_overlap(
    exact_ids: torch.Tensor,
    ann_ids: torch.Tensor,
    k: int | None = None,
) -> dict[str, Any]:
    """Compare ANN neighbors with exact neighbors, excluding padding IDs.

    This measures index approximation, not relevance to held-out user choices.
    Each query divides overlap by its number of valid exact top-k IDs, so an
    exhausted catalogue with fewer than k eligible items is handled correctly.
    Rows with no eligible exact items are omitted from the mean and counted.
    If every row is empty, mean_overlap is None rather than a fictitious score.
    """
    if exact_ids.ndim != 2 or ann_ids.ndim != 2:
        raise ValueError("IDs must have shape [batch, candidate_count]")
    if exact_ids.shape[0] != ann_ids.shape[0]:
        raise ValueError("Exact and ANN results must have the same query count")
    if k is not None and k < 1:
        raise ValueError("k must be positive")
    if k is None:
        k = exact_ids.shape[1]
    exact_rows = exact_ids[:, :k].detach().cpu().tolist()
    ann_rows = ann_ids[:, :k].detach().cpu().tolist()
    fractions: list[float] = []
    denominators: list[int] = []
    empty = 0
    for exact_row, ann_row in zip(exact_rows, ann_rows):
        exact_set = {int(x) for x in exact_row if x > 0}
        ann_set = {int(x) for x in ann_row if x > 0}
        if not exact_set:
            empty += 1
            continue
        denominators.append(len(exact_set))
        fractions.append(len(exact_set.intersection(ann_set)) / len(exact_set))
    return {
        "mean_overlap": float(np.mean(fractions)) if fractions else None,
        "evaluated_queries": len(fractions),
        "empty_exact_queries": empty,
        "per_query_overlap": fractions,
        "per_query_denominator": denominators,
        "k": int(k),
        "metric_scope": "ANN_vs_exact_neighbors_not_relevance_recall",
    }
