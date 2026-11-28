"""Small neural recommenders with explicit training/serving interfaces.

Item IDs are contiguous integers in ``1..num_items``. ID 0 is padding.
Histories have shape ``[batch, length]`` and are padded on the right. These
models are original educational implementations, not ByteDance production code.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _check_history(history: Tensor) -> None:
    if history.ndim != 2 or history.shape[1] == 0:
        raise ValueError("history must have shape [batch, length] with length >= 1")


class TwoTower(nn.Module):
    """History-based query tower and independently cacheable item tower.

    The query uses the masked mean of historical item embeddings. A separate
    item MLP maps each item to the same space. Both outputs are L2-normalized,
    so their dot product is cosine similarity. Item representations depend only
    on the model and item ID: they may be computed offline and cached.

    All-padding histories produce a zero query. Their scores are tied, so a
    serving application should use its explicit cold-start/popularity policy.
    """

    def __init__(self, num_items: int, emb_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        if min(num_items, emb_dim, hidden_dim) < 1:
            raise ValueError("num_items, emb_dim and hidden_dim must be positive")
        self.num_items = num_items
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.item_embedding = nn.Embedding(num_items + 1, emb_dim, padding_idx=0)
        self.user_projection = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, emb_dim),
        )
        self.item_projection = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, emb_dim),
        )

    def encode_user(self, history: Tensor) -> Tensor:
        """Return normalized queries ``[B, emb_dim]`` from histories ``[B,L]``."""
        _check_history(history)
        valid = history.ne(0)
        embedded = self.item_embedding(history)
        lengths = valid.sum(dim=1, keepdim=True)
        pooled = (embedded * valid.unsqueeze(-1)).sum(dim=1)
        pooled = pooled / lengths.clamp_min(1).to(embedded.dtype)
        query = F.normalize(self.user_projection(pooled), dim=-1, eps=1e-6)
        return query * lengths.gt(0).to(query.dtype)

    def encode_items(self, item_ids: Tensor) -> Tensor:
        """Return normalized item vectors; preserve leading ID dimensions."""
        embedded = self.item_embedding(item_ids)
        return F.normalize(self.item_projection(embedded), dim=-1, eps=1e-6)

    def forward(self, history: Tensor, item_ids: Tensor) -> Tensor:
        """Return paired relevance scores ``[B]`` for target IDs ``[B]``."""
        if item_ids.ndim != 1 or item_ids.shape[0] != history.shape[0]:
            raise ValueError("item_ids must have shape [batch]")
        return (self.encode_user(history) * self.encode_items(item_ids)).sum(dim=-1)


def contrastive_loss(
    model: TwoTower,
    history: Tensor,
    positives: Tensor,
    temperature: float = 0.1,
) -> Tensor:
    """Multi-positive in-batch retrieval loss with prefix-item masking.

    Each row's observed next item is its positive. Batch items with the same
    ID are all positive columns, avoiding false negatives from duplicate IDs.
    A different candidate already present in that user's history is excluded
    from the denominator. Thus this loss models positive-vs-unobserved ranking;
    it does not turn unobserved items into confirmed negative preferences.

    For row b, the loss is
        logsumexp(allowed logits) - logsumexp(positive logits).

    A row without a usable negative contributes zero. The candidate distribution
    is the batch's positive-item distribution; this is an in-batch objective,
    not an unbiased estimate of a full-catalog softmax. No cross-rank gathering
    is performed here. Prefix masking allocates O(B^2 L) temporary booleans, so
    use bounded batches or replace it with indexed membership at larger scale.
    """
    _check_history(history)
    if positives.ndim != 1 or positives.shape[0] != history.shape[0]:
        raise ValueError("positives must have shape [batch]")
    if positives.shape[0] == 0:
        raise ValueError("the batch must not be empty")
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    queries = model.encode_user(history)
    items = model.encode_items(positives)
    # Accumulate logsumexp in FP32 even when towers run under mixed precision.
    logits = (queries @ items.T).float() / temperature
    positive_mask = positives[:, None].eq(positives[None, :])
    prefix_contains = history[:, :, None].eq(positives[None, None, :]).any(dim=1)
    allowed = ~prefix_contains | positive_mask
    log_denominator = torch.logsumexp(logits.masked_fill(~allowed, -torch.inf), dim=1)
    log_numerator = torch.logsumexp(
        logits.masked_fill(~positive_mask, -torch.inf), dim=1
    )
    return (log_denominator - log_numerator).mean()


# Explicit alias makes the loss easy to find in a training script or notebook.
retrieval_contrastive_loss = contrastive_loss


class SequenceRanker(nn.Module):
    """GRU history encoder plus candidate-conditioned relevance scorer.

    A GRU reads the valid history in temporal order. The query is a projection
    of its last valid output; trailing padding cannot influence that output.
    Candidate interactions are ``[q, v, q*v, abs(q-v)]``. The final scalar is an
    uncalibrated relevance logit. Training with sampled unobserved negatives
    does not make its sigmoid a calibrated production click probability.

    ``score_candidates`` reuses one query per request and scores candidates
    in a vectorized batch, avoiding redundant sequence encoding.
    """

    def __init__(self, num_items: int, emb_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        if min(num_items, emb_dim, hidden_dim) < 1:
            raise ValueError("num_items, emb_dim and hidden_dim must be positive")
        self.num_items = num_items
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.item_embedding = nn.Embedding(num_items + 1, emb_dim, padding_idx=0)
        self.history_encoder = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.query_projection = nn.Linear(hidden_dim, emb_dim)
        self.scorer = nn.Sequential(
            nn.Linear(4 * emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def encode_user(self, history: Tensor) -> Tensor:
        """Encode each right-padded sequence once, returning queries ``[B,D]``."""
        _check_history(history)
        lengths = history.ne(0).sum(dim=1)
        output, _ = self.history_encoder(self.item_embedding(history))
        last_index = (lengths - 1).clamp_min(0)
        last = output[torch.arange(history.shape[0], device=history.device), last_index]
        query = self.query_projection(last)
        return query * lengths.gt(0).unsqueeze(-1).to(query.dtype)

    def _score_pairs(self, query: Tensor, item_vectors: Tensor) -> Tensor:
        interactions = torch.cat(
            [query, item_vectors, query * item_vectors, (query - item_vectors).abs()],
            dim=-1,
        )
        return self.scorer(interactions).squeeze(-1)

    def encode_items(self, item_ids: Tensor) -> Tensor:
        """Return candidate vectors, preserving the leading ID dimensions."""
        return self.item_embedding(item_ids)

    def forward(self, history: Tensor, item_ids: Tensor) -> Tensor:
        """Return paired relevance logits ``[B]`` for candidate IDs ``[B]``."""
        if item_ids.ndim != 1 or item_ids.shape[0] != history.shape[0]:
            raise ValueError("item_ids must have shape [batch]")
        return self._score_pairs(self.encode_user(history), self.encode_items(item_ids))

    def score_candidates(self, history: Tensor, candidates: Tensor) -> Tensor:
        """Return logits ``[B,K]``, encoding each user's history only once.

        Candidates must have shape ``[B,K]``. The caller must exclude padding,
        ineligible items, and previously consumed items according to its task.
        """
        if candidates.ndim != 2 or candidates.shape[0] != history.shape[0]:
            raise ValueError("candidates must have shape [batch, candidate_count]")
        query = self.encode_user(history).unsqueeze(1).expand(-1, candidates.shape[1], -1)
        return self._score_pairs(query, self.encode_items(candidates))


class PooledRanker(nn.Module):
    """Compact student ranker suitable for listwise knowledge distillation.

    This ranker uses a masked mean in place of a GRU. It can learn from the
    teacher's candidate-score distributions but does not represent sequence
    order. Changing ``emb_dim`` and ``hidden_dim`` controls its capacity.
    """

    def __init__(self, num_items: int, emb_dim: int = 16, hidden_dim: int = 32):
        super().__init__()
        if min(num_items, emb_dim, hidden_dim) < 1:
            raise ValueError("num_items, emb_dim and hidden_dim must be positive")
        self.num_items = num_items
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.item_embedding = nn.Embedding(num_items + 1, emb_dim, padding_idx=0)
        self.query_projection = nn.Linear(emb_dim, emb_dim)
        self.scorer = nn.Sequential(
            nn.Linear(4 * emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def encode_user(self, history: Tensor) -> Tensor:
        """Return queries ``[B,D]``; ignore trailing padding in mean pooling."""
        _check_history(history)
        valid = history.ne(0)
        embeddings = self.item_embedding(history)
        lengths = valid.sum(dim=1, keepdim=True)
        pooled = (embeddings * valid.unsqueeze(-1)).sum(dim=1)
        pooled = pooled / lengths.clamp_min(1).to(embeddings.dtype)
        query = self.query_projection(pooled)
        return query * lengths.gt(0).to(query.dtype)

    def encode_items(self, item_ids: Tensor) -> Tensor:
        """Return candidate vectors, preserving the leading ID dimensions."""
        return self.item_embedding(item_ids)

    def _score_pairs(self, query: Tensor, item_vectors: Tensor) -> Tensor:
        interactions = torch.cat(
            [query, item_vectors, query * item_vectors, (query - item_vectors).abs()],
            dim=-1,
        )
        return self.scorer(interactions).squeeze(-1)

    def forward(self, history: Tensor, item_ids: Tensor) -> Tensor:
        """Return paired relevance logits ``[B]`` for candidate IDs ``[B]``."""
        if item_ids.ndim != 1 or item_ids.shape[0] != history.shape[0]:
            raise ValueError("item_ids must have shape [batch]")
        return self._score_pairs(self.encode_user(history), self.encode_items(item_ids))

    def score_candidates(self, history: Tensor, candidates: Tensor) -> Tensor:
        """Return logits ``[B,K]`` while computing each query once."""
        if candidates.ndim != 2 or candidates.shape[0] != history.shape[0]:
            raise ValueError("candidates must have shape [batch, candidate_count]")
        query = self.encode_user(history).unsqueeze(1).expand(-1, candidates.shape[1], -1)
        return self._score_pairs(query, self.encode_items(candidates))
