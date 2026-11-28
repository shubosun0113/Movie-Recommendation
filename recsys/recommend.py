"""Run offline recommendations from a saved checkpoint; no server required.

python -m recsys.recommend --history 50 172 1 --seen-items 99 --top-n 5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .models import PooledRanker, SequenceRanker, TwoTower
from .serving import ExactRetriever, Recommender

VARIANTS = (
    "selected", "popularity", "retrieval_only", "sequence_ranker",
    "student_without_distillation", "student_distilled",
)


class OfflineRecommender:
    """Load model state once and return unseen, original MovieLens item IDs."""

    def __init__(self, checkpoint: str | Path, variant: str = "selected"):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")
        self.state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = self.state
        self.n = state["num_items"]
        self.variant = state.get("validation_selected_variant", "retrieval_only") if variant == "selected" else variant
        if self.variant not in VARIANTS[1:]:
            raise ValueError(f"Unsupported saved variant: {self.variant}")
        self.mapping = {str(item): j + 1 for j, item in enumerate(state["item_ids"])}
        self.original = [None, *state["item_ids"]]
        self.popularity = torch.tensor(state["popularity"])
        model = TwoTower(self.n, *state["architecture"]["retrieval"])
        model.load_state_dict(state["retrieval"])
        self.index = ExactRetriever(model, self.n, state["model_version"])
        self.pipeline = None
        if self.variant == "sequence_ranker":
            ranker = SequenceRanker(self.n, *state["architecture"]["teacher"])
            ranker.load_state_dict(state["teacher"])
            self.pipeline = Recommender(self.index, ranker)
        elif self.variant in {"student_distilled", "student_without_distillation"}:
            ranker = PooledRanker(self.n, *state["architecture"]["student"])
            key = "student_plain" if self.variant == "student_without_distillation" else "student"
            ranker.load_state_dict(state[key])
            self.pipeline = Recommender(self.index, ranker)

    @torch.inference_mode()
    def recommend(self, history=(), seen_items=(), *, top_n=10, candidate_k=100):
        """History is ordered positive ratings; seen_items includes all past ratings."""
        if top_n < 1 or candidate_k < 1:
            raise ValueError("top_n and candidate_k must be positive")
        original_history = [str(item) for item in history]
        original_seen = [str(item) for item in seen_items]
        # Match training: one positive-history entry per recognized item.
        known = list(dict.fromkeys(self.mapping[x] for x in original_history if x in self.mapping))
        known_seen = [self.mapping[x] for x in original_seen if x in self.mapping]
        length = self.state["max_history"]
        prefix = known[-length:]
        h = torch.tensor([prefix + [0] * (length - len(prefix))], dtype=torch.long)
        seen = torch.zeros((1, self.n + 1), dtype=torch.bool)
        seen[:, 0] = True
        if known or known_seen:
            seen[0, known + known_seen] = True
        if not known or self.variant == "popularity":
            scores = self.popularity[None, :].masked_fill(seen, -torch.inf)
            vals, ids = scores.topk(min(top_n, self.n), dim=1)
            mode = "popularity_cold_start" if not known else "popularity"
        elif self.variant == "retrieval_only":
            ids, vals = self.index.retrieve(h, top_n, seen)
            mode = self.variant
        else:
            ids, vals = self.pipeline.recommend(h, max(candidate_k, top_n), top_n, seen)
            mode = self.variant
        items = [
            {"item_id": self.original[int(i)], "score": float(value)}
            for i, value in zip(ids[0], vals[0])
            if int(i) > 0 and bool(torch.isfinite(value))
        ]
        return {
            "model_version": self.state["model_version"],
            "mode": mode,
            "items": items,
            "ignored_unknown_ids": sorted(set(original_history + original_seen) - self.mapping.keys()),
            "score_meaning": "Relative model score or popularity count; not a calibrated click probability.",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/movielens_cpu/checkpoint.pt")
    parser.add_argument("--history", nargs="*", default=[], help="Positive-rated original item IDs in chronological order")
    parser.add_argument("--seen-items", nargs="*", default=[], help="All previously rated original item IDs, including low ratings")
    parser.add_argument("--variant", choices=VARIANTS, default="selected")
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--candidates", type=int, default=100)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.top_n, args.candidates, args.threads) < 1:
        parser.error("top-n, candidates, and threads must be positive")
    torch.set_num_threads(args.threads)
    recommender = OfflineRecommender(args.checkpoint, args.variant)
    output = recommender.recommend(args.history, args.seen_items, top_n=args.top_n, candidate_k=args.candidates)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
