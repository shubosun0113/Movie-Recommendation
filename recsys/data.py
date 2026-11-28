"""Chronological recommendation examples, with strict past-only histories.

MovieLens ratings >= 4 are positive events. Their timestamps describe rating
events, not verified viewing order. Validation/test replay updates histories
after observations while keeping model parameters frozen. The experiment uses
the catalog observed in the training period; cold item targets are counted and
excluded explicitly. No user demographic attributes are used.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import csv
import numpy as np


@dataclass
class Examples:
    history: np.ndarray
    target: np.ndarray
    seen: list[list[int]]
    timestamps: np.ndarray

    def __len__(self):
        return len(self.target)

    def subset(self, indices):
        ix = np.asarray(indices, dtype=np.int64)
        return Examples(self.history[ix], self.target[ix],
                        [self.seen[int(i)] for i in ix], self.timestamps[ix])


@dataclass
class DataBundle:
    train: Examples
    validation: Examples
    test: Examples
    num_items: int
    item_ids: list[str]
    popularity: np.ndarray
    metadata: dict


def load_events(path: str | Path):
    """Read MovieLens u.data or ratings.csv with userId/movieId/rating/timestamp.

    Also accepts CSV column names user_id,item_id,rating,timestamp.
    Returns tuples (user string, item string, rating float, timestamp int).
    """
    path = Path(path)
    if path.is_dir():
        path = path / ("u.data" if (path / "u.data").exists() else "ratings.csv")
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        if path.name == "u.data":
            for line in handle:
                u, i, r, t = line.strip().split()
                rows.append((u, i, float(r), int(t)))
        else:
            for row in csv.DictReader(handle):
                u = row.get("user_id", row.get("userId"))
                i = row.get("item_id", row.get("movieId"))
                if u is None or i is None:
                    raise ValueError("Expected user_id/item_id or userId/movieId columns")
                rows.append((u, i, float(row["rating"]), int(row["timestamp"])))
    if len(rows) < 20:
        raise ValueError("At least 20 events are required for a time split")
    return rows


def synthetic_events(seed=7, users=100, items=300, events_per_user=35):
    """Small synthetic preference stream; useful only for software smoke tests."""
    rng = np.random.default_rng(seed)
    rows = []
    groups = 10
    for u in range(users):
        preferred = int(rng.integers(groups))
        available = set(range(items))
        time = int(rng.integers(100))
        for _ in range(min(events_per_user, items)):
            candidates = np.array(sorted(available))
            weights = np.where(candidates % groups == preferred, 7.0, 1.0)
            item = int(rng.choice(candidates, p=weights / weights.sum()))
            available.remove(item)
            time += int(rng.integers(10, 30))
            rows.append((str(u), str(item), 5.0, time))
    return rows


def build_examples(events, max_history=20, train_fraction=.8,
                   validation_fraction=.1, positive_threshold=4.0):
    if not 0 < train_fraction < train_fraction + validation_fraction < 1:
        raise ValueError("Invalid split fractions")
    if max_history < 1:
        raise ValueError("max_history must be positive")
    times = np.array([e[3] for e in events], dtype=np.int64)
    cut_train, cut_val = [int(x) for x in np.quantile(
        times, [train_fraction, train_fraction + validation_fraction])]
    # A catalog is established at training cutoff. This is a warm-catalog
    # experiment, not an item-release-time simulator. Future metadata is unused.
    original_ids = sorted({e[1] for e in events if e[3] <= cut_train})
    mapping = {item: idx + 1 for idx, item in enumerate(original_ids)}
    num_items = len(mapping)
    popularity = np.zeros(num_items + 1, dtype=np.float32)
    histories = defaultdict(list)
    seen_sets = defaultdict(set)
    positive_seen_sets = defaultdict(set)
    collected = {key: [] for key in ("train", "validation", "test")}
    skipped = {key: {"cold_item": 0, "no_past_positive": 0,
                     "repeat_positive": 0, "no_eligible_negative": 0}
               for key in collected}
    ordered = sorted(events, key=lambda e: (e[3], e[0], e[1]))
    num_positive_events = sum(e[2] >= positive_threshold for e in events)
    # All events with the same timestamp are queried before any are appended.
    # This prevents equal-time targets leaking into one another's histories.
    # Prior tied groups still use deterministic item order in the GRU input.
    p = 0
    while p < len(ordered):
        q = p + 1
        t = ordered[p][3]
        while q < len(ordered) and ordered[q][3] == t:
            q += 1
        split = "train" if t <= cut_train else "validation" if t <= cut_val else "test"
        for u, original_item, rating, _ in ordered[p:q]:
            if rating < positive_threshold:
                continue
            item = mapping.get(original_item)
            if item is None:
                skipped[split]["cold_item"] += 1
                continue
            if split == "train":
                popularity[item] += 1
            past = histories[u]
            if not past:
                skipped[split]["no_past_positive"] += 1
                continue
            if item in seen_sets[u]:
                skipped[split]["repeat_positive"] += 1
                continue
            if len(seen_sets[u]) >= num_items - 1:
                skipped[split]["no_eligible_negative"] += 1
                continue
            h = past[-max_history:]
            history = h + [0] * (max_history - len(h))
            collected[split].append((history, item, sorted(seen_sets[u]), t))
        for u, original_item, rating, _ in ordered[p:q]:
            item = mapping.get(original_item)
            if item is not None:
                seen_sets[u].add(item)
                if rating >= positive_threshold and item not in positive_seen_sets[u]:
                    histories[u].append(item)
                    positive_seen_sets[u].add(item)
        p = q

    def pack(rows):
        if not rows:
            return Examples(np.empty((0, max_history), dtype=np.int64),
                            np.empty(0, dtype=np.int64), [],
                            np.empty(0, dtype=np.int64))
        return Examples(np.array([r[0] for r in rows], dtype=np.int64),
                        np.array([r[1] for r in rows], dtype=np.int64),
                        [r[2] for r in rows],
                        np.array([r[3] for r in rows], dtype=np.int64))

    bundle = DataBundle(pack(collected["train"]), pack(collected["validation"]),
                        pack(collected["test"]), num_items, original_ids,
                        popularity,
                        {"raw_events": len(events), "positive_events": num_positive_events,
                         "unique_users": len({e[0] for e in events}),
                         "warm_catalog_items": num_items,
                         "train_cutoff_unix": cut_train,
                         "validation_cutoff_unix": cut_val,
                         "positive_threshold": positive_threshold,
                         "max_history": max_history,
                         "skipped": skipped,
                         "history_policy": "Strictly earlier timestamps; rolling observed histories; frozen model at evaluation",
                         "seen_policy": "Exclude all previously rated items, at every rating level; neural history contains only positive ratings",
                         "timestamp_ties": "Equal-time events are never used to predict one another; deterministic item order represents prior tied groups",
                         "catalog_policy": "Items observed in training period, including low ratings; no metadata model for cold items"})
    if min(len(bundle.train), len(bundle.validation), len(bundle.test)) == 0:
        raise ValueError("A split has no usable examples; provide more events")
    bundle.metadata["examples"] = {k: len(getattr(bundle, k)) for k in collected}
    return bundle


def batch_tensors(examples, indices, num_items, device):
    import torch
    ix = np.asarray(indices, dtype=np.int64)
    history = torch.as_tensor(examples.history[ix], dtype=torch.long, device=device)
    target = torch.as_tensor(examples.target[ix], dtype=torch.long, device=device)
    seen = torch.zeros((len(ix), num_items + 1), dtype=torch.bool, device=device)
    seen[:, 0] = True
    row_idx, item_idx = [], []
    for row, idx in enumerate(ix):
        items = examples.seen[int(idx)]
        row_idx.extend([row] * len(items))
        item_idx.extend(items)
    if row_idx:
        seen[torch.tensor(row_idx, device=device), torch.tensor(item_idx, device=device)] = True
    return history, target, seen
