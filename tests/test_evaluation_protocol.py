"""Small, deterministic checks of the recommendation evaluation protocol."""

import unittest

import numpy as np
import torch

from recsys.data import Examples, build_examples
from recsys.evaluation import evaluate, metric_sums
from recsys.training import _sample_candidates


class EvaluationProtocol(unittest.TestCase):
    def test_exact_metrics_keep_unretrieved_targets_as_misses(self):
        # Relevant targets appear at ranks 1 and 3; the third is never retrieved.
        candidates = torch.tensor([[3, 1, 2], [1, 2, 4], [1, 2, 3]])
        targets = torch.tensor([3, 4, 6])
        hits, discounted_hits = metric_sums(candidates, targets, k=3)
        self.assertEqual(hits, 2.0)
        self.assertAlmostEqual(discounted_hits, 1.0 + 0.5)

        class FixedRetriever:
            def retrieve(self, history, k, seen_mask):
                return candidates.clone(), torch.ones_like(candidates).float()

        class ReverseRanker(torch.nn.Module):
            def score_candidates(self, history, item_ids):
                self.received_candidates = item_ids.clone()
                return torch.tensor([0.0, 1.0, 2.0]).expand_as(item_ids)

        ranker = ReverseRanker()
        examples = Examples(
            history=np.zeros((3, 1), dtype=np.int64),
            target=targets.numpy(),
            seen=[[], [], []],
            timestamps=np.array([1, 2, 3]),
        )
        result = evaluate(
            examples,
            num_items=6,
            popularity=np.arange(7, dtype=np.float32),
            retriever=FixedRetriever(),
            rankers={"reverse": ranker},
            candidate_k=3,
            top_n=3,
            batch_size=3,
        )
        self.assertEqual(result["queries"], 3)
        self.assertAlmostEqual(result["retrieval_hit_rate_at_k"], 2.0 / 3.0)
        torch.testing.assert_close(ranker.received_candidates, candidates)
        self.assertNotIn(6, ranker.received_candidates[2].tolist())
        for name in ("retrieval_only", "reverse"):
            self.assertAlmostEqual(result["metrics"][name]["hit_rate_at_3"], 2.0 / 3.0)
            self.assertAlmostEqual(result["metrics"][name]["ndcg_at_3"], 0.5)

    def test_tied_timestamps_exclude_peers_and_low_ratings_stay_masked(self):
        # Low-rated catalog events make every later target a warm item.
        events = [("catalog", item, 1.0, 0) for item in "abcdefghijkl"]
        events += [
            ("u", "a", 5.0, 1),
            ("u", "b", 1.0, 2),
            ("u", "d", 5.0, 3),
            ("u", "c", 5.0, 3),
            ("u", "e", 5.0, 4),
            ("u", "f", 5.0, 8),
            ("u", "g", 5.0, 10),
            ("v", "a", 5.0, 1),
            ("v", "b", 5.0, 2),
            ("v", "c", 5.0, 4),
            ("v", "d", 5.0, 6),
            ("v", "e", 5.0, 7),
            ("v", "f", 5.0, 9),
        ]
        bundle = build_examples(events, max_history=2)
        reversed_bundle = build_examples(list(reversed(events)), max_history=2)
        mapping = {item: index + 1 for index, item in enumerate(bundle.item_ids)}
        self.assertEqual(bundle.metadata["train_cutoff_unix"], 4)
        self.assertEqual(bundle.metadata["validation_cutoff_unix"], 7)

        for split in ("train", "validation", "test"):
            actual = getattr(bundle, split)
            reordered = getattr(reversed_bundle, split)
            np.testing.assert_array_equal(actual.history, reordered.history)
            np.testing.assert_array_equal(actual.target, reordered.target)
            np.testing.assert_array_equal(actual.timestamps, reordered.timestamps)
            self.assertEqual(actual.seen, reordered.seen)

        def row(split, original_item, timestamp):
            examples = getattr(bundle, split)
            indices = np.flatnonzero(
                (examples.target == mapping[original_item])
                & (examples.timestamps == timestamp)
            )
            self.assertEqual(len(indices), 1)
            index = int(indices[0])
            return examples.history[index].tolist(), set(examples.seen[index])

        for item in ("c", "d"):
            history, seen = row("train", item, 3)
            self.assertEqual(history, [mapping["a"], 0])
            self.assertEqual(seen, {mapping["a"], mapping["b"]})

        history, seen = row("train", "e", 4)
        self.assertEqual(history, [mapping["c"], mapping["d"]])
        self.assertEqual(seen, {mapping[item] for item in "abcd"})
        self.assertNotIn(mapping["b"], history)
        self.assertNotIn(mapping["f"], seen)
        self.assertNotIn(mapping["g"], seen)

        history, seen = row("test", "f", 8)
        self.assertEqual(history, [mapping["d"], mapping["e"]])
        self.assertEqual(seen, {mapping[item] for item in "abcde"})

    def test_hard_and_uniform_negatives_are_unique_and_prefix_safe(self):
        history = torch.tensor([[1, 0], [4, 0]])
        targets = torch.tensor([3, 7])
        seen = torch.zeros((2, 9), dtype=torch.bool)
        seen[:, 0] = True
        seen[0, [1, 2]] = True
        seen[1, [4, 5, 6]] = True

        class IncreasingScores:
            def encode_user(self, inputs):
                return torch.ones((len(inputs), 1))

        candidates = _sample_candidates(
            history,
            targets,
            seen,
            negatives=8,
            generator=torch.Generator().manual_seed(11),
            retriever_model=IncreasingScores(),
            retrieval_keys=torch.arange(1, 9, dtype=torch.float32).unsqueeze(1),
        )
        # The second row has only four eligible negatives, capping this batch.
        self.assertEqual(tuple(candidates.shape), (2, 5))
        torch.testing.assert_close(candidates[:, 0], targets)
        self.assertEqual(candidates[0, 1:3].tolist(), [8, 7])
        self.assertEqual(candidates[1, 1:3].tolist(), [8, 3])
        for index, target in enumerate(targets.tolist()):
            negatives = candidates[index, 1:].tolist()
            self.assertEqual(len(negatives), len(set(negatives)))
            self.assertNotIn(target, negatives)
            self.assertTrue(all(1 <= item <= 8 for item in negatives))
            self.assertFalse(bool(seen[index, negatives].any()))


if __name__ == "__main__":
    unittest.main()
