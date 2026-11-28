"""Checkpoint inference must preserve exclusion rules and fallback behavior."""
from pathlib import Path
import unittest

import torch

from recsys.recommend import OfflineRecommender


class OfflineDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.checkpoint = Path(__file__).resolve().parents[1] / "runs/movielens_cpu/checkpoint.pt"
        cls.model = OfflineRecommender(cls.checkpoint)

    def test_selected_model_and_exclusions(self):
        result = self.model.recommend(["50", "172", "1"], ["99"], top_n=5)
        self.assertEqual(result["mode"], "retrieval_only")
        self.assertEqual(len(result["items"]), 5)
        self.assertTrue(all(str(x["item_id"]) not in {"50", "172", "1", "99"} for x in result["items"]))

    def test_cold_history_and_exhaustion(self):
        result = self.model.recommend(["not-a-movie"], ["50"], top_n=5)
        self.assertEqual(result["mode"], "popularity_cold_start")
        self.assertIn("not-a-movie", result["ignored_unknown_ids"])
        self.assertNotIn("50", [str(x["item_id"]) for x in result["items"]])
        exhausted = self.model.recommend([], self.model.mapping.keys())
        self.assertEqual(exhausted["items"], [])

    def test_reranker_variants_and_invalid_inputs(self):
        for variant in ("sequence_ranker", "student_without_distillation", "student_distilled"):
            model = OfflineRecommender(self.checkpoint, variant)
            result = model.recommend(["50", "172"], ["99"], top_n=3, candidate_k=10)
            self.assertEqual(result["mode"], variant)
            self.assertEqual(len(result["items"]), 3)
            self.assertTrue(all(str(x["item_id"]) not in {"50", "172", "99"} for x in result["items"]))
        with self.assertRaises(ValueError):
            self.model.recommend(top_n=0)
        with self.assertRaises(ValueError):
            OfflineRecommender(self.checkpoint, "unrecognized")


if __name__ == "__main__":
    unittest.main()
