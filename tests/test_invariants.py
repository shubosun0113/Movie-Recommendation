"""Scientific/inference invariants that catch leakage and masking regressions."""
import unittest
from collections import defaultdict
import numpy as np
import torch
from recsys.data import build_examples, synthetic_events, batch_tensors
from recsys.models import TwoTower, SequenceRanker, contrastive_loss
from recsys.serving import ExactRetriever, Recommender


class Invariants(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        torch.set_num_threads(2)

    def test_padding_and_vectorization(self):
        model=SequenceRanker(10).eval()
        h=torch.tensor([[1,2,0],[3,0,0],[0,0,0]])
        items=torch.tensor([[4,5],[6,7],[8,9]])
        with torch.inference_mode():
            torch.testing.assert_close(model.score_candidates(h,items),
                torch.stack([model(h,items[:,j]) for j in range(items.shape[1])],1))
            torch.testing.assert_close(model.encode_user(h),
                model.encode_user(torch.nn.functional.pad(h,(0,3))))
            self.assertEqual(float(model.encode_user(h)[2].abs().sum()),0.)

    def test_seen_filter_and_exhaustion(self):
        model=TwoTower(8).eval(); ranker=SequenceRanker(8).eval()
        retriever=ExactRetriever(model,8,"v1")
        h=torch.tensor([[1,2,0],[3,0,0]])
        seen=torch.zeros((2,9),dtype=torch.bool);seen[0,7]=True;seen[1,:]=True
        ids,scores=Recommender(retriever,ranker).recommend(h,8,8,seen)
        self.assertFalse(any(i in ids[0].tolist() for i in [1,2,7]))
        self.assertTrue(bool((ids[1]==0).all()))
        self.assertTrue(bool(torch.isneginf(scores[1]).all()))
        with self.assertRaises(ValueError): retriever.retrieve(h,3,expected_version="old")

    def test_duplicate_positives_have_finite_gradients(self):
        model=TwoTower(8)
        loss=contrastive_loss(model,torch.tensor([[1,0],[2,0],[3,0]]),torch.tensor([4,4,5]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()))

    def test_split_and_history_exclusion(self):
        events=synthetic_events(seed=4)
        events=[(u,i,1.0 if n%7==0 else r,t) for n,(u,i,r,t) in enumerate(events)]
        b=build_examples(events)
        by_user=defaultdict(list); target_lookup=defaultdict(list)
        for u,i,r,t in events:
            by_user[u].append((i,r,t))
            if r>=4: target_lookup[(i,t)].append(u)
        mapping={item:j+1 for j,item in enumerate(b.item_ids)}
        self.assertLessEqual(int(b.train.timestamps.max()),b.metadata['train_cutoff_unix'])
        self.assertGreater(int(b.validation.timestamps.min()),b.metadata['train_cutoff_unix'])
        self.assertGreater(int(b.test.timestamps.min()),b.metadata['validation_cutoff_unix'])
        for examples in [b.train,b.validation,b.test]:
            for h,target,seen,t in zip(examples.history,examples.target,examples.seen,examples.timestamps):
                self.assertNotIn(int(target),seen)
                self.assertTrue(set(int(x) for x in h if x).issubset(seen))
                users=target_lookup[(b.item_ids[int(target)-1],int(t))]
                if len(users)==1:
                    expected={mapping[i] for i,r,old_t in by_user[users[0]] if old_t<t and i in mapping}
                    self.assertEqual(set(seen),expected)


if __name__=='__main__':unittest.main()
