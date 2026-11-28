"""Capture a CPU or CUDA operator profile on synthetic inference inputs.

This isolates model operation costs; it is not a recommendation-quality test.
python -m recsys.profile --checkpoint runs/movielens_cpu/checkpoint.pt --out runs/profile.txt
"""
from pathlib import Path
import argparse
import torch
from .models import TwoTower,PooledRanker
from .serving import ExactRetriever,Recommender


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--out",default="runs/profile.txt")
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(7)
    state=torch.load(args.checkpoint,map_location=args.device,weights_only=True)
    n=state["num_items"]
    retrieval=TwoTower(n,*state["architecture"]["retrieval"]).to(args.device)
    ranker=PooledRanker(n,*state["architecture"]["student"]).to(args.device)
    retrieval.load_state_dict(state["retrieval"]); ranker.load_state_dict(state["student"])
    index=ExactRetriever(retrieval,n,state["model_version"])
    history=torch.randint(1,n+1,(16,state["max_history"]),device=args.device)
    activities=[torch.profiler.ProfilerActivity.CPU]
    if args.device=="cuda": activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.inference_mode():
        for _ in range(10): Recommender(index,ranker).recommend(history)
        with torch.profiler.profile(activities=activities,record_shapes=True,profile_memory=True) as prof:
            for _ in range(10):
                with torch.profiler.record_function("retrieval"):
                    ids,_=index.retrieve(history,100)
                with torch.profiler.record_function("ranking"):
                    scores=ranker.score_candidates(history,ids)
                with torch.profiler.record_function("select_top10"):
                    scores.masked_fill(ids==0,-torch.inf).topk(10,dim=1)
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(prof.key_averages().table(sort_by="self_cpu_time_total",row_limit=30))
    print(out)


if __name__ == "__main__":main()
