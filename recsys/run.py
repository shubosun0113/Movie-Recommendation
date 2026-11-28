"""Train, evaluate, and benchmark the original recommendation extension.

Example:
python -m recsys.run --data /path/to/ml-100k/u.data --out runs/movielens --compile --ann
torchrun --standalone --nproc_per_node=2 -m recsys.run --demo --epochs 1 --device cpu --out runs/ddp_smoke
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
from pathlib import Path
import random
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torch.distributed as dist

from .data import load_events, synthetic_events, build_examples, batch_tensors
from .models import TwoTower, SequenceRanker, PooledRanker
from .serving import ExactRetriever, benchmark_callable
from .training import fit_retriever, fit_ranker
from .evaluation import evaluate, performance_suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help="MovieLens u.data, ratings.csv, or enclosing directory")
    source.add_argument("--demo", action="store_true", help="Synthetic software smoke test; no real-data quality claim")
    parser.add_argument("--out", default="runs/experiment")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-history", type=int, default=20)
    parser.add_argument("--candidates", type=int, default=100)
    parser.add_argument("--negatives", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--amp", action="store_true", help="CUDA mixed precision; errors on CPU")
    parser.add_argument("--compile", action="store_true", help="Measure compiled student inference including separate cold-start time")
    parser.add_argument("--ann", action="store_true", help="Measure optional Faiss HNSW against exact retrieval")
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--max-train", type=int, default=0, help="Explicitly capped training smoke test; 0 keeps all")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly allow replacing results in an existing output directory")
    args = parser.parse_args()
    if min(args.epochs,args.batch_size,args.threads,args.candidates,args.negatives,args.repeats,args.max_history) < 1:
        parser.error("Epochs, sizes, threads and repeats must be positive")
    if args.max_train < 0:
        parser.error("max-train must be zero (all examples) or positive")
    if not args.overwrite and any((Path(args.out) / name).exists() for name in ("results.json", "checkpoint.pt")):
        parser.error("Output already contains a run; choose a new --out or explicitly pass --overwrite")
    started_at = datetime.now(timezone.utc).isoformat()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but not available")
    if args.amp and args.device != "cuda":
        parser.error("--amp is a CUDA-only experiment in this reference")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.device == "cuda":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    torch.set_num_threads(args.threads)
    if world_size > 1:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if device.type == "cuda": torch.cuda.manual_seed_all(args.seed)

    def progress(message):
        if rank == 0: print(message, flush=True)

    events = synthetic_events(args.seed) if args.demo else load_events(args.data)
    bundle = build_examples(events, max_history=args.max_history)
    if args.max_train and args.max_train < len(bundle.train):
        original_train = len(bundle.train)
        ix = np.sort(np.random.default_rng(args.seed).choice(original_train,args.max_train,replace=False))
        bundle.train = bundle.train.subset(ix)
        bundle.metadata["training_cap"] = {"original":original_train,"used":len(ix)}
    progress("DATA " + json.dumps(bundle.metadata))
    n = bundle.num_items
    retrieval = TwoTower(n,32,64).to(device)
    teacher = SequenceRanker(n,32,64).to(device)
    student_plain = PooledRanker(n,16,32).to(device)
    student = copy.deepcopy(student_plain)
    fit_options = dict(epochs=args.epochs,batch_size=args.batch_size,
                       lr=.001,device=device,seed=args.seed,amp=args.amp)
    losses = {}
    start = time.perf_counter()
    progress("Training two-tower retriever with full-catalog softmax")
    losses["retrieval"] = fit_retriever(retrieval,bundle.train,n,**fit_options)
    progress("Training sequence ranker with positive/unobserved pairwise loss")
    losses["teacher"] = fit_ranker(teacher,bundle.train,n,retriever_model=retrieval,
                                  negatives=args.negatives,**fit_options)
    progress("Training small student without distillation (controlled baseline)")
    losses["student_without_distillation"] = fit_ranker(student_plain,bundle.train,n,
                        retriever_model=retrieval,negatives=args.negatives,**fit_options)
    progress("Training same-initialization student with teacher distillation")
    losses["student_distilled"] = fit_ranker(student,bundle.train,n,
                        retriever_model=retrieval,teacher=teacher,
                        negatives=args.negatives,**fit_options)
    training_seconds = time.perf_counter() - start
    if world_size > 1: dist.barrier()
    if rank != 0:
        dist.destroy_process_group()
        return
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    digest = hashlib.sha256(json.dumps({"items":bundle.item_ids,"max_history":args.max_history}).encode())
    for name, model in [("retrieval",retrieval),("teacher",teacher),("student",student)]:
        digest.update(name.encode())
        for key,tensor in model.state_dict().items():
            digest.update(key.encode()); digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    model_version = digest.hexdigest()[:24]
    index = ExactRetriever(retrieval,n,model_version)
    rankers = {"sequence_ranker":teacher,"student_without_distillation":student_plain,
               "student_distilled":student}
    progress("Evaluating chronological validation and test queries")
    quality = {split:evaluate(getattr(bundle,split),n,bundle.popularity,index,rankers,
                             candidate_k=args.candidates,device=device)
               for split in ["validation","test"]}
    selected_variant = max(quality["validation"]["metrics"],
                           key=lambda name: quality["validation"]["metrics"][name]["ndcg_at_10"])
    progress("Benchmarking ranking, retrieval, caching, quantization and optional compilation")
    performance,variants = performance_suite(bundle.validation,n,index,teacher,student,
                      candidate_k=args.candidates,batch_size=16,repeats=args.repeats,
                      device=device,include_compile=args.compile)
    if variants:
        quality["test_acceleration_variants"] = evaluate(bundle.test,n,bundle.popularity,index,
                             variants,candidate_k=args.candidates,device=device)
    ann_result = {"status":"not_requested"}
    if args.ann:
        try:
            import faiss
            faiss.omp_set_num_threads(args.threads)
            from .ann import FaissHNSWRetriever, ann_topk_overlap
            ann_index = FaissHNSWRetriever(index)
            h,_,seen = batch_tensors(bundle.validation,np.arange(min(16,len(bundle.validation))),n,device)
            exact_ids,_ = index.retrieve(h,args.candidates,seen)
            ann_ids,_ = ann_index.retrieve(h,args.candidates,seen)
            ann_result = {"status":"measured", "overlap":ann_topk_overlap(exact_ids,ann_ids),
                          "latency":benchmark_callable(lambda:ann_index.retrieve(h,args.candidates,seen),
                              warmup=10,repeats=args.repeats,device=device,batch_size=len(h)),
                          "test_quality":evaluate(bundle.test,n,bundle.popularity,ann_index,
                              {"student_distilled":student},candidate_k=args.candidates,device=device),
                          "notes":"CPU HNSW on small real catalog; no large-catalog scaling claim"}
        except Exception as exc:
            ann_result = {"status":"failed","reason":str(exc)}
    data_path = None
    if args.data:
        data_path = Path(args.data)
        if data_path.is_dir():
            data_path = data_path / ("u.data" if (data_path / "u.data").exists() else "ratings.csv")
    reproducibility = {
        "started_at_utc": started_at,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest() if data_path else None,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(Path(__file__).parent.glob("*.py"))},
    }
    report = {"dataset":"synthetic software smoke test" if args.demo else "MovieLens rating events",
              "reproducibility":reproducibility,
              "seed":args.seed,"config":vars(args),"data":bundle.metadata,
              "hardware":{"platform":platform.platform(),"processor":platform.processor(),
                          "logical_cpus":os.cpu_count(),"torch":torch.__version__,
                          "device":str(device),"torch_threads":torch.get_num_threads(),
                          "cuda_device_count":torch.cuda.device_count(),"world_size":world_size},
              "training_seconds":training_seconds,"training":losses,"quality":quality,
              "validation_selected_variant":selected_variant,
              "performance":performance,"ann":ann_result,
              "limitations":["One fixed seed/configuration, not a tuned benchmark or significance claim.",
                  "MovieLens rating timestamps are not verified viewing order or impression logs.",
                  "Positive threshold >=4; unobserved negatives are not known dislikes.",
                  "Test is chronological with rolling observed histories and a fixed warm catalog.",
                  "Offline latency excludes queues/network; no production QPS or multi-GPU speedup is inferred."]}
    (out/"results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    state = {"model_version":model_version,"num_items":n,"item_ids":bundle.item_ids,
             "validation_selected_variant":selected_variant,
             "max_history":args.max_history,"popularity":bundle.popularity.tolist(),
             "retrieval":retrieval.cpu().state_dict(),"teacher":teacher.cpu().state_dict(),
             "student":student.cpu().state_dict(),"student_plain":student_plain.cpu().state_dict(),
             "architecture":{"retrieval":[32,64],"teacher":[32,64],"student":[16,32]}}
    torch.save(state,out/"checkpoint.pt")
    progress("RESULTS " + str(out/"results.json"))
    progress(json.dumps(quality["test"],indent=2))
    if world_size > 1: dist.destroy_process_group()


if __name__ == "__main__":
    main()
