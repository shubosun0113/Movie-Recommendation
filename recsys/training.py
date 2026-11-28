"""Training loops for the small recommendation experiment.

The retriever uses exact full-catalog softmax, suitable for this small catalog.
Rankers use observed positives versus sampled unobserved candidates. No future
interactions are inspected when masking or sampling candidates. If a process
group is already initialized, objectives are wrapped in DDP and all ranks take
the same number of optimizer steps. Initialize the group in the caller.
"""

from __future__ import annotations

from contextlib import nullcontext
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
import torch.distributed as dist

from .data import batch_tensors


class _RetrievalObjective(nn.Module):
    def __init__(self, model, num_items, temperature=0.1):
        super().__init__()
        self.model = model
        self.num_items = num_items
        self.temperature = temperature

    def forward(self, history, target, seen):
        ids = torch.arange(1, self.num_items + 1, device=history.device)
        query = self.model.encode_user(history)
        keys = self.model.encode_items(ids)
        logits = (query @ keys.T).float() / self.temperature
        excluded = seen[:, 1:].clone()
        excluded.scatter_(1, (target - 1).unsqueeze(1), False)
        logits = logits.masked_fill(excluded, -torch.inf)
        return F.cross_entropy(logits, target - 1)


class _RankingObjective(nn.Module):
    def __init__(self, model, distill_weight, temperature):
        super().__init__()
        self.model = model
        self.distill_weight = distill_weight
        self.temperature = temperature

    def forward(self, history, candidates, teacher_logits=None):
        logits = self.model.score_candidates(history, candidates).float()
        pairwise = F.softplus(logits[:, 1:] - logits[:, :1]).mean()
        kl = logits.new_zeros(())
        loss = pairwise
        if teacher_logits is not None:
            t = self.temperature
            kl = F.kl_div(
                F.log_softmax(logits / t, dim=-1),
                F.softmax(teacher_logits.float() / t, dim=-1),
                reduction="batchmean",
            )
            w = self.distill_weight
            loss = (1 - w) * pairwise + w * t * t * kl
        return loss, pairwise, kl


def _setup(model, examples, num_items, epochs, batch_size, lr, device, amp):
    if epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("epochs, batch_size and lr must be positive")
    if len(examples) == 0:
        raise ValueError("Training examples must not be empty")
    if num_items < 2:
        raise ValueError("Training requires at least two catalog items")
    if getattr(model, "num_items", num_items) != num_items:
        raise ValueError("Model and training catalog sizes disagree")
    device = torch.device(device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    if amp and device.type != "cuda":
        raise ValueError("amp=True requires CUDA in this implementation")
    distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    if distributed and len(examples) < world_size * batch_size:
        raise ValueError("DDP requires at least world_size * batch_size examples")
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda") if amp else None
    return device, distributed, rank, world_size, optimizer, scaler


def _wrap(objective, device, distributed):
    if not distributed:
        return objective
    if device.type == "cuda":
        return DistributedDataParallel(objective, device_ids=[device.index])
    return DistributedDataParallel(objective)


def _batches(n, batch_size, seed, epoch, distributed, rank, world_size):
    order = np.random.default_rng(seed + epoch).permutation(n)
    if distributed:
        # Every rank independently constructs the same shuffled global batches.
        # Truncation guarantees identical step counts, including on small data.
        used = n // (world_size * batch_size) * world_size * batch_size
        grouped = order[:used].reshape(-1, world_size, batch_size)
        for global_batch in grouped:
            yield global_batch[rank]
    else:
        for start in range(0, n, batch_size):
            yield order[start:start + batch_size]


def _amp_context(device, amp):
    return torch.autocast("cuda", dtype=torch.float16) if amp else nullcontext()


def _step(loss, model, optimizer, scaler):
    if not bool(torch.isfinite(loss).detach()):
        raise FloatingPointError("Non-finite training loss")
    if scaler is None:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    else:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()


def _start_epoch(device, distributed):
    if distributed:
        dist.barrier()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _finish_epoch(totals, count, start, device, distributed, world_size, n, epoch):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = torch.tensor(time.perf_counter() - start, dtype=torch.float64, device=device)
    aggregate = torch.tensor([*totals, count], dtype=torch.float64, device=device)
    if distributed:
        dist.all_reduce(aggregate, op=dist.ReduceOp.SUM)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    values = aggregate.cpu().tolist()
    actual = int(values[-1])
    if actual == 0:
        raise RuntimeError("No training batches were consumed")
    record = {
        "epoch": epoch + 1,
        "loss": values[0] / actual,
        "seconds": float(elapsed.cpu()),
        "examples": actual,
        "world_size": world_size,
        "dropped_examples": n - actual,
    }
    return record, [value / actual for value in values[:-1]]


def fit_retriever(
    model,
    examples,
    num_items,
    *,
    epochs=3,
    batch_size=256,
    lr=1e-3,
    device="cpu",
    seed=7,
    amp=False,
):
    """Fit exact masked full-catalog softmax, returning per-epoch records.

    Keys cover item IDs 1..N, with gradients through both towers. All full-prefix
    seen items are excluded except the current target. Temperature is 0.1.
    In DDP, ``batch_size`` is per rank and the incomplete global batch is dropped.
    """
    device, distributed, rank, world, optimizer, scaler = _setup(
        model, examples, num_items, epochs, batch_size, lr, device, amp
    )
    objective = _wrap(_RetrievalObjective(model, num_items), device, distributed)
    records = []
    for epoch in range(epochs):
        start = _start_epoch(device, distributed)
        total, count = 0.0, 0
        for ix in _batches(len(examples), batch_size, seed, epoch, distributed, rank, world):
            history, target, seen = batch_tensors(examples, ix, num_items, device)
            optimizer.zero_grad(set_to_none=True)
            # Calling the wrapper's forward is required for DDP gradient hooks.
            with _amp_context(device, amp):
                loss = objective(history, target, seen)
            _step(loss, model, optimizer, scaler)
            total += float(loss.detach()) * len(ix)
            count += len(ix)
        record, _ = _finish_epoch(
            [total], count, start, device, distributed, world, len(examples), epoch
        )
        records.append(record)
    return records


def _sample_candidates(history, target, seen, negatives, generator,
                       retriever_model=None, retrieval_keys=None):
    """Unique current-prefix-safe negatives; do not inspect future labels."""
    eligible = ~seen[:, 1:].clone()
    eligible.scatter_(1, (target - 1).unsqueeze(1), False)
    available = int(eligible.sum(dim=1).min().item())
    k = min(negatives, available)
    if k < 1:
        raise ValueError("An example has no eligible negative item")
    hard_count = k // 2 if retriever_model is not None else 0
    pieces = []
    if hard_count:
        with torch.no_grad():
            scores = retriever_model.encode_user(history) @ retrieval_keys.T
            scores = scores.masked_fill(~eligible, -torch.inf)
            hard = scores.topk(hard_count, dim=1).indices
        eligible.scatter_(1, hard, False)
        pieces.append(hard + 1)
    uniform = torch.multinomial(
        eligible.float(), k - hard_count, replacement=False, generator=generator
    )
    pieces.append(uniform + 1)
    return torch.cat([target[:, None], *pieces], dim=1)


def fit_ranker(
    model,
    examples,
    num_items,
    *,
    retriever_model=None,
    teacher=None,
    epochs=3,
    batch_size=256,
    lr=1e-3,
    device="cpu",
    seed=7,
    amp=False,
    negatives=8,
    distill_weight=0.5,
    temperature=2.0,
):
    """Fit pairwise ranking, optionally adding same-candidate distillation.

    Each row contains its positive first, then distinct sampled negatives.
    Half the negatives are hard retrieval candidates when a retriever is given;
    the remainder are uniform eligible items. The count is capped by the least
    eligible row in the batch. No future positives or test labels are consulted.

    Without a teacher: L = mean softplus(s_negative - s_positive).
    With a teacher: L = (1-w)*L_pair + w*T^2*KL(p_teacher || p_student), where
    probabilities are softmax distributions over exactly the same candidates.
    The teacher is frozen and kept in eval mode; it is outside the DDP wrapper.
    """
    if negatives < 1:
        raise ValueError("negatives must be positive")
    if not 0 <= distill_weight <= 1 or temperature <= 0:
        raise ValueError("distill_weight must be in [0,1] and temperature positive")
    if teacher is model or retriever_model is model:
        raise ValueError("Student, teacher and retriever must be separate model objects")
    device, distributed, rank, world, optimizer, scaler = _setup(
        model, examples, num_items, epochs, batch_size, lr, device, amp
    )
    objective = _wrap(_RankingObjective(model, distill_weight, temperature), device, distributed)
    retrieval_keys = None
    if retriever_model is not None:
        retriever_model.to(device).eval()
        with torch.no_grad():
            ids = torch.arange(1, num_items + 1, device=device)
            retrieval_keys = retriever_model.encode_items(ids)
    if teacher is not None:
        teacher.to(device).eval().requires_grad_(False)

    records = []
    for epoch in range(epochs):
        generator = torch.Generator(device=device)
        generator.manual_seed(seed + 100003 * epoch + rank)
        start = _start_epoch(device, distributed)
        totals, count = [0.0, 0.0, 0.0], 0
        for ix in _batches(len(examples), batch_size, seed, epoch, distributed, rank, world):
            history, target, seen = batch_tensors(examples, ix, num_items, device)
            candidates = _sample_candidates(
                history, target, seen, negatives, generator,
                retriever_model, retrieval_keys,
            )
            teacher_logits = None
            if teacher is not None:
                with torch.no_grad(), _amp_context(device, amp):
                    teacher_logits = teacher.score_candidates(history, candidates)
            optimizer.zero_grad(set_to_none=True)
            with _amp_context(device, amp):
                loss, pairwise, kl = objective(history, candidates, teacher_logits)
            _step(loss, model, optimizer, scaler)
            for index, value in enumerate((loss, pairwise, kl)):
                totals[index] += float(value.detach()) * len(ix)
            count += len(ix)
        record, means = _finish_epoch(
            totals, count, start, device, distributed, world, len(examples), epoch
        )
        record.update(pairwise_loss=means[1], distillation_kl=means[2])
        records.append(record)
    return records
