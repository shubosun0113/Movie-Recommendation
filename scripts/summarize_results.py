#!/usr/bin/env python3
"""Summarize a recorded recsys.run report without importing ML dependencies.

Usage:
    python scripts/summarize_results.py
    python scripts/summarize_results.py runs/my_run/results.json --check

All percentages and ratios are computed from the supplied report. ``--check``
also checks basic report consistency; it does not rerun or validate the models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT / "runs" / "movielens_cpu" / "results.json"
LABELS = {
    "popularity": "Popularity",
    "retrieval_only": "Two-tower retrieval only",
    "sequence_ranker": "GRU reranker",
    "student_without_distillation": "Student without distillation",
    "student_distilled": "Distilled student",
    "student_int8_linear": "Distilled student, INT8 Linear",
    "student_compiled": "Distilled student, compiled",
}


def validate_report(report: dict) -> None:
    """Reject missing, nonfinite, or internally inconsistent reported metrics."""
    quality = report["quality"]
    for split in ("validation", "test"):
        section = quality[split]
        if not isinstance(section["queries"], int) or section["queries"] < 1:
            raise ValueError(f"{split}: queries must be a positive integer")
        if section["candidate_k"] < 1:
            raise ValueError(f"{split}: candidate_k must be positive")
        if not section["metrics"]:
            raise ValueError(f"{split}: no model metrics")
    for split, section in quality.items():
        for name, metrics in section["metrics"].items():
            for key in ("hit_rate_at_10", "ndcg_at_10", "catalog_coverage_at_10"):
                value = metrics[key]
                if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"{split}/{name}/{key}: expected a finite value in [0, 1]")
            if metrics["ndcg_at_10"] > metrics["hit_rate_at_10"] + 1e-7:
                raise ValueError(f"{split}/{name}: single-target NDCG exceeds hit rate")
    validation = quality["validation"]["metrics"]
    selected = report["validation_selected_variant"]
    selected_score = validation[selected]["ndcg_at_10"]
    if not math.isclose(selected_score, max(m["ndcg_at_10"] for m in validation.values()), abs_tol=1e-12):
        raise ValueError("Selected model does not maximize recorded validation NDCG@10")
    for name, row in report["performance"]["latency"].items():
        if "p50_ms" not in row:  # Optional compilation/quantization may be unsupported.
            if row.get("status") not in {"failed", "unsupported", "not_requested"}:
                raise ValueError(f"{name}: neither latency nor an explicit optional-feature status")
            continue
        if not math.isfinite(row["p50_ms"]) or row["p50_ms"] <= 0:
            raise ValueError(f"{name}: median latency must be finite and positive")
        if row["batch_size"] < 1 or row["measured_iterations"] < 1:
            raise ValueError(f"{name}: batch size and measured iterations must be positive")
    for name, size in report["performance"]["serialized_state_dict_bytes"].items():
        if not isinstance(size, int) or size < 1:
            raise ValueError(f"{name}: checkpoint size must be a positive integer")


def summarize(report: dict, source_name: str, digest: str) -> str:
    quality = report["quality"]
    test = quality["test"]["metrics"]
    validation = quality["validation"]["metrics"]
    lines = [
        "# Recorded experiment summary", "",
        f"Source: `{source_name}`  ",
        f"SHA-256: `{digest}`", "",
        f"Dataset: **{report['dataset']}**. Seed: {report['seed']}. "
        f"Eligible validation/test queries: {quality['validation']['queries']:,} / {quality['test']['queries']:,}.",
        f"Validation-selected model: **{LABELS.get(report['validation_selected_variant'], report['validation_selected_variant'])}**.",
        "", "## Recommendation quality", "",
        "| Model | Validation HR@10 | Validation NDCG@10 | Test HR@10 | Test NDCG@10 | Test catalog coverage@10 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    all_test = dict(test)
    for name, metrics in quality.get("test_acceleration_variants", {}).get("metrics", {}).items():
        if name not in all_test:
            all_test[name] = metrics
    for name, row in all_test.items():
        val = validation.get(name)
        val_hr = f"{val['hit_rate_at_10']:.3%}" if val else "—"
        val_ndcg = f"{val['ndcg_at_10']:.6f}" if val else "—"
        lines.append(
            f"| {LABELS.get(name, name)} | {val_hr} | {val_ndcg} | "
            f"{row['hit_rate_at_10']:.3%} | {row['ndcg_at_10']:.6f} | {row['catalog_coverage_at_10']:.3%} |"
        )
    lines += [
        "", f"Test target present in retrieval top-{quality['test']['candidate_k']}: "
        f"**{quality['test']['retrieval_hit_rate_at_k']:.3%}**. "
        "This measures relevance recall, not ANN neighbor overlap.",
        "", "## Derived comparisons", "",
    ]
    def change(new: float, old: float) -> float:
        if old <= 0:
            raise ValueError("Cannot calculate a relative comparison against a nonpositive baseline")
        return 100 * (new / old - 1)

    if {"retrieval_only", "popularity"} <= test.keys():
        new = test["retrieval_only"]["hit_rate_at_10"]
        old = test["popularity"]["hit_rate_at_10"]
        lines.append(f"- Retrieval HR@10 relative gain over popularity: **{change(new, old):.4f}%** "
                     f"({100 * (new - old):.4f} percentage points).")
    if {"student_distilled", "student_without_distillation"} <= test.keys():
        gain = change(test["student_distilled"]["ndcg_at_10"], test["student_without_distillation"]["ndcg_at_10"])
        lines.append(f"- Distillation NDCG@10 relative gain over the same student without distillation: **{gain:.4f}%**.")
    sizes = report["performance"]["serialized_state_dict_bytes"]
    if {"student", "teacher"} <= sizes.keys():
        lines.append(f"- Student checkpoint reduction versus GRU teacher: **{-change(sizes['student'], sizes['teacher']):.4f}%** "
                     f"({sizes['student']:,} versus {sizes['teacher']:,} bytes).")
    latency = report["performance"]["latency"]
    if "p50_ms" in latency.get("student_compiled", {}):
        ratio = latency["student_vectorized"]["p50_ms"] / latency["student_compiled"]["p50_ms"]
        lines.append(f"- Compiled versus eager student ranking median speedup: **{ratio:.4f}×**.")
    if "p50_ms" in latency.get("pipeline_student_compiled", {}):
        reduction = -change(latency["pipeline_student_compiled"]["p50_ms"], latency["pipeline_student"]["p50_ms"])
        lines.append(f"- Compiled versus eager student retrieval-plus-ranking median latency reduction: **{reduction:.4f}%**.")
    lines += [
        "", "## Inference measurements", "",
        "Units: milliseconds per fixed batch, warm serial in-process calls. "
        "Ranking and retrieval-plus-ranking are different workloads.", "",
        "| Measured workload | Median ms/batch | Batch size | Warmup calls | Timed calls | Device |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, row in latency.items():
        if "p50_ms" in row:
            lines.append(f"| `{name}` | {row['p50_ms']:.6f} | {row['batch_size']} | "
                         f"{row['warmup_iterations']} | {row['measured_iterations']} | {row['device']} |")
        else:
            lines.append(f"| `{name}` | {row.get('status', 'unavailable')} | — | — | — | — |")
    compiled = latency.get("student_compiled", {})
    if "first_call_seconds_including_compile" in compiled:
        lines += ["", f"Compiled student first-call duration, including compilation: "
                  f"**{compiled['first_call_seconds_including_compile']:.6f} s**, reported separately from warm latency."]
    ann = report.get("ann", {})
    if ann.get("status") == "measured":
        overlap = ann["overlap"]
        lines += ["", "## Approximate retrieval", "",
                  f"HNSW median: **{ann['latency']['p50_ms']:.6f} ms/batch**; "
                  f"mean overlap with exact top-{overlap['k']}: **{overlap['mean_overlap']:.3%}** "
                  f"over {overlap['evaluated_queries']} fixed queries.",
                  "This neighbor-overlap check is distinct from recommendation HR/NDCG and does not establish large-catalog performance."]
    elif ann:
        lines += ["", f"Optional ANN status: `{ann.get('status', 'unavailable')}`."]
    hardware = report.get("hardware", {})
    lines += ["", "## Scope", "",
              f"Recorded PyTorch: `{hardware.get('torch', 'unrecorded')}`; "
              f"device: `{hardware.get('device', 'unrecorded')}`; "
              f"PyTorch threads: {hardware.get('torch_threads', 'unrecorded')}; "
              f"processes: {hardware.get('world_size', 'unrecorded')}.",
              "One configuration and seed. No confidence intervals or statistical-significance claim. "
              "Timings exclude network, queueing, and concurrent service load. "
              "A report consistency check does not reproduce model training."]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="?", default=DEFAULT_REPORT)
    parser.add_argument("--check", action="store_true", help="Check report consistency before printing the summary")
    args = parser.parse_args()
    try:
        payload = args.report.read_bytes()
        report = json.loads(payload)
        if args.check:
            validate_report(report)
        try:
            name = args.report.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            name = args.report.name
        print(summarize(report, name, hashlib.sha256(payload).hexdigest()), end="")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Cannot summarize report: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
