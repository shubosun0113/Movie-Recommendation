# Project provenance

## Source and scope

This repository was prepared from `Recommendation_ML_Systems_Extension.zip`, a project archive saved in November 2026. The archive contained the PyTorch implementation, notebook, tests, original result summary, and `runs/movielens_cpu/` evidence. The original archive remains separate from this repository.

The maintainer described the project as originating in Jan–May 2024 coursework. The current repository also includes later neural modeling, inference experiments, and November 2026 documentation/packaging. Commit timestamps reflect this publication work; they do not reconstruct or backdate the coursework history.

The archive describes its implementation as an independent educational extension informed by `cesinata/recommender-systems`. That attribution is preserved in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). This repository is a research work sample, not code from a former employer or a reproduction of a commercial recommendation platform.

## Packaging changes

- Reorganized the technical documentation around methodology, results, reproducibility, and limitations.
- Replaced the earlier HTTP demo with an offline checkpoint recommendation command; retained the validation-selected default and popularity fallback.
- Added package metadata, ignored local data/output paths, dependency snapshots, and a CPU CI workflow.
- Added focused data/evaluation and inference tests.
- Added run-time provenance capture and an explicit overwrite guard.
- Preserved original experiment JSON, checkpoint, and profile; recorded reproduction separately.

The packaging, documentation, and new verification work were prepared with AI assistance and are reviewable through the source and tests. The artifact-backed results are reported with their original scope; no production deployment, GPU speedup, ad-bidding result, or statistical significance is inferred.

## Evidence traceability

The preserved results provide seed, model configuration, split counts, PyTorch version, CPU thread count, and benchmark iterations. The historical CPU model, Python/NumPy versions, source commit, and data checksum were not fully recorded; they must not be reconstructed as historical facts. A separate verification record captures the new environment and hashes.

The source run's absolute input path is retained inside its JSON as original metadata. Reproduction uses a local `data/ml-100k/u.data` path. File digests and verification outcomes are recorded in [the verification record](../runs/reproduced_cpu/verification.json).
