# Experiment results

The complete result report is in [docs/RESULTS.md](docs/RESULTS.md).

- [Preserved recorded CPU run](runs/movielens_cpu/results.json)
- [Separate CPU reproduction](runs/reproduced_cpu/results.json)
- [Reproduction and verification notes](docs/REPRODUCIBILITY.md)
- [Machine-readable verification](runs/reproduced_cpu/verification.json)

Generate tables directly from either result file with `python scripts/summarize_results.py [path] --check`. The original checkpoint and JSON remain unchanged; the documentation was reorganized for this repository.
