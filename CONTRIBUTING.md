# Contributing and version-control workflow

Use a focused branch for each model, evaluation, or documentation change. Keep source changes and experiment evidence connected, and do not replace recorded benchmark files with a new run.

```bash
git switch -c experiment/ranking-feature
# Edit code; document the question, baseline, and changed configuration.
python -m unittest discover -s tests -v
python -m recsys.run --demo --epochs 1 --max-train 512 --repeats 5 --out runs/local_smoke
git diff --check
git diff
git add recsys tests docs
git commit -m "Evaluate retrieval-score features in the candidate ranker"
git push -u origin experiment/ranking-feature
```

Choose an unused smoke-test output path, or explicitly use `--overwrite` for disposable local runs. Open a pull request describing the problem, changes, evaluation protocol, and observed result. These commands illustrate the workflow; they are not a record of historical collaboration.

## Review expectations

- Keep test-set evaluation separate from validation-based model selection.
- Preserve past-only histories and full seen-item filtering; never force a target into evaluated retrieval candidates.
- Report the unchanged baseline, seed, data split, and configuration for a model comparison.
- Describe latency in the measured units, including warmup, repetitions, hardware, batch size, threads, and compilation startup.
- Record failures and negative results. Do not convert a synthetic smoke result into a real-data claim.
- Keep raw datasets, credentials, large generated artifacts, and unrelated employer material out of commits.

## Local checks and CI

The GitHub Actions workflow runs the unittest suite, checks saved result structure, and exercises training on synthetic data. It does not claim to reproduce the complete quality or hardware benchmark. For a substantive experiment, run MovieLens locally and retain the result JSON with provenance in a new directory.
