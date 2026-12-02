# k3y-nids

An end-to-end **network intrusion detection system (NIDS)**: from raw network-flow data
to a deployed, monitored, explainable deep-learning model.

Built step by step as a hands-on study of the full ML lifecycle: data pipelines,
privacy/GDPR, GPU training with TensorFlow/Keras, evaluation for interpretability and
robustness, serving, Docker/Kubernetes and CI/CD.

> **Status:** Step 1 of 11, repository skeleton. See the [roadmap](#roadmap).

## Quickstart

Requirements: Linux or WSL2, [uv](https://docs.astral.sh/uv/), and an NVIDIA GPU for training (optional).

```bash
make install     # Python 3.12 env + TensorFlow with CUDA libraries
make hooks       # pre-commit hooks: ruff, mypy, secret detection
make check       # lint + type check + tests (same as CI)
make gpu-check   # verify the GPU and benchmark fp32 vs fp16
```

```bash
uv run k3y-nids info                                   # versions and environment
uv run k3y-nids config --set gpu.mixed_precision=false # resolved configuration
```

## Project layout

```
configs/           YAML configuration (validated by pydantic)
src/k3y_nids/      the Python package
  cli.py           `k3y-nids` command-line entry point
  config.py        typed config: file < env vars < --set overrides
  gpu.py           TensorFlow GPU memory + mixed-precision setup
  reproducibility.py  seeding
tests/             pytest suite (GPU tests skip automatically without a GPU)
docs/              design notes and talking points per step
.github/workflows  CI: ruff, mypy, pytest on every PR
```

## Configuration

All settings live in [`configs/default.yaml`](configs/default.yaml) and are validated
on load, so unknown keys and invalid values fail immediately. Override them without
editing the file:

| Source | Example |
|---|---|
| Config file | `k3y-nids config -c configs/experiment.yaml` or `K3Y_NIDS_CONFIG=...` |
| Environment variable | `K3Y_NIDS__GPU__MIXED_PRECISION=false` |
| CLI flag (highest priority) | `--set gpu.mixed_precision=false` |

## Engineering practices

- **Reproducible environments:** `uv.lock` pins every dependency; CI installs with `--locked`.
- **Quality gates:** ruff (lint + format + security rules), mypy, pytest with coverage,
  run locally by pre-commit and remotely by GitHub Actions.
- **Branch → PR → CI → merge:** `main` only receives reviewed, green changes.
- **Versioning:** [Semantic Versioning](https://semver.org/) with a [changelog](CHANGELOG.md).

## Roadmap

| # | Step | Status |
|---|---|---|
| 0 | GPU environment (WSL2, CUDA, Docker GPU) | ✅ |
| 1 | Repo skeleton: packaging, config, CLI, tests, CI | ✅ |
| 2 | Data pipeline: UNSW-NB15, validation, DVC, statistical report | ⏳ |
| 3 | Privacy & GDPR: pseudonymisation, encryption at rest | ⏳ |
| 4 | Classical baselines | ⏳ |
| 5 | Keras deep models: mixed precision, distribution strategy, MLflow | ⏳ |
| 6 | Evaluation: interpretability, robustness, efficiency | ⏳ |
| 7 | Serving: FastAPI, Postgres, Redis, Docker | ⏳ |
| 8 | Kubernetes: kind + Helm | ⏳ |
| 9 | CI/CD and releases | ⏳ |
| 10 | Monitoring and drift | ⏳ |
| 11 | Documentation and model card | ⏳ |

## License

[MIT](LICENSE)
