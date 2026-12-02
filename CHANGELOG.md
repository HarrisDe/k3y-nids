# Changelog

All notable changes to this project are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning: [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Project skeleton: `uv`-managed Python 3.12 package with a `src/` layout.
- Validated configuration (`configs/default.yaml`) with env-var and CLI overrides.
- `k3y-nids` CLI with `info`, `config` and `gpu-check` commands.
- TensorFlow GPU setup: memory growth / memory limit and mixed precision.
- Quality tooling: ruff, mypy, pytest + coverage, pre-commit hooks.
- GitHub Actions CI running lint, type checks and tests on every pull request.
