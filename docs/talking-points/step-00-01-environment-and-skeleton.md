# Steps 0–1: GPU environment and repository skeleton

**Job-ad lines covered:** GPU-based environments · version control · CI/CD ·
"introducing and maintaining quality standards including automated testing".

## What I built

- WSL2 Ubuntu with CUDA passthrough. GPU verified on the host *and* inside Docker
  (`docker run --gpus all`), the same path Kubernetes GPU nodes rely on.
- A `uv`-managed Python 3.12 package with a lockfile, a typed config system, a CLI,
  pytest, ruff, mypy, pre-commit and GitHub Actions CI.

## Decisions and why (likely interview questions)

**Why WSL2 rather than native Windows?**
TensorFlow dropped native-Windows GPU support after 2.10. WSL2 also matches the Linux
GPU servers used in production, so scripts, Dockerfiles and paths are identical.

**Why `uv` and a lockfile?**
`uv.lock` pins every transitive dependency. CI runs `uv sync --locked`, which fails if
the lockfile is stale, so "works on my machine" and "works in CI" mean the same thing.
It is also 10–100× faster than pip, which matters with TensorFlow-sized installs.

**Why two TensorFlow extras (`tf` and `cuda`)?**
`tensorflow[and-cuda]` pulls ~3 GB of NVIDIA libraries. CI runners have no GPU, so CI
skips them; GPU tests are marked `@pytest.mark.gpu` and skip automatically.

**Why validate config with pydantic and `extra="forbid"`?**
A typo like `mixed_precison: false` in YAML is normally ignored silently. The run then
uses the default and you lose hours comparing experiments that weren't what you thought.
Here it fails at start-up with a clear error. Precedence is file < env < CLI, the
12-factor pattern, so the same image runs locally, in Docker and in Kubernetes
(where config arrives as env vars from ConfigMaps/Secrets).

**Why memory growth?** (learned the hard way in Step 0)
TensorFlow pre-allocates most VRAM by default. On a shared or desktop GPU (Windows held
~1.1 GB) a large job then hits out-of-memory. Options: `set_memory_growth`, or a hard
`memory_limit_mb` when several processes share one GPU.

**Mixed precision: what and why?**
Compute in float16, keep weights in float32. Measured on the RTX 4060: 11.8 → 25.1
TFLOPS (about 2×) thanks to Tensor Cores. Caveat: the final layer should output float32
so softmax and the loss stay numerically stable; Keras applies loss scaling automatically.

**What does CI check and why these tools?**
ruff (lint, formatting, import order, *bandit security rules*), mypy (types), pytest
with coverage. The same checks run locally via pre-commit, so CI failures are rare and
fast to fix. The workflow runs with `permissions: contents: read` (least privilege) and
cancels outdated runs.

**How would this scale to a team / consortium?**
Branch protection on `main` (PR + green CI required), a PR template, CODEOWNERS,
Semantic Versioning with a changelog, and tagged releases that build Docker images
(Step 9).
