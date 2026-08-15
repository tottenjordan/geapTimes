# CLAUDE.md

Guidance for working in the **geapTimes** repository.

## Code standards — read first

**Always refer to [CODE_STANDARDS.md](./CODE_STANDARDS.md) when writing code or making
environment changes.** It is authoritative for Python version, tooling (`uv`, `ruff`, `ty`,
`pytest`), source layout, configuration, and git/commit policy.

Key non-negotiables (see the standards doc for the full list):

- Use **`uv`** for all package management and command execution (`uv add`, `uv run …`); never
  bare `pip`/`python`.
- **`ruff`** for lint+format, **`ty`** for type checking, **`pytest`** for tests.
- **Never** add `Co-Authored-By` or "Generated with …" trailers to commits or PRs.

## Project

geapTimes is a config-driven time-series forecasting framework (NYC Citibike demand) on the
Gemini Enterprise Agent Platform (Vertex AI). Forecasting logic is accessed via a model
factory; experiments are defined in YAML and validated into typed config.

The comparison pipeline runs each backend as **train → infer → score** feeding one shared
scorer, and serves TimesFM via a **hybrid** of Google Cloud Pipeline Components (managed serving
infra) and custom components (all logic + tracking). When adding a pipeline node, follow the
GCPC-vs-custom split in [CODE_STANDARDS.md](./CODE_STANDARDS.md#pipeline-components--gcpc-vs-custom-hybrid-serving).

On top of the shared scorer sits a visualization + richer-tracking layer (**no scorer-math
changes**): per-backend interactive **HTML reports** (`experiment/visualize.py`), **per-horizon
error curves** logged to a backing TensorBoard (opt-in via `execution.experiment_tensorboard`), and
the AutoML backend's built-in Vertex `ModelEvaluation` surfaced as a namespaced `vertex_eval_*`
internal-split cross-check (never a ranking row).

## Planning & progress

- **[PLANS.md](./PLANS.md)** is the living tracker: a coarse master roadmap plus the active
  stage decomposed into numbered items with status and commit hashes.
- Work proceeds in staged milestones, each ending in a STOP checkpoint for approval.

## Current status (snapshot — see PLANS.md for the living detail)

- **Post-Stage-5 — Visualization, Time-Series Metrics & AutoML Eval Cross-Check: COMPLETE and
  verified live.** The full 3-backend run `geaptimes-comparison__top25_h14_t14_v14` SUCCEEDED (22/22);
  per-horizon curves + `vertex_eval_*` confirmed in the Vertex UI.
- **Active branch `viz-experiment-eval` → PR #5**, stacked on **PR #4** (`eval-normalized-metrics`);
  #5 auto-retargets to `main` once #4 merges. Nothing is merged to `main` yet.
- **Live resources:** Vertex TensorBoard
  `projects/934903580331/locations/us-central1/tensorboards/4513646964625113088`
  (`geaptimes-hybrid-vertex`), wired into `config/comparison_config.yaml`; runtime image
  `us-central1-docker.pkg.dev/hybrid-vertex/geaptimes/geaptimes-runtime:latest` (plotly + render/eval
  components baked in).
- **Likely next steps:** merge PR #4 then #5, or start the next milestone — discuss with the user
  first, then track numbered items in PLANS.md.

## Notes

- Durable, cross-session insights that aren't recoverable from the repo go in `docs/notes/`,
  organized by topic.
