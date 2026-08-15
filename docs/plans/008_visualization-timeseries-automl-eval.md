# Data visualization + Experiment time-series + AutoML eval cross-check

## Context

geapTimes produces rich forecasting data that currently dead-ends in a **Markdown table**: every
backend emits standardized predictions (`series/date/horizon_step/forecast/q10..q90/model`, defined
once in `src/geaptimes/models/base.py`), the shared scorer computes an `Evaluation` (aggregate + a
`per_series` breakdown), and `rank_backends` renders a ranking. None of it is visualized, the
per-series/per-horizon detail is discarded, and the Vertex Experiment runs only carry scalar metrics.

This work adds a visualization + richer-tracking layer on top of the **existing artifacts** (no
scorer changes to the metric math). Four workstreams, per the user's request and confirmed choices:

- **A. Shared plotly visualization module** — fan charts (forecast + q10–q90 bands vs actuals) and
  residual/bias diagnostics (the exact charts that would have shown AutoML's median-underprediction
  bias at a glance).
- **B. In-pipeline render components** — emit self-contained interactive **HTML artifacts** that
  render in the Vertex Pipelines UI, plus a cross-backend metric bar chart.
- **C. TensorBoard-backed time-series metrics** — log **per-horizon-step error curves** (error at
  forecast day 1…14) to each Vertex Experiment run via `log_time_series_metrics`.
- **D. AutoML Vertex Evaluation cross-check** — fetch the AutoML model's built-in Vertex
  `ModelEvaluation` (MAE/RMSE/**RMSLE**) as an independent sanity check, clearly labeled as Vertex's
  own internal-split eval (not our shared holdout).

Confirmed design choices: **plotly interactive HTML**; **provision TensorBoard + on by default**;
**AutoML built-in ModelEvaluation cross-check** (not a full holdout EvalTask).

Also folds in a finished experiment's finding (see Housekeeping): the 72-node-hour AutoML run
**regressed** vs the 1-node-hour floor (MAE 130.3→145.8, RMSE 169.5→184.9) — overfitting on a tiny
dataset — so the config reverts to the floor budget.

## Constraints (repo standards)
`uv` for all packaging; `ruff` lint+format (line length 100); `ty` (never mypy); `pytest`. Custom
`@dsl.component` shells stay thin and delegate to `steps.py`; test components via `.python_func` with
monkeypatched steps + fake artifacts; cloud SDKs are **injected seams** with lazy-import defaults
(mirror `ExperimentTracker`). No `Co-Authored-By`/"Generated with" trailers. Commit code first, then a
**separate** `PLANS.md` hash commit. Notebooks committed with outputs stripped.

---

## Workstream A — shared plotly visualization module

**New:** `src/geaptimes/experiment/visualize.py` — pure functions, plotly, no display side effects.
Import canonical column names from `models/base.py` (`SERIES_COLUMN`, `DATE_COLUMN`,
`FORECAST_COLUMN`, `QUANTILE_COLUMNS`, `quantile_column`, `HORIZON_STEP_COLUMN`, `MODEL_COLUMN`).

- `merge_predictions_actuals(predictions, actuals, *, series_col, time_col, target_col) -> DataFrame`
  — the inner-join on `(series, date)` producing `[series, date, horizon_step, forecast, q10..q90,
  actual]`. Factor the join out of `metrics._merge` (`src/geaptimes/experiment/metrics.py`) and have
  both call it, so viz and scoring share one join (DRY; keeps parity by construction).
- `fan_chart(merged, *, series=None) -> go.Figure` — per station: actual line, forecast line, and
  shaded q10–q90 + q30–q70 bands (plotly `fill='tonexty'`). Mirrors the `draw()` helper already in
  `data_notebooks/02_timesfm_local.ipynb`, reimplemented in plotly.
- `residual_diagnostics(merged) -> go.Figure` — forecast-vs-actual scatter with a y=x reference line
  + residual-vs-actual (or residual histogram), annotated with **mean signed error** and **% under-
  predicted** (the bias statistics we computed by hand for AutoML).
- `metric_bar_chart(comparison) -> go.Figure` — grouped bars over the ranking rows (consumes a
  `Comparison` from `comparison.py`).
- `figures_to_html(title, figures) -> str` — combine figures into one self-contained HTML doc via
  `plotly.io.to_html(..., include_plotlyjs="inline", full_html=...)`. **Inline** (not CDN) so it
  renders behind VPC-SC without network.

**Dependency:** add `plotly` to `[project.dependencies]` in `pyproject.toml` (needed inside the
runtime image for the render components; negligible next to the baked torch). No `kaleido` — HTML
export only.

## Workstream B — in-pipeline render components + wiring

`src/geaptimes/pipelines/steps.py`:
- `render_report_step(cfg, model_name, predictions, *, actuals_loader=None) -> str` — load TEST
  actuals (reuse `_default_actuals_loader` from `runner.py`, injectable), `merge_predictions_actuals`,
  build fan + residual figures, return `figures_to_html(...)`.

`src/geaptimes/pipelines/components.py`:
- New custom `render_report` component: inputs `config_json: str`, `predictions: dsl.Input[dsl.Dataset]`;
  output `report_html: dsl.Output[dsl.HTML]`. Reads the parquet, calls `render_report_step`, writes
  HTML to `report_html.path`. Mirrors `score_and_track` (which already consumes the same predictions
  Dataset).
- Extend `compare_backends` with an added `report_html: dsl.Output[dsl.HTML]` output rendering
  `metric_bar_chart` from the ranking it already builds (no new inputs needed).

`src/geaptimes/pipelines/pipeline.py`:
- After each backend's `score_and_track`, add a `render_report` node consuming that backend's
  `predictions` Dataset (same artifact score_and_track reads) + `config_json`; apply `_size(task)` and
  caching like the other custom pods. One HTML artifact per backend, viewable in the Vertex UI.

## Workstream C — TensorBoard-backed per-horizon time-series metrics

`src/geaptimes/experiment/metrics.py`:
- `horizon_metrics(predictions, actuals, *, series_col, time_col, target_col) -> list[dict]` — group
  the merged frame by `horizon_step`, compute `{step, mae, rmse, smape, ...}` per step (reuse
  `_summary`). This is the per-horizon-day error curve.

`src/geaptimes/experiment/tracking.py`:
- Add `log_time_series_metrics(self, metrics: dict[str, float], *, step: int) -> None` calling
  `aip.log_time_series_metrics(metrics, step=step)` (drop non-finite, same guard as `log_metrics`).
- In `run()`, pass `experiment_tensorboard=cfg.execution.experiment_tensorboard` to `aip.init(...)`
  (only when set).

`src/geaptimes/pipelines/steps.py` — in `score_and_track_step`, after `evaluate`, call
`horizon_metrics` and emit one `tracker.log_time_series_metrics({...}, step=h)` per horizon step so
each run gets an error-vs-horizon curve in the backing TensorBoard.

`src/geaptimes/schemas.py` — add `experiment_tensorboard: str | None = None` to `ExecutionConfig`.

`src/geaptimes/gcp.py` — add `ensure_tensorboard(project, *, dry_run, runner=None) -> str` following
the `ensure_artifact_registry` pattern (gcloud via injected `runner`, `ALREADY_EXISTS` tolerant,
`solution=geaptimes` label); call it from `main()`. `scripts/setup_gcp.py` already delegates to
`gcp.main`.

`config/comparison_config.yaml` — set `execution.experiment_tensorboard` to the provisioned instance
(display-name convention `geaptimes-<project>` resolved to the full resource name).

## Workstream D — AutoML Vertex ModelEvaluation cross-check (RMSLE)

`src/geaptimes/models/automl.py` — after `fit()`, fetch the trained model's built-in evaluation
(`model.list_model_evaluations()[0]`) and extract `meanAbsoluteError` / `rootMeanSquaredError` /
`rootMeanSquaredLogError`; stash on `ForecastResult.metadata["vertex_model_evaluation"]`. Injected
`aiplatform` seam already exists on the forecaster for offline tests.

Pipeline path: a small custom component `log_automl_vertex_eval` (or extend the AutoML train step)
fetches the eval by model resource name and logs it to the experiment run under a **namespaced**
prefix `vertex_eval/{mae,rmse,rmsle}` (so it never collides with or ranks against our holdout
metrics), and passes it to the AutoML `render_report` for a small labeled annotation.

**Prominent caveat (in code comment + note + report label):** these are computed on AutoML's *own
internal test split*, not our shared 14-day holdout — a sanity check and the source of RMSLE, **never
a ranking row**.

## Testing

- `tests/test_visualize.py` (new) — `merge_predictions_actuals` join correctness; each figure builder
  returns a `go.Figure` with the expected trace count/names (assert on `fig.data`, no rendering);
  `figures_to_html` returns self-contained HTML (contains inline plotly.js, the title, `<div`).
- `tests/test_metrics.py` — `horizon_metrics` returns one row per horizon step with exact values on a
  hand-built frame; the refactored shared join still yields identical `evaluate` results.
- `tests/test_tracking.py` — `FakeAip` gains `log_time_series_metrics` recording; assert per-step
  calls + non-finite drop; assert `init` receives `experiment_tensorboard` when configured and omits
  it when unset.
- `tests/test_pipeline_components.py` — `render_report.python_func` writes HTML to a fake artifact
  path (monkeypatch the step); `compare_backends` emits the extra `report_html`; `log_automl_vertex_eval`
  logs namespaced metrics.
- `tests/test_automl.py` — fake model with `list_model_evaluations()` → metadata carries
  `vertex_model_evaluation` with rmsle; missing/empty eval degrades gracefully (no crash).
- `tests/test_gcp.py` (if present, else add) — `ensure_tensorboard` dry-run + `ALREADY_EXISTS` paths
  via a fake runner.

## Housekeeping

- `config/comparison_config.yaml` — **revert `budget_milli_node_hours` 72000 → 1000** (the 72k run
  regressed test metrics; floor is the better default).
- `docs/notes/automl-eval-metric-comparability.md` — add the **72-node-hour finding** (26 h training,
  MAE 130.3→145.8 / RMSE 169.5→184.9 = overfitting on small data; keep floor budget).
- `docs/notes/` — new note documenting the viz + time-series + AutoML-eval design (plotly-inline
  rationale, per-horizon curves, the internal-split caveat).
- `PLANS.md` — new post-Stage-5 bullet with commit hashes.

## Verification

- Offline gate: `uv run ruff check . && uv run ruff format --check . && uv run ty check &&
  uv run pytest` (all existing + new tests). *(Note: `ty` may hit a corp-airlock SSO token error in
  this environment — not a code fault; re-run after `gcert` if so.)*
- Provisioning dry-run: `uv run python -m geaptimes.gcp --config config/comparison_config.yaml
  --dry-run` shows the TensorBoard create; then a real run to create it.
- **Rebuild the runtime image** (plotly is now baked in) via `cloudbuild.yaml`, then submit a live
  3-backend run (`--no-cache`, `GCP_PROJECT=hybrid-vertex`).
- Confirm in the Vertex UI: per-backend **HTML report artifacts** render (fan + residual charts), the
  compare node shows the metric bar chart, each Experiment run has **per-horizon error curves** in the
  backing TensorBoard, and the AutoML run carries `vertex_eval/*` (incl. rmsle).

## Commit ritual

On the default branch → **branch first** (e.g. `viz-experiment-eval`; base off PR #4's branch or
`main` per your preference). Separate commits per workstream (A→B→C→D) + housekeeping, then a
**separate** `PLANS.md` commit recording hashes. Push / open PR only when you ask.
