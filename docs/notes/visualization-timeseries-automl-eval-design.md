# Visualization + time-series metrics + AutoML eval cross-check — design

Post-Stage-5 layer that turns the framework's rich forecasting artifacts (standardized predictions,
the shared `Evaluation`, the `Comparison` ranking) into **interactive charts**, **per-horizon error
curves**, and an **independent AutoML sanity check** — all on top of the existing artifacts, with
**no change to the metric math**. Four workstreams (A→D); this note records the design decisions and
the non-obvious constraints behind them.

## A. Shared plotly visualization module (`src/geaptimes/experiment/visualize.py`)

Pure functions returning plotly `go.Figure`s (no display side effects), so they compose identically
from a notebook, the offline runner, or an in-pipeline render component.

- **One join, shared with scoring.** `merge_predictions_actuals` is the single `(series, date)`
  inner-join pairing standardized predictions with config-named actuals. `metrics._merge` delegates
  to it, so a chart and its score always run over the *same rows* — parity by construction, not by
  discipline. The partial-overlap WARNING lives here too (one place both paths hit).
- **Charts chosen to expose bias at a glance.** `fan_chart` overlays the forecast + q10–q90 / q30–q70
  bands on actuals; `residual_diagnostics` annotates **mean signed error** and **% under-predicted**
  on a forecast-vs-actual scatter — the exact statistics that would have surfaced AutoML's
  median-underprediction bias (see `automl-eval-metric-comparability.md`) without a manual pull.
- **Self-contained HTML, plotly.js *inlined* (not CDN).** `figures_to_html` inlines the ~4.8 MB
  plotly bundle **once** (first figure only; later figures use `full_html=False` with no bundle) so a
  report renders **offline behind VPC-SC** with no network. A CDN `<script src>` would silently fail
  to render inside the locked-down Vertex Pipelines UI. Cost: each report is ~5 MB — acceptable for an
  artifact, and the inline-once guard keeps multi-figure reports from multiplying it.
- `plotly` is a runtime dependency (baked into the image for the render components; negligible next to
  torch). No `kaleido` — HTML export only, no static-image renderer.

## B. In-pipeline render components

`render_report_step` (per backend) and the `compare_backends` bar chart emit `dsl.HTML` artifacts
that render directly in the Vertex Pipelines UI. The per-backend report reads the **same predictions
Dataset** `score_and_track` consumes, so the charts and the metrics are the identical backtest. Thin
`@dsl.component` shells delegate to `steps.py`; tested offline via `.python_func` with fake artifacts.

## C. TensorBoard-backed per-horizon time-series metrics

Scalar run metrics collapse the whole horizon into one number; the **error-vs-horizon curve** (error
at forecast day 1…N) shows *where* a backend degrades.

- `metrics.horizon_metrics` groups the shared join by `horizon_step` and reuses `_summary` per step —
  same formulas as `evaluate`, just partitioned. No new metric math.
- `tracking.log_time_series_metrics` logs each step to the run's **backing TensorBoard** (Vertex
  time-series metrics require one), dropping non-finite values with the same guard as `log_metrics`
  (the metadata service rejects NaN/Inf — a point-only backend's NaN `quantile_loss` at a step must
  not fail the run).
- **Provisioning + opt-in.** `gcp.ensure_tensorboard` is idempotent *by display name* — Vertex creates
  TensorBoards with server-generated ids (no natural `ALREADY_EXISTS` key), so it lists+reuses the
  `geaptimes-<project>` instance or creates+labels a new one. `execution.experiment_tensorboard`
  (config) gates the whole feature: `score_and_track_step` only logs per-horizon curves when it is
  set, so scalar-only runs need no TensorBoard and `aiplatform.init` omits the arg.

## D. AutoML Vertex ModelEvaluation cross-check (RMSLE)

AutoML trains its own internal eval; surfacing it gives an independent second opinion and the only
source of **RMSLE**.

- `AutoMLForecaster.vertex_evaluation` best-effort fetches `list_model_evaluations()[0]` →
  `{mae, rmse, rmsle}`; returns `None` (never raises) on an unattached model, no evaluation, or an
  SDK-surface change, so a missing cross-check never fails the run. `predict()` attaches it to
  `ForecastResult.metadata["vertex_model_evaluation"]`.
- **Flow through the existing edge (no new pipeline node).** `infer_backend_step` now returns the full
  `ForecastResult`; the infer component JSON-encodes the eval onto the **predictions artifact
  metadata**, which rides the existing infer→score / infer→report edges. `score_and_track` logs it in
  the **same run** under a `vertex_eval_*` namespace; `render_report` annotates the report title. No
  second model fetch, no extra channel.
- **Prominent caveat (code comment + this note + report label): these are computed on Vertex AutoML's
  OWN internal test split, not our shared 14-day holdout.** They are a sanity check and the RMSLE
  source — **never a ranking row**. The `vertex_eval_*` namespace guarantees they never collide with
  or sort against the holdout metrics; the compare payload never carries them.

## Why this shape

- **No metric-math changes.** Every new number reuses `_summary`/`evaluate`; visualization and
  per-horizon curves partition the *same* join the scorer uses. There is exactly one place the
  forecast-vs-actual pairing happens.
- **Offline-first.** Every figure builder, step, and provisioning helper is a pure/seam-injected unit
  tested with fakes; nothing here needs cloud to test.
- **Governed + cheap by default.** HTML inlines so it survives VPC-SC; TensorBoard is opt-in; the
  AutoML cross-check is best-effort and namespaced so it can never corrupt the ranking.

## Live confirmation (2026-07-10)

Ran end-to-end against `hybrid-vertex`: provisioned TensorBoard `geaptimes-hybrid-vertex`
(`.../tensorboards/4513646964625113088`) out-of-band via `python -m geaptimes.gcp`, wired it into
`config/comparison_config.yaml`, rebuilt the image (plotly baked in), and submitted the 3-backend
`geaptimes-comparison__top25_h14_t14_v14` — **22/22 tasks SUCCEEDED**.

- All three runs logged **14 per-horizon time-series steps** (day 1→14). `quantile_loss` present for
  TimesFM & BQML, absent for AutoML (point-only under `minimize-rmse`) — the non-finite guard dropped
  it cleanly, no run failure.
- The AutoML run carried `vertex_eval_*` (RMSLE 0.71 / RMSE 69.47 / MAE 50.23) in the same run,
  namespaced and out of the compare payload — internal-split numbers, not comparable to the shared
  holdout (exactly why they are never a ranking row).
- **Operational note:** the TensorBoard is created **once, out of band** by the provisioning script,
  not by the pipeline; the pipeline only references it by resource name via
  `execution.experiment_tensorboard` → `aiplatform.init(experiment_tensorboard=...)`. Unset ⇒ scalar
  metrics only, `init` omits the arg. AutoML training (~2 h) dominates wall-clock even at the floor
  budget; TimesFM + BQML complete in the first ~27 min.
