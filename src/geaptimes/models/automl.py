"""Vertex AI AutoML forecasting wrapper.

The substantive job of this wrapper is translating the typed config into the
``AutoMLForecastingTrainingJob`` SDK surface: the covariate **column roles** (attribute /
available-at-forecast / unavailable-at-forecast, with the target itself marked unavailable as Vertex
requires), the explicit **column transformations** (``auto`` for every used column *including the
target* -- the SDK's default omits the target, which Vertex Forecasting then rejects), the forecast
horizon and context window, the daily granularity, Vertex's default chronological split over the
TEST-free train table, the standardized :data:`~geaptimes.models.base.QUANTILES`, holiday regions,
and the ``solution=geaptimes`` labels.

Training and batch prediction run on Vertex (long-running, billable), so ``aiplatform`` is an
injected seam — the kwargs builders are pure and unit-tested offline, and Stage 2 never launches a
job. The first live AutoML run happens in Stage 4, which also confirms the nested batch-prediction
output struct flattened by :meth:`AutoMLForecaster._flatten_automl_output`.
"""

from typing import TYPE_CHECKING, Any, cast

from geaptimes.constants import RESOURCE_LABELS
from geaptimes.models.base import (
    DATE_COLUMN,
    FORECAST_COLUMN,
    HORIZON_STEP_COLUMN,
    MODEL_COLUMN,
    PREDICTION_COLUMNS,
    QUANTILES,
    SERIES_COLUMN,
    Forecaster,
    ForecastResult,
    quantile_column,
)
from geaptimes.naming import config_slug, table_names
from geaptimes.utils.logger import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Callable

    import pandas as pd

    from geaptimes.schemas import AutoMLParams, ExperimentConfig, ModelConfig

logger = get_logger(__name__)

_GRANULARITY_UNIT = "day"
_GRANULARITY_COUNT = 1
# Vertex requires this objective whenever quantile forecasts are requested (which we always do).
_QUANTILE_LOSS_OBJECTIVE = "minimize-quantile-loss"
# Column emitted by Vertex batch prediction holding the point forecast (flattened by the reader).
_PREDICTED_VALUE_COLUMN = "value"
# Vertex forecasting batch output nests results in a STRUCT column named predicted_<target> with
# fields: value (point), quantile_values (the trained levels), quantile_predictions (parallel).
_QUANTILE_VALUES_FIELD = "quantile_values"
_QUANTILE_PREDICTIONS_FIELD = "quantile_predictions"
_QUANTILE_MATCH_TOLERANCE = 1e-6
# Vertex AutoML's built-in ModelEvaluation metric keys mapped to short names. This evaluation is
# computed on AutoML's OWN internal test split (not the shared holdout) and is the sole source of
# RMSLE; see AutoMLForecaster.vertex_evaluation for the never-a-ranking-row caveat.
_VERTEX_EVAL_KEYS: dict[str, str] = {
    "mae": "meanAbsoluteError",
    "rmse": "rootMeanSquaredError",
    "rmsle": "rootMeanSquaredLogError",
}


def _label_bq_table(client: Any, table_id: str) -> None:  # noqa: ANN401 - external SDK client
    """Best-effort stamp of ``RESOURCE_LABELS`` on a table Vertex created without labels.

    Vertex's batch-prediction service applies the job's labels to the ``BatchPredictionJob``
    resource but **not** to the auto-created ``predictions_<ts>`` output table, so we set them
    explicitly to keep every asset carrying ``solution=geaptimes``. A failure here (e.g. a transient
    BigQuery error) is a governance nit, not a result error, so it is logged and swallowed rather
    than failing the backend.
    """
    try:
        table = client.get_table(table_id)
        table.labels = {**(table.labels or {}), **RESOURCE_LABELS}
        client.update_table(table, ["labels"])
    except Exception:  # noqa: BLE001 - labelling is best-effort governance, never fatal
        logger.warning("could not label predictions table %s", table_id, exc_info=True)


def _match_quantile_index(levels: "list[float]", level: float) -> int:
    """Index of ``level`` within the model's emitted quantile levels (float-tolerant)."""
    for i, candidate in enumerate(levels):
        if abs(float(candidate) - level) < _QUANTILE_MATCH_TOLERANCE:
            return i
    msg = f"quantile level {level} not found in AutoML output levels {levels}"
    raise ValueError(msg)


class AutoMLForecaster(Forecaster):
    """Vertex AI AutoML forecasting model (managed training + batch prediction)."""

    def __init__(
        self,
        model_cfg: "ModelConfig",
        cfg: "ExperimentConfig",
        *,
        aiplatform: Any = None,  # noqa: ANN401 - external SDK module, injected for tests
        prediction_reader: "Callable[[], pd.DataFrame] | None" = None,
        sync: bool = True,
    ) -> None:
        super().__init__(model_cfg, cfg)
        self.params: AutoMLParams = cast("AutoMLParams", model_cfg.params)
        self._aiplatform = aiplatform
        self._prediction_reader = prediction_reader
        # sync=False returns from fit() as soon as the training pipeline is created (server-side
        # column validation has run) without waiting for training -- used by the preflight check.
        self._sync = sync
        self.display_name = f"{model_cfg.name}__{config_slug(cfg.data, cfg.forecast)}"
        self.model: Any = None
        # Live handles captured by fit() so a preflight can cancel/clean up the launched resources.
        self.training_job: Any = None
        self.dataset: Any = None

    # -- config translation (pure, fully tested) --------------------------------------------
    def _bq_uri(self, role: str) -> str:
        name = table_names(self.cfg)[role]
        return f"bq://{self.cfg.project.id}.{self.cfg.project.bq_dataset}.{name}"

    def _holiday_regions(self) -> list[str] | None:
        region = self.cfg.data.holiday_region
        return [region] if region else None

    def _column_specs(self) -> dict[str, str]:
        """Column-type transformations for every column the model uses.

        The SDK's default (passing neither ``column_specs`` nor ``column_transformations``) auto-
        generates an ``auto`` transformation for every dataset column *except the target* -- but
        Vertex Forecasting then rejects the job because the target carries no transformation
        ("The target column ... does not have a numeric or auto transformation."). So we build the
        specs ourselves, mirroring that default ``auto`` behaviour while *including* the target.
        Columns are the union of the target, the time column, and the three covariate groups. The
        time-series **identifier** column is deliberately excluded: Vertex rejects a transformation
        on a column with no time-dependency role ("... have transformation but do not have any time
        dependency properties"), and the identifier is a key, not a feature. Duplicates collapse in
        the dict.
        """
        data = self.cfg.data
        covariates = data.covariates
        columns = [
            data.target_column,
            data.time_column,
            *covariates.time_series_attribute_columns,
            *covariates.available_at_forecast_columns,
            *covariates.unavailable_at_forecast_columns,
        ]
        return dict.fromkeys(columns, "auto")

    def training_job_kwargs(self) -> dict[str, Any]:
        """Constructor kwargs for ``AutoMLForecastingTrainingJob``."""
        return {
            "display_name": self.display_name,
            "optimization_objective": self.params.optimization_objective,
            "column_specs": self._column_specs(),
            "labels": dict(RESOURCE_LABELS),
        }

    def _requests_quantiles(self) -> bool:
        """Whether this run emits quantile forecasts.

        Vertex ties quantile output to the ``minimize-quantile-loss`` objective: ``quantiles`` may
        only be passed with that objective, and any other objective (e.g. ``minimize-rmse``, which
        targets the conditional *mean*) is point-only. So the objective decides whether we request
        quantiles at all.
        """
        return self.params.optimization_objective == _QUANTILE_LOSS_OBJECTIVE

    def run_kwargs(self) -> dict[str, Any]:
        """``.run()`` kwargs: column roles, horizon/context, granularity, split, quantiles."""
        data = self.cfg.data
        covariates = data.covariates
        # Vertex AutoML requires the target column itself to be declared unavailable-at-forecast
        # (its future value is unknown at prediction time); add it if not already listed.
        unavailable = list(covariates.unavailable_at_forecast_columns)
        if data.target_column not in unavailable:
            unavailable.append(data.target_column)
        # Vertex requires the time column itself to be declared available-at-forecast (its future
        # values -- the forecast dates -- are known at prediction time); add it if not listed.
        available = list(covariates.available_at_forecast_columns)
        if data.time_column not in available:
            available.append(data.time_column)
        kwargs: dict[str, Any] = {
            "target_column": data.target_column,
            "time_column": data.time_column,
            "time_series_identifier_column": data.series_column,
            "time_series_attribute_columns": list(covariates.time_series_attribute_columns),
            "available_at_forecast_columns": available,
            "unavailable_at_forecast_columns": unavailable,
            "forecast_horizon": self.cfg.forecast.horizon,
            "context_window": self.params.context_window,
            "budget_milli_node_hours": self.params.budget_milli_node_hours,
            "data_granularity_unit": _GRANULARITY_UNIT,
            "data_granularity_count": _GRANULARITY_COUNT,
            # No predefined split: the training dataset is the TEST-free train table, so Vertex's
            # default chronological auto-split is used for AutoML's internal validation. (A
            # predefined `splits` column can't be used here: Vertex requires the values
            # TRAIN/VALIDATION/TEST, but the train table has no TEST rows by design.) The backtest
            # stays honest -- AutoML never sees the TEST window, which we score via batch predict.
            "holiday_regions": self._holiday_regions(),
            "model_display_name": self.display_name,
            "model_labels": dict(RESOURCE_LABELS),
        }
        # quantiles are only valid with minimize-quantile-loss; a minimize-rmse run is point-only.
        if self._requests_quantiles():
            kwargs["quantiles"] = list(QUANTILES)
        return kwargs

    def validate_config(self) -> None:
        """Fail fast on the Vertex AutoML Forecasting column-role invariants we know about.

        These mirror the server-side ``create_training_pipeline`` validation we discovered on live
        runs. Checking them here means a regression is caught offline (unit tests) and before any
        billable API call -- not 4 minutes into a deployed pipeline. The list is the *known* rules;
        the live preflight (:func:`geaptimes.pipelines.submit.preflight_automl`) remains the
        catch-all for anything Vertex enforces that we haven't encoded yet.
        """
        data = self.cfg.data
        run = self.run_kwargs()
        specs = self._column_specs()
        target, time = data.target_column, data.time_column
        problems: list[str] = []
        # Vertex ties quantile output to the quantile-loss objective: quantiles may only be passed
        # with minimize-quantile-loss. run_kwargs() enforces this by only requesting quantiles for
        # that objective, so this guard should never fire -- it stays as a defensive invariant. A
        # minimize-rmse (point-only) run is valid and requests no quantiles.
        if run.get("quantiles") and self.params.optimization_objective != _QUANTILE_LOSS_OBJECTIVE:
            problems.append(
                f"optimization_objective must be {_QUANTILE_LOSS_OBJECTIVE!r} when quantiles are "
                f"requested (got {self.params.optimization_objective!r})"
            )
        if target not in run["unavailable_at_forecast_columns"]:
            problems.append(f"target {target!r} must be in unavailable_at_forecast_columns")
        if time not in run["available_at_forecast_columns"]:
            problems.append(f"time column {time!r} must be in available_at_forecast_columns")
        # Every feature/target column needs a transformation; the identifier must NOT have one
        # (Vertex rejects a transformation on a column with no time-dependency role).
        if data.series_column in specs:
            problems.append(
                f"series column {data.series_column!r} must not have a column_specs transformation"
            )
        role_columns = {
            target,
            time,
            *run["time_series_attribute_columns"],
            *run["available_at_forecast_columns"],
            *run["unavailable_at_forecast_columns"],
        }
        missing = sorted(column for column in role_columns if column not in specs)
        if missing:
            problems.append(f"columns missing a column_specs transformation: {missing}")
        if problems:
            msg = "invalid AutoML config:\n- " + "\n- ".join(problems)
            raise ValueError(msg)

    def batch_predict_kwargs(self) -> dict[str, Any]:
        """Kwargs for ``model.batch_predict`` against the infer table (BQ → BQ)."""
        dataset = f"{self.cfg.project.id}.{self.cfg.project.bq_dataset}"
        return {
            "job_display_name": f"{self.display_name}__predict",
            "bigquery_source": self._bq_uri("infer"),
            "bigquery_destination_prefix": f"bq://{dataset}",
            "instances_format": "bigquery",
            "predictions_format": "bigquery",
            "labels": dict(RESOURCE_LABELS),
        }

    # -- execution seam (injected; not run in Stage 2) --------------------------------------
    def _resolve_aiplatform(self) -> Any:  # noqa: ANN401 - external SDK module
        if self._aiplatform is None:
            from google.cloud import aiplatform  # noqa: PLC0415 - lazy cloud import

            self._aiplatform = aiplatform
        return self._aiplatform

    @property
    def model_reference(self) -> str:
        """Resource name of the trained Vertex ``Model`` (empty until ``fit()`` has run)."""
        return self.model.resource_name if self.model is not None else ""

    def attach_model(self, reference: str) -> None:
        """Resolve the trained Vertex ``Model`` by resource name so ``predict()`` skips training.

        Lets the infer step batch-predict against a model trained in a prior train step (or a prior
        run), so an inference-side failure costs only a re-predict, never a re-train.
        """
        aip = self._resolve_aiplatform()
        aip.init(project=self.cfg.project.id, location=self.cfg.project.region)
        self.model = aip.Model(reference)

    def fit(self) -> None:
        """Create a TimeSeriesDataset from the train table and launch managed training."""
        self.validate_config()
        aip = self._resolve_aiplatform()
        aip.init(project=self.cfg.project.id, location=self.cfg.project.region)
        self.dataset = aip.TimeSeriesDataset.create(
            display_name=self.display_name,
            bq_source=self._bq_uri("train"),
            labels=dict(RESOURCE_LABELS),
        )
        self.training_job = aip.AutoMLForecastingTrainingJob(**self.training_job_kwargs())
        logger.info("launching AutoML training job %s", self.display_name)
        self.model = self.training_job.run(
            dataset=self.dataset, sync=self._sync, **self.run_kwargs()
        )

    def predict(self) -> ForecastResult:
        """Batch-predict over the infer table and map results onto the standardized frame."""
        import pandas as pd  # noqa: PLC0415 - lazy heavy import

        raw = self._read_predictions()
        flat = self._flatten_automl_output(raw, pd)
        predictions = self._to_predictions(flat, pd)
        metadata: dict[str, Any] = {
            "job_display_name": self.display_name,
            "objective": self.params.optimization_objective,
        }
        # Independent cross-check: attach AutoML's own built-in eval (incl. RMSLE) when a trained
        # model is present. Absent for the offline-reader path (no model) -- see vertex_evaluation.
        vertex_eval = self.vertex_evaluation()
        if vertex_eval:
            metadata["vertex_model_evaluation"] = vertex_eval
        return ForecastResult(predictions=predictions, metadata=metadata)

    def vertex_evaluation(self) -> "dict[str, float] | None":
        """AutoML's built-in Vertex ``ModelEvaluation`` (MAE / RMSE / RMSLE), or ``None``.

        CAVEAT: these metrics are computed on Vertex AutoML's **own internal test split** -- NOT the
        shared 14-day holdout every backend is ranked on. They are an independent sanity check and
        the sole source of RMSLE, and must **never** be used as a ranking row. Best-effort: returns
        ``None`` (never raises) when the model is unattached, no evaluation exists yet, or the SDK
        surface differs, so a missing cross-check never fails the run.
        """
        if self.model is None:
            return None
        try:
            evaluations = list(self.model.list_model_evaluations())
        except Exception:  # noqa: BLE001 - the cross-check is best-effort, never fatal
            logger.warning("could not fetch Vertex model evaluation", exc_info=True)
            return None
        if not evaluations:
            return None
        metrics = getattr(evaluations[0], "metrics", None)
        if metrics is None or not hasattr(metrics, "get"):
            return None
        out: dict[str, float] = {}
        for short, vertex_key in _VERTEX_EVAL_KEYS.items():
            value = metrics.get(vertex_key)
            if value is not None:
                out[short] = float(value)
        return out or None

    def _read_predictions(self) -> "pd.DataFrame":
        """Submit batch prediction and return the raw predictions frame."""
        if self._prediction_reader is not None:
            return self._prediction_reader()
        if self.model is None:  # pragma: no cover - guard for unfitted live use
            msg = "AutoMLForecaster.predict() requires fit() (or an injected prediction_reader)"
            raise RuntimeError(msg)
        job = self.model.batch_predict(**self.batch_predict_kwargs())  # pragma: no cover - live
        return self._read_output_table(job)  # pragma: no cover - live only

    @staticmethod
    def _output_table_id(job: Any) -> str:  # noqa: ANN401 - external SDK job
        """Fully-qualified id of the table Vertex wrote the batch predictions to.

        Vertex auto-creates a *timestamped* ``predictions_<ts>`` table in the destination dataset;
        the exact name is read from ``output_info.bigquery_output_table`` (the ``_<ts>`` suffix is
        per-run, so it must never be hardcoded). The name is resolved from the job output, not user
        input.
        """
        info = job.output_info
        dataset = info.bigquery_output_dataset.removeprefix("bq://")
        return f"{dataset}.{info.bigquery_output_table}"

    def _read_output_table(self, job: Any) -> "pd.DataFrame":  # noqa: ANN401 - external SDK job
        """Read (and label) the BQ table Vertex wrote the batch predictions to."""
        from google.cloud import bigquery  # noqa: PLC0415 - lazy cloud import

        table_id = self._output_table_id(job)
        client = bigquery.Client(project=self.cfg.project.id)
        _label_bq_table(client, table_id)
        sql = f"SELECT * FROM `{table_id}`"  # noqa: S608
        return client.query(sql).to_dataframe()

    def _flatten_automl_output(self, raw: "pd.DataFrame", pd: Any) -> "pd.DataFrame":  # noqa: ANN401
        """Flatten Vertex's nested ``predicted_<target>`` struct to flat value + quantile columns.

        Already-flat frames (e.g. an injected ``prediction_reader``) pass through unchanged. The
        nested struct exposes ``value`` (point), ``quantile_values`` (the trained levels), and the
        parallel ``quantile_predictions``; we select the standardized :data:`QUANTILES` by matching
        levels. The exact field names are confirmed on the first live run (Stage 4).
        """
        data = self.cfg.data
        struct_col = f"predicted_{data.target_column}"
        if struct_col not in raw.columns:
            return raw

        records: list[dict[str, Any]] = []
        for _, row in raw.iterrows():
            struct = row[struct_col]
            record: dict[str, Any] = {
                data.series_column: row[data.series_column],
                data.time_column: row[data.time_column],
                _PREDICTED_VALUE_COLUMN: float(struct[_PREDICTED_VALUE_COLUMN]),
            }
            qvals = struct.get(_QUANTILE_VALUES_FIELD)
            qpreds = struct.get(_QUANTILE_PREDICTIONS_FIELD)
            if qvals is not None and len(qvals) and qpreds is not None:
                levels = [float(level) for level in qvals]
                preds = list(qpreds)
                for level in QUANTILES:
                    record[quantile_column(level)] = float(
                        preds[_match_quantile_index(levels, level)]
                    )
            else:
                # A minimize-rmse (point-only) run emits no quantile fields; fill qXX with NaN so
                # the standardized schema still holds and the scorer reports quantile_loss as NaN
                # (honest: no quantile forecast) rather than fabricating intervals from the point.
                for level in QUANTILES:
                    record[quantile_column(level)] = float("nan")
            records.append(record)
        return pd.DataFrame.from_records(records)

    def _to_predictions(self, raw: "pd.DataFrame", pd: Any) -> "pd.DataFrame":  # noqa: ANN401
        """Map the flattened batch-prediction frame onto :data:`PREDICTION_COLUMNS`.

        Expects series/time keys, a point ``value`` column, and one column per standardized
        quantile (``q10``..``q90``) — i.e. the output of :meth:`_flatten_automl_output`.
        """
        data = self.cfg.data
        out = pd.DataFrame()
        out[SERIES_COLUMN] = raw[data.series_column]
        out[DATE_COLUMN] = pd.to_datetime(raw[data.time_column]).dt.date
        out[FORECAST_COLUMN] = raw[_PREDICTED_VALUE_COLUMN].astype(float)
        for level in QUANTILES:
            out[quantile_column(level)] = raw[quantile_column(level)].astype(float)
        out[MODEL_COLUMN] = self.name
        out[HORIZON_STEP_COLUMN] = (
            out.groupby(SERIES_COLUMN)[DATE_COLUMN].rank(method="first").astype(int)
        )
        return out[PREDICTION_COLUMNS]
