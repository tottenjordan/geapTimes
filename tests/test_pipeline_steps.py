"""Offline tests for the pipeline step functions (fakes for all cloud seams)."""

from datetime import datetime

import numpy as np
import pandas as pd

from geaptimes.experiment.tracking import ExperimentTracker
from geaptimes.models.base import PREDICTION_COLUMNS, Forecaster, ForecastResult
from geaptimes.naming import config_fingerprint_hash
from geaptimes.pipelines import steps
from geaptimes.schemas import ExperimentConfig, ModelConfig

HORIZON = 3
CONTEXT = 32

BASE = {
    "project": {"id": "p", "gcs_bucket": "b", "bq_dataset": "ds", "region": "us-central1"},
    "forecast": {"horizon": HORIZON},
    "models": [
        {"name": "timesfm", "params": {"type": "timesfm", "context_len": CONTEXT}},
        {"name": "bqml_arima_xreg", "params": {"type": "bqml"}},
    ],
    "execution": {"experiment_name": "exp"},
}


def _cfg(**over: object) -> ExperimentConfig:
    return ExperimentConfig.model_validate({**BASE, **over})


def _frame(n_series: int = 2, days: int = 80) -> pd.DataFrame:
    dates = pd.date_range("2018-01-01", periods=days, freq="D")
    frames = []
    for s in range(n_series):
        df = pd.DataFrame(
            {
                "start_station_name": f"s{s}",
                "date": [d.date() for d in dates],
                "num_trips": np.arange(days, dtype=float) + s,
                "splits": "TRAIN",
            }
        )
        df.loc[df.index[-HORIZON:], "splits"] = "TEST"
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# -- ensure_source / ensure_prepped ---------------------------------------------------------------
def test_ensure_source_step_rebuilds_when_missing() -> None:
    seen: list[str] = []
    ref = steps.ensure_source_step(
        _cfg(),
        table_inspector=lambda _name: None,  # table does not exist
        query_runner=seen.append,
        row_counter=lambda _name: 42,
    )
    assert ref.name == "p.ds.citibike_daily_source__top25"
    assert ref.rows == 42
    assert len(seen) == 1
    assert "CREATE OR REPLACE TABLE" in seen[0]
    # the rebuild DDL stamps the current config fingerprint into the table description
    assert f'description="{config_fingerprint_hash(_cfg())}"' in seen[0]


def test_ensure_source_step_skips_when_current() -> None:
    seen: list[str] = []
    fingerprint = config_fingerprint_hash(_cfg())
    ref = steps.ensure_source_step(
        _cfg(),
        table_inspector=lambda _name: fingerprint,  # stored fingerprint matches -> skip
        query_runner=seen.append,
        row_counter=lambda _name: 9,
    )
    assert ref.name == "p.ds.citibike_daily_source__top25"
    assert ref.rows == 9
    assert seen == []  # no rebuild


def test_ensure_source_step_force_rebuilds_even_when_current() -> None:
    seen: list[str] = []
    fingerprint = config_fingerprint_hash(_cfg())
    steps.ensure_source_step(
        _cfg(),
        table_inspector=lambda _name: fingerprint,
        query_runner=seen.append,
        row_counter=lambda _name: 1,
        force=True,
    )
    assert len(seen) == 1  # force overrides the up-to-date guard


def test_ensure_prepped_step_rebuilds_from_source_when_stale() -> None:
    seen: list[str] = []
    ref = steps.ensure_prepped_step(
        _cfg(),
        table_inspector=lambda _name: "stale-fingerprint",  # differs -> rebuild
        query_runner=seen.append,
        row_counter=lambda _name: 100,
    )
    assert ref.name == "p.ds.citibike_daily_prepped__top25_h3_t14_v14"
    assert ref.rows == 100
    assert len(seen) == 1
    assert "AS splits" in seen[0]
    assert "FROM `p.ds.citibike_daily_source__top25`" in seen[0]


def test_ensure_prepped_step_skips_when_current() -> None:
    seen: list[str] = []
    ref = steps.ensure_prepped_step(
        _cfg(),
        table_inspector=lambda _name: config_fingerprint_hash(_cfg()),
        query_runner=seen.append,
        row_counter=lambda _name: 5,
    )
    assert ref.rows == 5
    assert seen == []


# -- build_tables ---------------------------------------------------------------------------------
def test_build_tables_step_runs_train_and_infer() -> None:
    seen: list[str] = []
    refs = steps.build_tables_step(
        _cfg(), query_runner=seen.append, row_counter=lambda name: 7 if "train" in name else 3
    )
    assert refs["train"].name == "p.ds.citibike_daily_train__top25_h3_t14_v14"
    assert refs["infer"].name == "p.ds.citibike_daily_infer__top25_h3_t14_v14"
    assert "prepped" not in refs  # prepped is produced upstream by ensure_prepped_step
    assert refs["train"].rows == 7
    assert refs["infer"].rows == 3
    assert len(seen) == 2
    assert "CREATE OR REPLACE TABLE" in seen[0]
    assert "splits != 'TEST'" in seen[0]
    assert "splits = 'TEST'" in seen[1]


# -- series_contexts / responses_to_frame ---------------------------------------------------------
def test_series_contexts_excludes_test_and_truncates() -> None:
    cfg = _cfg()
    series_ids, contexts, last_dates = steps.series_contexts(_frame(n_series=2, days=80), cfg)
    assert series_ids == ["s0", "s1"]
    assert all(len(c) == CONTEXT for c in contexts)  # truncated to context_len
    # last non-TEST date = day (80 - HORIZON) -> 2018-01-01 + (80-3-1) days
    assert last_dates[0] == pd.Timestamp("2018-01-01") + pd.Timedelta(days=80 - HORIZON - 1)


def test_responses_to_frame_maps_by_series() -> None:
    last = pd.Timestamp("2018-03-01")
    responses = [
        {
            "series_id": "s0",
            "horizon": HORIZON,
            "forecast": [1.0, 2.0, 3.0],
            "q10": [0.5, 1.5, 2.5],
            "q30": [0.7, 1.7, 2.7],
            "q50": [1.0, 2.0, 3.0],
            "q70": [1.2, 2.2, 3.2],
            "q90": [1.5, 2.5, 3.5],
        }
    ]
    frame = steps.responses_to_frame(responses, {"s0": last}, model_name="timesfm")
    assert list(frame.columns) == PREDICTION_COLUMNS
    assert len(frame) == HORIZON
    assert frame.iloc[0]["date"] == (last + pd.Timedelta(days=1)).date()
    assert frame.iloc[0]["forecast"] == 1.0
    assert frame.iloc[-1]["q90"] == 3.5


# -- train / infer --------------------------------------------------------------------------------
class _FakeForecaster(Forecaster):
    def __init__(
        self, model_cfg: ModelConfig, cfg: ExperimentConfig, predictions: pd.DataFrame
    ) -> None:
        super().__init__(model_cfg, cfg)
        self._predictions = predictions
        self.fitted = False
        self.attached: str | None = None

    def fit(self) -> None:
        self.fitted = True

    @property
    def model_reference(self) -> str:
        return f"ref-{self.name}"

    def attach_model(self, reference: str) -> None:
        self.attached = reference

    def predict(self) -> ForecastResult:
        return ForecastResult(predictions=self._predictions, metadata={"backend": self.name})


class _TrackingAip:
    """Records the Vertex experiment lifecycle calls the tracker makes."""

    def __init__(self) -> None:
        self.params: list[dict] = []
        self.metrics: list[dict] = []
        self.calls: list[tuple] = []
        self.time_series: list[tuple[dict, int]] = []

    def init(self, **kw: object) -> None:
        self.calls.append(("init", kw))

    def start_run(self, name: str) -> None:
        self.calls.append(("start_run", name))

    def end_run(self) -> None:
        self.calls.append(("end_run",))

    def log_params(self, params: dict) -> None:
        self.params.append(params)

    def log_metrics(self, metrics: dict) -> None:
        self.metrics.append(metrics)

    def log_time_series_metrics(self, metrics: dict, step: int | None = None) -> None:
        self.time_series.append((metrics, step))


def _predictions_frame() -> pd.DataFrame:
    rows = [
        {
            "series": "s0",
            "date": (pd.Timestamp("2018-03-18") + pd.Timedelta(days=step)).date(),
            "horizon_step": step + 1,
            "forecast": 10.0 + step,
            "q10": 9.0,
            "q30": 9.5,
            "q50": 10.0,
            "q70": 10.5,
            "q90": 11.0,
            "model": "bqml_arima_xreg",
        }
        for step in range(HORIZON)
    ]
    return pd.DataFrame(rows, columns=PREDICTION_COLUMNS)


def _actuals_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "start_station_name": ["s0"] * HORIZON,
            "date": [
                (pd.Timestamp("2018-03-18") + pd.Timedelta(days=s)).date() for s in range(HORIZON)
            ],
            "num_trips": [10.0, 12.0, 12.0],
        }
    )


def test_train_backend_step_fits_and_returns_reference() -> None:
    cfg = _cfg()
    fake = _FakeForecaster(cfg.models[1], cfg, _predictions_frame())
    ref = steps.train_backend_step(cfg, "bqml_arima_xreg", forecaster=fake)
    assert fake.fitted is True
    assert ref == "ref-bqml_arima_xreg"  # the model handle passed on to the infer step


def test_infer_backend_step_attaches_reference_and_predicts() -> None:
    cfg = _cfg()
    fake = _FakeForecaster(cfg.models[1], cfg, _predictions_frame())
    result = steps.infer_backend_step(
        cfg, "bqml_arima_xreg", "ref-bqml_arima_xreg", forecaster=fake
    )
    # attach_model is called with the reference (so a failed infer re-uses the trained model), and
    # the trained model is NOT re-fit in the infer pod.
    assert fake.attached == "ref-bqml_arima_xreg"
    assert fake.fitted is False
    # Returns the full ForecastResult (predictions + backend metadata) so AutoML's Vertex eval can
    # ride along on the predictions artifact for the scorer.
    assert list(result.predictions.columns) == PREDICTION_COLUMNS
    assert len(result.predictions) == HORIZON


# -- serving steps via a fake aiplatform ----------------------------------------------------------
class _FakeModel:
    def __init__(self, resource_name: str = "projects/x/models/m") -> None:
        self.resource_name = resource_name
        self.deployed: dict | None = None
        self.batch_kwargs: dict | None = None
        self.deleted = False

    def deploy(self, **kw: object) -> object:
        self.deployed = kw
        return kw.get("endpoint")

    def batch_predict(self, **kw: object) -> str:
        self.batch_kwargs = kw
        return "BATCH_JOB"

    def delete(self) -> None:
        self.deleted = True


class _FakeEndpoint:
    def __init__(self, resource_name: str = "projects/x/endpoints/e") -> None:
        self.resource_name = resource_name
        self.display_name = ""
        self.undeployed = False
        self.deleted = False
        self.predict_instances: list | None = None

    def predict(self, *, instances: list) -> object:
        self.predict_instances = instances
        preds = [
            {
                "series_id": inst["series_id"],
                "horizon": HORIZON,
                "forecast": [1.0, 2.0, 3.0],
                "q10": [0.5, 1.5, 2.5],
                "q30": [0.7, 1.7, 2.7],
                "q50": [1.0, 2.0, 3.0],
                "q70": [1.2, 2.2, 3.2],
                "q90": [1.5, 2.5, 3.5],
            }
            for inst in instances
        ]
        return type("P", (), {"predictions": preds})()

    def undeploy_all(self) -> None:
        self.undeployed = True

    def delete(self) -> None:
        self.deleted = True


class _FakeAip:
    def __init__(self) -> None:  # noqa: C901 - nested fake SDK classes mirror the aiplatform API
        self.init_kwargs: dict | None = None
        self.upload_kwargs: dict | None = None
        self.create_kwargs: dict | None = None
        self.endpoint_list_filter: str | None = None
        self.model_list_filter: str | None = None
        self.model = _FakeModel()
        self.endpoint = _FakeEndpoint()
        outer = self

        class Model:
            def __init__(self, resource_name: str) -> None:
                self.resource_name = resource_name

            def deploy(self, **kw: object) -> object:
                return outer.model.deploy(**kw)

            def batch_predict(self, **kw: object) -> str:
                return outer.model.batch_predict(**kw)

            def delete(self) -> None:
                outer.model.delete()

            @staticmethod
            def upload(**kw: object) -> _FakeModel:
                outer.upload_kwargs = kw
                return outer.model

            @staticmethod
            def list(*, filter: str) -> list[_FakeModel]:  # noqa: A002 - mirrors aiplatform API
                outer.model_list_filter = filter
                return [outer.model]

        class Endpoint:
            def __init__(self, resource_name: str) -> None:
                outer.endpoint.resource_name = resource_name

            def predict(self, *, instances: list) -> object:
                return outer.endpoint.predict(instances=instances)

            def undeploy_all(self) -> None:
                outer.endpoint.undeploy_all()

            def delete(self) -> None:
                outer.endpoint.delete()

            @staticmethod
            def create(**kw: object) -> _FakeEndpoint:
                outer.create_kwargs = kw
                outer.endpoint.display_name = str(kw.get("display_name", ""))
                return outer.endpoint

            @staticmethod
            def list(*, filter: str) -> list[_FakeEndpoint]:  # noqa: A002 - mirrors aiplatform API
                outer.endpoint_list_filter = filter
                return [outer.endpoint]

        self.Model = Model
        self.Endpoint = Endpoint

    def init(self, **kw: object) -> None:
        self.init_kwargs = kw


def test_endpoint_predict_step_builds_frame() -> None:
    aip = _FakeAip()
    frame = steps.endpoint_predict_step(
        _cfg(),
        "projects/x/endpoints/e",
        aiplatform=aip,
        frame_loader=lambda _c: _frame(n_series=2, days=80),
    )
    assert list(frame.columns) == PREDICTION_COLUMNS
    assert len(frame) == 2 * HORIZON  # 2 series x horizon
    assert aip.endpoint.predict_instances is not None
    assert {row["series_id"] for row in aip.endpoint.predict_instances} == {"s0", "s1"}


def test_batch_predict_timesfm_step_builds_frame() -> None:
    aip = _FakeAip()

    def reader(_job: object) -> list[dict]:
        return [
            {
                "series_id": "s0",
                "horizon": HORIZON,
                "forecast": [1.0, 2.0, 3.0],
                "q10": [0.5, 1.5, 2.5],
                "q30": [0.7, 1.7, 2.7],
                "q50": [1.0, 2.0, 3.0],
                "q70": [1.2, 2.2, 3.2],
                "q90": [1.5, 2.5, 3.5],
            }
        ]

    frame = steps.batch_predict_timesfm_step(
        _cfg(),
        "projects/x/models/m",
        aiplatform=aip,
        frame_loader=lambda _c: _frame(n_series=1, days=80),
        instances_writer=lambda _c, _inst: "gs://b/instances.jsonl",
        predictions_reader=reader,
    )
    assert list(frame.columns) == PREDICTION_COLUMNS
    assert len(frame) == HORIZON
    batch_kwargs = aip.model.batch_kwargs
    assert batch_kwargs is not None
    assert batch_kwargs["gcs_source"] == "gs://b/instances.jsonl"
    assert batch_kwargs["predictions_format"] == "jsonl"


def test_teardown_serving_step_tears_down_by_display_name() -> None:
    aip = _FakeAip()
    steps.teardown_serving_step(_cfg(), aiplatform=aip)
    assert aip.endpoint.undeployed is True
    assert aip.endpoint.deleted is True
    assert aip.model.deleted is True
    assert aip.endpoint_list_filter == 'display_name="timesfm-endpoint__top25_h3_t14_v14"'
    assert aip.model_list_filter == 'display_name="timesfm__top25_h3_t14_v14"'


def test_teardown_serving_step_can_keep_model() -> None:
    aip = _FakeAip()
    steps.teardown_serving_step(_cfg(), delete_model=False, aiplatform=aip)
    assert aip.endpoint.deleted is True
    assert aip.model.deleted is False
    assert aip.model_list_filter is None  # never listed models


# -- warm-endpoint reuse: digest + lookup + teardown guard ----------------------------------------
class _LabeledResource:
    """A fake endpoint/model exposing labels + delete (and deployed models, for endpoints)."""

    def __init__(self, resource_name: str, labels: dict[str, str], *, deployed: int = 0) -> None:
        self.resource_name = resource_name
        self.labels = labels
        self._deployed = deployed
        self.undeployed = False
        self.deleted = False

    def list_models(self) -> list[object]:
        return [object()] * self._deployed

    def undeploy_all(self) -> None:
        self.undeployed = True

    def delete(self) -> None:
        self.deleted = True


class _ReuseAip:
    """A fake aiplatform whose Endpoint/Model lists return preset labeled resources."""

    def __init__(
        self, endpoints: list[_LabeledResource], models: list[_LabeledResource] | None = None
    ) -> None:
        self.endpoint_filter: str | None = None
        self.model_filter: str | None = None
        outer = self

        class Endpoint:
            @staticmethod
            def list(*, filter: str) -> list[_LabeledResource]:  # noqa: A002 - mirrors the SDK
                outer.endpoint_filter = filter
                return endpoints

        class Model:
            @staticmethod
            def list(*, filter: str) -> list[_LabeledResource]:  # noqa: A002 - mirrors the SDK
                outer.model_filter = filter
                return models or []

        self.Endpoint = Endpoint
        self.Model = Model

    def init(self, **_kw: object) -> None:
        pass


def test_resolve_image_digest_step_runs_gcloud_and_strips() -> None:
    seen: list[list[str]] = []

    def runner(args: list[str]) -> str:
        seen.append(args)
        return "sha256:deadbeef\n"

    digest = steps.resolve_image_digest_step(_cfg(), runner=runner)
    assert digest == "sha256:deadbeef"  # trailing newline stripped
    # the runtime image URI is the describe target
    assert any("geaptimes-runtime:latest" in arg for arg in seen[0])
    assert "describe" in seen[0]


def test_find_reusable_endpoint_step_returns_in_service_match() -> None:
    aip = _ReuseAip(
        endpoints=[_LabeledResource("projects/x/endpoints/warm", {"keep": "true"}, deployed=1)]
    )
    found = steps.find_reusable_endpoint_step(_cfg(), "feedface", aiplatform=aip)
    assert found == "projects/x/endpoints/warm"
    # looked up by the fingerprint + solution labels
    filt = aip.endpoint_filter or ""
    assert 'labels.fingerprint="feedface"' in filt
    assert "labels.solution=" in filt


def test_find_reusable_endpoint_step_skips_endpoint_without_deployed_model() -> None:
    aip = _ReuseAip(
        endpoints=[_LabeledResource("projects/x/endpoints/empty", {"keep": "true"}, deployed=0)]
    )
    assert steps.find_reusable_endpoint_step(_cfg(), "feedface", aiplatform=aip) == ""


def test_find_reusable_endpoint_step_returns_empty_when_none() -> None:
    aip = _ReuseAip(endpoints=[])
    assert steps.find_reusable_endpoint_step(_cfg(), "feedface", aiplatform=aip) == ""


def test_teardown_guard_skips_kept_warm_endpoint() -> None:
    warm = _LabeledResource("projects/x/endpoints/warm", {"keep": "true"}, deployed=1)
    transient = _LabeledResource("projects/x/endpoints/transient", {"keep": "false"}, deployed=1)
    aip = _ReuseAip(endpoints=[warm, transient], models=[])
    steps.teardown_serving_step(_cfg(), delete_model=False, aiplatform=aip)
    assert warm.deleted is False  # guard: a shared warm endpoint is never torn down
    assert warm.undeployed is False
    assert transient.deleted is True  # the run's own transient endpoint is torn down


def test_teardown_guard_skips_kept_warm_model() -> None:
    warm_model = _LabeledResource("projects/x/models/warm", {"keep": "true"})
    transient_model = _LabeledResource("projects/x/models/transient", {"keep": "false"})
    aip = _ReuseAip(endpoints=[], models=[warm_model, transient_model])
    steps.teardown_serving_step(_cfg(), aiplatform=aip)
    assert warm_model.deleted is False
    assert transient_model.deleted is True


# -- score_and_track (shared scorer for every backend) --------------------------------------------
def test_score_and_track_step_scores_and_tracks_served_backend() -> None:
    cfg = _cfg()
    aip = _TrackingAip()
    writes: list[tuple[str, str]] = []
    tracker = ExperimentTracker(
        cfg, aiplatform=aip, artifact_sink=lambda uri, text: writes.append((uri, text))
    )
    out = steps.score_and_track_step(
        cfg,
        "timesfm",
        _predictions_frame(),
        actuals_loader=lambda _c: _actuals_frame(),
        tracker=tracker,
        now=lambda: datetime(2018, 3, 18, 12, 0, 0),  # noqa: DTZ001 - fixed clock for test
    )
    assert out.record.model == "timesfm"
    assert out.record.metrics["n_points"] == HORIZON
    assert out.record.artifact_uri.startswith("gs://b/experiments/")
    # backend is derived from the model config (params.type), uniform across every backend.
    assert aip.params[0]["backend"] == "timesfm"
    assert aip.params[0]["model"] == "timesfm"
    assert len(writes) == 2  # config.json + predictions.csv


def test_score_and_track_step_logs_in_process_backend_params() -> None:
    cfg = _cfg()
    aip = _TrackingAip()
    tracker = ExperimentTracker(cfg, aiplatform=aip, artifact_sink=lambda _uri, _text: None)
    out = steps.score_and_track_step(
        cfg,
        "bqml_arima_xreg",
        _predictions_frame(),
        actuals_loader=lambda _c: _actuals_frame(),
        tracker=tracker,
        now=lambda: datetime(2018, 3, 18, 12, 0, 0),  # noqa: DTZ001 - fixed clock for test
    )
    assert out.record.model == "bqml_arima_xreg"
    assert aip.params[0]["backend"] == "bqml"  # from model_cfg.params.type


def test_score_and_track_step_logs_per_horizon_curve_when_tensorboard_set() -> None:
    cfg = _cfg(execution={"experiment_name": "exp", "experiment_tensorboard": "tb-res"})
    aip = _TrackingAip()
    tracker = ExperimentTracker(cfg, aiplatform=aip, artifact_sink=lambda _uri, _text: None)
    steps.score_and_track_step(
        cfg,
        "bqml_arima_xreg",
        _predictions_frame(),
        actuals_loader=lambda _c: _actuals_frame(),
        tracker=tracker,
        now=lambda: datetime(2018, 3, 18, 12, 0, 0),  # noqa: DTZ001 - fixed clock for test
    )
    # one time-series point per horizon step, logged at ascending integer steps.
    steps_logged = [step for _metrics, step in aip.time_series]
    assert steps_logged == [1, 2, 3]
    assert all("mae" in metrics for metrics, _step in aip.time_series)


def test_score_and_track_step_skips_per_horizon_curve_without_tensorboard() -> None:
    cfg = _cfg()  # no experiment_tensorboard -> scalar metrics only
    aip = _TrackingAip()
    tracker = ExperimentTracker(cfg, aiplatform=aip, artifact_sink=lambda _uri, _text: None)
    steps.score_and_track_step(
        cfg,
        "bqml_arima_xreg",
        _predictions_frame(),
        actuals_loader=lambda _c: _actuals_frame(),
        tracker=tracker,
        now=lambda: datetime(2018, 3, 18, 12, 0, 0),  # noqa: DTZ001 - fixed clock for test
    )
    assert aip.time_series == []


def test_score_and_track_step_logs_vertex_eval_namespaced() -> None:
    cfg = _cfg()
    aip = _TrackingAip()
    tracker = ExperimentTracker(cfg, aiplatform=aip, artifact_sink=lambda _uri, _text: None)
    out = steps.score_and_track_step(
        cfg,
        "automl",
        _predictions_frame(),
        actuals_loader=lambda _c: _actuals_frame(),
        tracker=tracker,
        now=lambda: datetime(2018, 3, 18, 12, 0, 0),  # noqa: DTZ001 - fixed clock for test
        vertex_eval={"mae": 1.5, "rmse": 2.0, "rmsle": 0.3},
    )
    # The internal-split cross-check is logged under a vertex_eval_* namespace (never colliding with
    # the holdout mae/rmse) and stashed on the record -- but never enters the ranking metrics.
    logged = {k: v for m in aip.metrics for k, v in m.items()}
    assert logged["vertex_eval_rmsle"] == 0.3
    assert "vertex_eval_mae" in logged
    assert out.record.metadata["vertex_model_evaluation"]["rmsle"] == 0.3
    assert "vertex_eval_mae" not in out.record.metrics  # ranking metrics stay clean


# -- render report --------------------------------------------------------------------------------
def test_render_report_step_builds_self_contained_html() -> None:
    cfg = _cfg()
    html = steps.render_report_step(
        cfg,
        "bqml_arima_xreg",
        _predictions_frame(),
        actuals_loader=lambda _c: _actuals_frame(),
    )
    # Built over the same injected TEST actuals the scorer uses; a self-contained HTML report with
    # the fan + residual figures (plotly.js inlined, no CDN) and the backend name in the title.
    assert "bqml_arima_xreg" in html
    assert html.count('class="plotly-graph-div"') == 2  # fan chart + residual diagnostics
    assert 'src="https://cdn.plot.ly' not in html


def test_render_report_step_annotates_vertex_eval_as_internal_split() -> None:
    cfg = _cfg()
    html = steps.render_report_step(
        cfg,
        "automl",
        _predictions_frame(),
        actuals_loader=lambda _c: _actuals_frame(),
        vertex_eval={"mae": 1.5, "rmse": 2.0, "rmsle": 0.3},
    )
    # The annotation is clearly labelled as Vertex's own internal split, not the shared holdout.
    assert "internal-split" in html
    assert "RMSLE=0.30" in html


# -- compare --------------------------------------------------------------------------------------
def test_compare_step_ranks_by_rmse_then_mae() -> None:
    results = [
        ("timesfm", {"mae": 80.0, "rmse": 110.0}),
        ("bqml_arima_xreg", {"mae": 77.0, "rmse": 101.0}),
        ("automl", {"mae": 70.0, "rmse": 101.0}),
    ]
    comparison = steps.compare_step(results)
    # bqml and automl tie on rmse (101); automl wins on lower mae
    assert comparison.winner == "automl"
    assert [r["model"] for r in comparison.ranking] == ["automl", "bqml_arima_xreg", "timesfm"]
