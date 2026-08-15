"""Offline tests for the shared join + plotly figure builders (assert structure, no render)."""

import pandas as pd
import plotly.graph_objects as go
import pytest

from geaptimes.experiment.comparison import rank_backends
from geaptimes.experiment.visualize import (
    ACTUAL_COLUMN,
    fan_chart,
    figures_to_html,
    merge_predictions_actuals,
    metric_bar_chart,
    residual_diagnostics,
)
from geaptimes.models.base import (
    DATE_COLUMN,
    FORECAST_COLUMN,
    HORIZON_STEP_COLUMN,
    MODEL_COLUMN,
    QUANTILES,
    SERIES_COLUMN,
    quantile_column,
)

SERIES_COL = "start_station_name"
TIME_COL = "date"
TARGET_COL = "num_trips"


def _preds(
    series: list[str],
    dates: list[str],
    forecast: list[float],
    quantiles: dict[float, list[float]] | None = None,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            SERIES_COLUMN: series,
            DATE_COLUMN: [d.date() for d in pd.to_datetime(dates)],
            HORIZON_STEP_COLUMN: list(range(1, len(series) + 1)),
            FORECAST_COLUMN: forecast,
            MODEL_COLUMN: "m",
        }
    )
    for q in QUANTILES:
        frame[quantile_column(q)] = (quantiles or {}).get(q, forecast)
    return frame


def _actuals(series: list[str], dates: list[str], target: list[float]) -> pd.DataFrame:
    return pd.DataFrame({SERIES_COL: series, TIME_COL: pd.to_datetime(dates), TARGET_COL: target})


# --- merge_predictions_actuals -------------------------------------------------------------


def test_merge_inner_join_and_columns() -> None:
    preds = _preds(["s", "s"], ["2018-05-18", "2018-05-19"], [10.0, 12.0])
    actuals = _actuals(["s", "s"], ["2018-05-18", "2018-05-19"], [11.0, 12.0])
    merged = merge_predictions_actuals(
        preds, actuals, series_col=SERIES_COL, time_col=TIME_COL, target_col=TARGET_COL
    )
    assert len(merged) == 2
    # Default value_cols auto-detects horizon_step + forecast + every qXX present.
    for col in (SERIES_COLUMN, DATE_COLUMN, HORIZON_STEP_COLUMN, FORECAST_COLUMN, ACTUAL_COLUMN):
        assert col in merged.columns
    for q in QUANTILES:
        assert quantile_column(q) in merged.columns
    assert merged[ACTUAL_COLUMN].tolist() == [11.0, 12.0]


def test_merge_respects_explicit_value_cols() -> None:
    preds = _preds(["s"], ["2018-05-18"], [10.0])
    actuals = _actuals(["s"], ["2018-05-18"], [11.0])
    merged = merge_predictions_actuals(
        preds,
        actuals,
        series_col=SERIES_COL,
        time_col=TIME_COL,
        target_col=TARGET_COL,
        value_cols=[FORECAST_COLUMN],
    )
    assert quantile_column(0.1) not in merged.columns
    assert set(merged.columns) == {SERIES_COLUMN, DATE_COLUMN, FORECAST_COLUMN, ACTUAL_COLUMN}


def test_merge_empty_overlap_raises() -> None:
    preds = _preds(["s"], ["2018-05-18"], [10.0])
    actuals = _actuals(["s"], ["2019-01-01"], [10.0])
    with pytest.raises(ValueError, match="no overlapping"):
        merge_predictions_actuals(
            preds, actuals, series_col=SERIES_COL, time_col=TIME_COL, target_col=TARGET_COL
        )


# --- fan_chart -----------------------------------------------------------------------------


def _merged(*, quantiles: bool = True) -> pd.DataFrame:
    preds = _preds(
        ["s", "s"],
        ["2018-05-18", "2018-05-19"],
        [10.0, 12.0],
        quantiles={lvl: [8.0, 9.0] for lvl in QUANTILES} if quantiles else {},
    )
    if not quantiles:
        preds = preds.drop(columns=[quantile_column(lvl) for lvl in QUANTILES])
    actuals = _actuals(["s", "s"], ["2018-05-18", "2018-05-19"], [11.0, 13.0])
    value_cols = None if quantiles else [FORECAST_COLUMN]
    return merge_predictions_actuals(
        preds,
        actuals,
        series_col=SERIES_COL,
        time_col=TIME_COL,
        target_col=TARGET_COL,
        value_cols=value_cols,
    )


def test_fan_chart_returns_figure_with_bands() -> None:
    fig = fan_chart(_merged(quantiles=True))
    assert isinstance(fig, go.Figure)
    names = {t.name for t in fig.data}
    # two shaded bands + forecast + actual (band lower bounds are unnamed-in-legend but present).
    assert "forecast" in names
    assert "actual" in names
    assert "q10-q90" in names
    assert "q30-q70" in names


def test_fan_chart_point_only_no_bands() -> None:
    fig = fan_chart(_merged(quantiles=False))
    names = {t.name for t in fig.data}
    assert "forecast" in names
    assert "actual" in names
    assert "q10-q90" not in names


def test_fan_chart_selects_series() -> None:
    preds = _preds(["a", "b"], ["2018-05-18", "2018-05-18"], [10.0, 20.0])
    actuals = _actuals(["a", "b"], ["2018-05-18", "2018-05-18"], [11.0, 21.0])
    merged = merge_predictions_actuals(
        preds, actuals, series_col=SERIES_COL, time_col=TIME_COL, target_col=TARGET_COL
    )
    fig = fan_chart(merged, series="b")
    assert "b" in fig.layout.title.text


# --- residual_diagnostics ------------------------------------------------------------------


def test_residual_diagnostics_annotates_bias() -> None:
    # forecast under actual on both points: mean signed error negative, 100% under-predicted.
    merged = _merged(quantiles=True)  # forecast [10,12] vs actual [11,13]
    fig = residual_diagnostics(merged)
    assert isinstance(fig, go.Figure)
    title = fig.layout.title.text
    assert "mean signed error -1.00" in title
    assert "100.0% under-predicted" in title


# --- metric_bar_chart ----------------------------------------------------------------------


def test_metric_bar_chart_one_trace_per_metric() -> None:
    comparison = rank_backends(
        [
            (
                "timesfm",
                {"mae": 1.0, "rmse": 2.0, "smape": 3.0, "quantile_loss": 4.0, "n_points": 2},
            ),
            (
                "automl",
                {"mae": 5.0, "rmse": 6.0, "smape": 7.0, "quantile_loss": 8.0, "n_points": 2},
            ),
        ]
    )
    fig = metric_bar_chart(comparison)
    assert isinstance(fig, go.Figure)
    # one grouped-bar trace per ranking metric.
    assert {t.name for t in fig.data} == {"mae", "rmse", "smape", "quantile_loss"}
    assert fig.layout.barmode == "group"


# --- figures_to_html -----------------------------------------------------------------------


def test_figures_to_html_self_contained() -> None:
    html = figures_to_html("My Report", [fan_chart(_merged())])
    assert "My Report" in html
    assert 'class="plotly-graph-div"' in html
    # plotly.js is inlined, not loaded from a CDN <script src=...>, so it renders offline behind
    # VPC-SC. (The inlined bundle itself mentions "cdn.plot.ly" as a config default, so assert on
    # the absence of an actual CDN *script src* rather than the bare substring.)
    assert 'src="https://cdn.plot.ly' not in html
    # The multi-megabyte bundle is embedded (single-figure report is ~4.8 MB).
    assert len(html) > 1_000_000


def test_figures_to_html_inlines_plotly_once() -> None:
    one = figures_to_html("R", [fan_chart(_merged())])
    two = figures_to_html("R", [fan_chart(_merged()), residual_diagnostics(_merged())])
    # Both figures render (one graph div each)...
    assert one.count('class="plotly-graph-div"') == 1
    assert two.count('class="plotly-graph-div"') == 2
    # ...but the ~4.8 MB library body is inlined only once: the second figure adds only its own
    # small payload, nowhere near another full bundle.
    assert len(two) - len(one) < 500_000
