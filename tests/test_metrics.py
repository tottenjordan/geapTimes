"""Offline tests for the point-metric helper and the Stage 5 standardized eval suite."""

import logging
import math

import pandas as pd
import pytest

from geaptimes.experiment.metrics import Evaluation, evaluate, horizon_metrics, point_metrics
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
            FORECAST_COLUMN: forecast,
            MODEL_COLUMN: "m",
        }
    )
    # Default: every qXX column mirrors the point forecast (so pinball loss == 0).
    for q in QUANTILES:
        col = quantile_column(q)
        frame[col] = (quantiles or {}).get(q, forecast)
    return frame


def _actuals(series: list[str], dates: list[str], target: list[float]) -> pd.DataFrame:
    return pd.DataFrame({SERIES_COL: series, TIME_COL: pd.to_datetime(dates), TARGET_COL: target})


def _metrics(preds: pd.DataFrame, actuals: pd.DataFrame) -> dict[str, float]:
    return point_metrics(
        preds, actuals, series_col=SERIES_COL, time_col=TIME_COL, target_col=TARGET_COL
    )


def _evaluate(preds: pd.DataFrame, actuals: pd.DataFrame) -> Evaluation:
    return evaluate(preds, actuals, series_col=SERIES_COL, time_col=TIME_COL, target_col=TARGET_COL)


# --- point_metrics (Stage 3, retained) -------------------------------------------------------


def test_exact_mae_and_rmse() -> None:
    preds = _preds(["s", "s"], ["2018-05-18", "2018-05-19"], [10.0, 12.0])
    actuals = _actuals(["s", "s"], ["2018-05-18", "2018-05-19"], [12.0, 12.0])
    # errors: -2, 0  -> mae = 1.0, rmse = sqrt(2)
    out = _metrics(preds, actuals)
    assert out["mae"] == 1.0
    assert out["rmse"] == pytest.approx(2**0.5)
    assert out["n_points"] == 2.0


def test_inner_join_counts_only_overlap() -> None:
    preds = _preds(["s", "s"], ["2018-05-18", "2018-05-19"], [10.0, 10.0])
    # actuals only cover one of the forecast dates
    actuals = _actuals(["s"], ["2018-05-18"], [10.0])
    out = _metrics(preds, actuals)
    assert out["n_points"] == 1.0
    assert out["mae"] == 0.0


def test_empty_overlap_raises() -> None:
    preds = _preds(["s"], ["2018-05-18"], [10.0])
    actuals = _actuals(["s"], ["2019-01-01"], [10.0])
    with pytest.raises(ValueError, match="no overlapping"):
        _metrics(preds, actuals)


# --- partial-overlap visibility (A3) -------------------------------------------------------


def test_partial_overlap_logs_warning(caplog: pytest.LogCaptureFixture) -> None:
    # two forecast dates, only one has a matching actual -> a prediction row is dropped.
    preds = _preds(["s", "s"], ["2018-05-18", "2018-05-19"], [10.0, 10.0])
    actuals = _actuals(["s"], ["2018-05-18"], [10.0])
    with caplog.at_level(logging.WARNING, logger="geaptimes.experiment.visualize"):
        out = _metrics(preds, actuals)
    assert out["n_points"] == 1.0
    assert "partial overlap" in caplog.text
    assert "1 predictions" in caplog.text  # one prediction row had no matching actual


def test_full_overlap_logs_no_warning(caplog: pytest.LogCaptureFixture) -> None:
    preds = _preds(["s", "s"], ["2018-05-18", "2018-05-19"], [10.0, 12.0])
    actuals = _actuals(["s", "s"], ["2018-05-18", "2018-05-19"], [12.0, 12.0])
    with caplog.at_level(logging.WARNING, logger="geaptimes.experiment.visualize"):
        _metrics(preds, actuals)
    assert "partial overlap" not in caplog.text


# --- evaluate (Stage 5 suite) --------------------------------------------------------------


def test_evaluate_superset_matches_point_metrics() -> None:
    preds = _preds(["s", "s"], ["2018-05-18", "2018-05-19"], [10.0, 12.0])
    actuals = _actuals(["s", "s"], ["2018-05-18", "2018-05-19"], [12.0, 12.0])
    point = _metrics(preds, actuals)
    full = _evaluate(preds, actuals)
    # mae / rmse / n_points are byte-for-byte the same as the minimal helper.
    assert full.mae == point["mae"]
    assert full.rmse == point["rmse"]
    assert full.n_points == point["n_points"]


def test_evaluate_smape_exact() -> None:
    # forecast 10 vs actual 12: |error|=2, denom=(12+10)/2=11 -> 2/11; second point perfect -> 0.
    preds = _preds(["s", "s"], ["2018-05-18", "2018-05-19"], [10.0, 12.0])
    actuals = _actuals(["s", "s"], ["2018-05-18", "2018-05-19"], [12.0, 12.0])
    out = _evaluate(preds, actuals)
    expected = ((2.0 / 11.0) + 0.0) / 2.0 * 100.0
    assert out.smape == pytest.approx(expected)


def test_evaluate_smape_guards_both_zero() -> None:
    # actual == forecast == 0 is a perfect prediction: contributes 0, not NaN.
    preds = _preds(["s"], ["2018-05-18"], [0.0])
    actuals = _actuals(["s"], ["2018-05-18"], [0.0])
    out = _evaluate(preds, actuals)
    assert out.smape == 0.0
    assert out.mae == 0.0


def test_evaluate_quantile_loss_zero_when_quantiles_match_actual() -> None:
    # Every qXX == actual -> pinball loss is exactly 0 across all quantiles.
    actual = [12.0, 12.0]
    preds = _preds(
        ["s", "s"],
        ["2018-05-18", "2018-05-19"],
        [12.0, 12.0],
        quantiles=dict.fromkeys(QUANTILES, actual),
    )
    actuals = _actuals(["s", "s"], ["2018-05-18", "2018-05-19"], actual)
    out = _evaluate(preds, actuals)
    assert out.quantile_loss == pytest.approx(0.0)


def test_evaluate_quantile_loss_exact() -> None:
    # Single point, actual=10. Each qXX over/under-predicts; pinball averaged across quantiles.
    actual = 10.0
    qpreds = {0.1: [8.0], 0.3: [9.0], 0.5: [10.0], 0.7: [11.0], 0.9: [13.0]}
    preds = _preds(["s"], ["2018-05-18"], [10.0], quantiles=qpreds)
    actuals = _actuals(["s"], ["2018-05-18"], [actual])
    out = _evaluate(preds, actuals)

    def pinball(q: float, pred: float) -> float:
        delta = actual - pred
        return max(q * delta, (q - 1.0) * delta)

    losses = [pinball(q, qpreds[q][0]) for q in QUANTILES]
    assert out.quantile_loss == pytest.approx(sum(losses) / len(losses))


def test_evaluate_pmae_and_prmse_exact() -> None:
    # actual 12,12 vs forecast 10,12 -> errors -2,0 ; |errors| 2,0 ; squared 4,0
    # pMAE  = sum|err| / sum(actual)      = 2 / 24
    # pRMSE = sqrt(mean(sq)) / mean(actual) = sqrt(2) / 12
    preds = _preds(["s", "s"], ["2018-05-18", "2018-05-19"], [10.0, 12.0])
    actuals = _actuals(["s", "s"], ["2018-05-18", "2018-05-19"], [12.0, 12.0])
    out = _evaluate(preds, actuals)
    assert out.pmae == pytest.approx(2.0 / 24.0)
    assert out.prmse == pytest.approx((2**0.5) / 12.0)


def test_evaluate_mape_and_mse_exact() -> None:
    # actual 12,12 vs forecast 10,12 -> errors -2,0 ; squared 4,0
    # MSE  = mean(4,0) = 2.0
    # MAPE = mean(|err|/actual) = mean(2/12, 0/12) = (1/6)/... = (0.16667 + 0)/2
    preds = _preds(["s", "s"], ["2018-05-18", "2018-05-19"], [10.0, 12.0])
    actuals = _actuals(["s", "s"], ["2018-05-18", "2018-05-19"], [12.0, 12.0])
    out = _evaluate(preds, actuals)
    assert out.mse == pytest.approx(2.0)
    assert out.mape == pytest.approx(((2.0 / 12.0) + 0.0) / 2.0)


def test_evaluate_mape_drops_zero_actual_points() -> None:
    # SAFE_DIVIDE semantics: the zero-actual point is dropped from the MAPE mean (not counted),
    # so MAPE is computed over 1 of the 2 points -- even though n_points stays 2.
    preds = _preds(["s", "s"], ["2018-05-18", "2018-05-19"], [10.0, 5.0])
    actuals = _actuals(["s", "s"], ["2018-05-18", "2018-05-19"], [12.0, 0.0])
    out = _evaluate(preds, actuals)
    assert out.n_points == 2.0
    assert out.mape == pytest.approx(2.0 / 12.0)  # only the actual=12 point contributes


def test_evaluate_normalized_metrics_nan_when_demand_zero() -> None:
    # all-zero actuals -> zero denominator; guarded like SAFE_DIVIDE, yields NaN (not inf/error).
    preds = _preds(["s"], ["2018-05-18"], [5.0])
    actuals = _actuals(["s"], ["2018-05-18"], [0.0])
    out = _evaluate(preds, actuals)
    assert math.isnan(out.pmae)
    assert math.isnan(out.prmse)
    assert math.isnan(out.mape)  # every point dropped by SAFE_DIVIDE -> no MAPE


def test_evaluate_per_series_breakdown() -> None:
    preds = _preds(
        ["a", "a", "b"],
        ["2018-05-18", "2018-05-19", "2018-05-18"],
        [10.0, 10.0, 20.0],
    )
    actuals = _actuals(
        ["a", "a", "b"],
        ["2018-05-18", "2018-05-19", "2018-05-18"],
        [12.0, 8.0, 20.0],
    )
    out = _evaluate(preds, actuals)
    per_series = {row["series"]: row for row in out.per_series}
    assert set(per_series) == {"a", "b"}
    # series "a": errors -2, +2 -> mae 2.0; series "b": perfect -> mae 0.0
    assert per_series["a"]["mae"] == pytest.approx(2.0)
    assert per_series["b"]["mae"] == 0.0
    assert per_series["a"]["n_points"] == 2.0
    assert per_series["b"]["n_points"] == 1.0


def test_evaluate_empty_overlap_raises() -> None:
    preds = _preds(["s"], ["2018-05-18"], [10.0])
    actuals = _actuals(["s"], ["2019-01-01"], [10.0])
    with pytest.raises(ValueError, match="no overlapping"):
        _evaluate(preds, actuals)


# --- horizon_metrics (WS-C per-horizon error curve) ----------------------------------------


def _preds_h(
    series: list[str],
    dates: list[str],
    horizon_steps: list[int],
    forecast: list[float],
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            SERIES_COLUMN: series,
            DATE_COLUMN: [d.date() for d in pd.to_datetime(dates)],
            HORIZON_STEP_COLUMN: horizon_steps,
            FORECAST_COLUMN: forecast,
            MODEL_COLUMN: "m",
        }
    )
    for q in QUANTILES:
        frame[quantile_column(q)] = forecast
    return frame


def _horizon(preds: pd.DataFrame, actuals: pd.DataFrame) -> list[dict[str, float]]:
    return horizon_metrics(
        preds, actuals, series_col=SERIES_COL, time_col=TIME_COL, target_col=TARGET_COL
    )


def test_horizon_metrics_one_row_per_step_with_exact_values() -> None:
    # step 1: forecast 10 vs actual 12 -> mae 2; step 2: perfect -> mae 0.
    preds = _preds_h(["s", "s"], ["2018-05-18", "2018-05-19"], [1, 2], [10.0, 12.0])
    actuals = _actuals(["s", "s"], ["2018-05-18", "2018-05-19"], [12.0, 12.0])
    rows = _horizon(preds, actuals)
    by_step = {int(row[HORIZON_STEP_COLUMN]): row for row in rows}
    assert set(by_step) == {1, 2}
    assert by_step[1]["mae"] == pytest.approx(2.0)
    assert by_step[1]["n_points"] == 1.0
    assert by_step[2]["mae"] == 0.0


def test_horizon_metrics_sorted_by_step() -> None:
    # steps supplied out of order; rows come back ascending by horizon_step.
    preds = _preds_h(
        ["s", "s", "s"],
        ["2018-05-20", "2018-05-18", "2018-05-19"],
        [3, 1, 2],
        [10.0, 10.0, 10.0],
    )
    actuals = _actuals(
        ["s", "s", "s"], ["2018-05-18", "2018-05-19", "2018-05-20"], [10.0, 10.0, 10.0]
    )
    steps = [int(row[HORIZON_STEP_COLUMN]) for row in _horizon(preds, actuals)]
    assert steps == [1, 2, 3]


def test_horizon_metrics_empty_overlap_raises() -> None:
    preds = _preds_h(["s"], ["2018-05-18"], [1], [10.0])
    actuals = _actuals(["s"], ["2019-01-01"], [10.0])
    with pytest.raises(ValueError, match="no overlapping"):
        _horizon(preds, actuals)
