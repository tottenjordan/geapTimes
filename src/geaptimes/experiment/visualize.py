"""Shared plotly visualization helpers for forecasts, residuals, and cross-backend comparison.

These are pure functions with no display side effects: each returns a plotly ``go.Figure`` (or, for
:func:`figures_to_html`, a self-contained HTML string), so they compose the same way whether called
from a notebook, the offline runner, or an in-pipeline render component that writes a
``dsl.HTML`` artifact.

The charts are the ones that would have surfaced AutoML's median-underprediction bias at a glance:
:func:`fan_chart` overlays the forecast + quantile bands on the actuals, and
:func:`residual_diagnostics` annotates the **mean signed error** and **% under-predicted** directly
on a forecast-vs-actual scatter.

The (series, date) inner-join that pairs standardized predictions with config-named actuals lives
here in :func:`merge_predictions_actuals` and is reused by :mod:`geaptimes.experiment.metrics`, so
visualization and scoring share one join by construction (no drift between what is charted and what
is scored). ``plotly`` is imported lazily inside each figure builder so importing this module (e.g.
from ``metrics``) stays cheap.
"""

from typing import TYPE_CHECKING

from geaptimes.experiment.comparison import RANKING_METRICS
from geaptimes.models.base import (
    DATE_COLUMN,
    FORECAST_COLUMN,
    HORIZON_STEP_COLUMN,
    QUANTILE_COLUMNS,
    SERIES_COLUMN,
    quantile_column,
)
from geaptimes.utils.logger import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd
    import plotly.graph_objects as go

    from geaptimes.experiment.comparison import Comparison

logger = get_logger(__name__)

# Column name for the joined-in ground-truth series in the merged frame.
ACTUAL_COLUMN = "actual"


def merge_predictions_actuals(  # noqa: PLR0913 - predictions + actuals + 3 config columns + selector
    predictions: "pd.DataFrame",
    actuals: "pd.DataFrame",
    *,
    series_col: str,
    time_col: str,
    target_col: str,
    value_cols: "list[str] | None" = None,
) -> "pd.DataFrame":
    """Inner-join standardized predictions to config-named actuals on (series, date).

    Selects ``[series, date, *value_cols]`` from ``predictions`` (``value_cols`` defaults to every
    standardized prediction column present — ``horizon_step``, ``forecast``, and the ``qXX``
    quantiles) and renames the actuals' columns to the standardized keys + :data:`ACTUAL_COLUMN`.
    Join keys are normalized to plain dates so Timestamp/date representations align. Raises
    ``ValueError`` if no (series, date) keys overlap.

    This is the single join shared by :mod:`geaptimes.experiment.metrics` (scoring) and the figure
    builders below (visualization), so a chart and its score always run over the same rows.
    """
    import pandas as pd  # noqa: PLC0415 - lazy heavy import

    if value_cols is None:
        candidates = [HORIZON_STEP_COLUMN, FORECAST_COLUMN, *QUANTILE_COLUMNS]
        value_cols = [col for col in candidates if col in predictions.columns]

    preds = predictions[[SERIES_COLUMN, DATE_COLUMN, *value_cols]].copy()
    act = actuals[[series_col, time_col, target_col]].rename(
        columns={series_col: SERIES_COLUMN, time_col: DATE_COLUMN, target_col: ACTUAL_COLUMN}
    )
    preds[DATE_COLUMN] = pd.to_datetime(preds[DATE_COLUMN]).dt.date
    act[DATE_COLUMN] = pd.to_datetime(act[DATE_COLUMN]).dt.date

    merged = preds.merge(act, on=[SERIES_COLUMN, DATE_COLUMN], how="inner")
    if merged.empty:
        msg = "no overlapping (series, date) keys between predictions and actuals"
        raise ValueError(msg)

    # Partial-overlap visibility: an inner join silently drops prediction rows that found no actual
    # (and actual rows with no prediction). Scoring then runs over a smaller support than either
    # side — loud enough to matter for cross-backend comparability, so log it with the counts.
    dropped_preds = len(preds) - len(merged)
    dropped_acts = len(act) - len(merged)
    if dropped_preds or dropped_acts:
        logger.warning(
            "partial overlap: scored over %d of %d prediction rows and %d actual rows "
            "(%d predictions and %d actuals had no (series, date) match)",
            len(merged),
            len(preds),
            len(act),
            dropped_preds,
            dropped_acts,
        )
    return merged


def fan_chart(merged: "pd.DataFrame", *, series: "str | None" = None) -> "go.Figure":
    """Fan chart for one series: actual + forecast lines with shaded q10-q90 and q30-q70 bands.

    ``merged`` is the frame from :func:`merge_predictions_actuals`. ``series`` selects the station;
    when ``None`` the first series (sorted) is used. Quantile bands are drawn only for the ``qXX``
    columns present, so point-only backends (no quantiles) render as forecast-vs-actual lines.
    """
    import plotly.graph_objects as go  # noqa: PLC0415 - lazy heavy import

    if series is None:
        series = sorted(merged[SERIES_COLUMN].unique())[0]
    df = merged[merged[SERIES_COLUMN] == series].sort_values(DATE_COLUMN)
    x = df[DATE_COLUMN]

    fig = go.Figure()
    _add_band(fig, x, df, 0.1, 0.9, "q10-q90", "rgba(31,119,180,0.15)")
    _add_band(fig, x, df, 0.3, 0.7, "q30-q70", "rgba(31,119,180,0.30)")
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df[FORECAST_COLUMN],
            mode="lines+markers",
            name="forecast",
            line={"color": "#1f77b4"},
        )
    )
    if ACTUAL_COLUMN in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=df[ACTUAL_COLUMN],
                mode="lines+markers",
                name="actual",
                line={"color": "#d62728"},
            )
        )
    fig.update_layout(
        title=f"Forecast vs actual — {series}",
        xaxis_title="date",
        yaxis_title="demand",
        hovermode="x unified",
    )
    return fig


def _add_band(  # noqa: PLR0913 - a plotly band needs fig + x + frame + lower/upper levels + style
    fig: "go.Figure",
    x: "pd.Series",
    df: "pd.DataFrame",
    lower: float,
    upper: float,
    name: str,
    fillcolor: str,
) -> None:
    """Add a shaded quantile band (``fill='tonexty'`` between the lower/upper qXX columns)."""
    import plotly.graph_objects as go  # noqa: PLC0415 - lazy heavy import

    lo_col, hi_col = quantile_column(lower), quantile_column(upper)
    if lo_col not in df.columns or hi_col not in df.columns:
        return
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df[lo_col],
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
            name=f"{name} lower",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df[hi_col],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor=fillcolor,
            hoverinfo="skip",
            name=name,
        )
    )


def residual_diagnostics(merged: "pd.DataFrame") -> "go.Figure":
    """Forecast-vs-actual scatter (with a y=x reference) beside a residual-vs-actual scatter.

    The title carries the two bias statistics computed over the whole frame: **mean signed error**
    (``forecast - actual``; positive = over-, negative = under-forecasting) and **% under-
    predicted** (share of points where ``forecast < actual``) — the exact numbers that flagged
    AutoML's median underprediction.
    """
    import numpy as np  # noqa: PLC0415 - lazy heavy import
    import plotly.graph_objects as go  # noqa: PLC0415 - lazy heavy import
    from plotly.subplots import make_subplots  # noqa: PLC0415 - lazy heavy import

    actual = merged[ACTUAL_COLUMN].to_numpy(dtype=float)
    forecast = merged[FORECAST_COLUMN].to_numpy(dtype=float)
    residual = forecast - actual
    mean_signed = float(np.mean(residual))
    pct_under = float(np.mean(forecast < actual) * 100.0)

    fig = make_subplots(rows=1, cols=2, subplot_titles=("forecast vs actual", "residual vs actual"))
    fig.add_trace(
        go.Scatter(x=actual, y=forecast, mode="markers", name="points", marker={"opacity": 0.6}),
        row=1,
        col=1,
    )
    lo = float(min(actual.min(), forecast.min()))
    hi = float(max(actual.max(), forecast.max()))
    fig.add_trace(
        go.Scatter(
            x=[lo, hi], y=[lo, hi], mode="lines", name="y=x", line={"dash": "dash", "color": "gray"}
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=actual,
            y=residual,
            mode="markers",
            name="residual",
            showlegend=False,
            marker={"opacity": 0.6},
        ),
        row=1,
        col=2,
    )
    fig.add_hline(y=0.0, line={"dash": "dash", "color": "gray"}, row=1, col=2)
    fig.update_xaxes(title_text="actual", row=1, col=1)
    fig.update_yaxes(title_text="forecast", row=1, col=1)
    fig.update_xaxes(title_text="actual", row=1, col=2)
    fig.update_yaxes(title_text="residual (forecast - actual)", row=1, col=2)
    fig.update_layout(
        title=f"Residual diagnostics — mean signed error {mean_signed:.2f}, "
        f"{pct_under:.1f}% under-predicted",
    )
    return fig


def metric_bar_chart(comparison: "Comparison") -> "go.Figure":
    """Grouped bar chart of the ranking metrics across backends (one group of bars per model)."""
    import plotly.graph_objects as go  # noqa: PLC0415 - lazy heavy import

    models = [str(row["model"]) for row in comparison.ranking]
    fig = go.Figure()
    for metric in RANKING_METRICS:
        fig.add_trace(
            go.Bar(
                name=metric,
                x=models,
                y=[float(row.get(metric, float("nan"))) for row in comparison.ranking],
            )
        )
    fig.update_layout(
        barmode="group",
        title="Backend comparison (ranking metrics)",
        xaxis_title="model",
        yaxis_title="metric value",
    )
    return fig


def figures_to_html(title: str, figures: "list[go.Figure]") -> str:
    """Combine ``figures`` into one self-contained HTML document.

    plotly.js is inlined **once** (on the first figure; ``full_html=False`` fragments for the rest)
    via ``include_plotlyjs="inline"`` — no CDN — so the report renders behind VPC-SC without network
    access, which is what the Vertex Pipelines ``dsl.HTML`` artifact viewer needs.
    """
    import plotly.io as pio  # noqa: PLC0415 - lazy heavy import

    parts = [f"<h1>{title}</h1>"]
    for index, fig in enumerate(figures):
        parts.append(
            pio.to_html(
                fig,
                include_plotlyjs="inline" if index == 0 else False,
                full_html=False,
            )
        )
    body = "\n".join(parts)
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>{title}</title></head><body>{body}</body></html>"
    )
