"""Tests for coefficient plots."""

import numpy as np
import pandas as pd
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402

from forecast_realtime._quantile_plotting import (  # noqa: E402
    HIGHLIGHT_COLOUR,
    NEUTRAL_COLOUR,
)
from forecast_realtime.models.quantile_regression import (  # noqa: E402
    plot_coefficients,
)

GRID = (0.25, 0.5, 0.75)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _table(
    terms=("Intercept", "x"), horizons=(0,), quantiles=GRID, lower=-1.0, upper=1.0
):
    rows = [
        {
            "horizon": h,
            "quantile": q,
            "term": t,
            "estimate": 0.0,
            "lower": lower,
            "upper": upper,
        }
        for h in horizons
        for q in quantiles
        for t in terms
    ]
    return pd.DataFrame(rows)


def _with_vintages(table, vintages):
    frames = [table.assign(vintage_date=pd.Timestamp(v)) for v in vintages]
    out = pd.concat(frames, ignore_index=True)
    return out[["vintage_date", *table.columns]]


def _zero_line(ax):
    return any(np.allclose(line.get_ydata(), 0.0) for line in ax.get_lines())


def test_plot_defaults_latest_vintage_all_terms():
    terms = ("Intercept", "x", "z")
    table = _with_vintages(_table(terms=terms), ["2021-06-30", "2021-08-31"])
    fig, axes = plot_coefficients(table)
    assert "2021-08-31" in fig._suptitle.get_text()
    assert axes.shape == (3, 1)
    assert axes[1, 0].get_title() == "x, h=0"


def test_plot_explicit_vintage():
    table = _with_vintages(_table(), ["2021-06-30", "2021-08-31"])
    fig, _ = plot_coefficients(table, vintage="2021-06-30")
    assert "2021-06-30" in fig._suptitle.get_text()


def test_plot_with_real_model():
    from forecast_realtime.models.quantile_regression import ForecastQuantileRegression

    index = pd.date_range("2018-01-31", periods=36, freq="ME")
    rng = np.random.default_rng(0)
    y = pd.DataFrame({"target": rng.normal(size=36)}, index=index)
    X = pd.DataFrame({"x": rng.normal(size=36)}, index=index)
    model = ForecastQuantileRegression(steps=1, quantiles=GRID).fit(y, X)
    table = model.coefficients()
    _, axes = plot_coefficients(table)
    assert axes.shape == (2, table["horizon"].nunique())


def test_plot_panel_grid_terms_by_horizons():
    table = _table(horizons=range(6))
    _, axes = plot_coefficients(table)
    assert axes.shape == (2, 3)
    titles = [ax.get_title() for ax in axes[0]]
    assert titles == ["Intercept, h=0", "Intercept, h=2", "Intercept, h=5"]

    _, axes = plot_coefficients(table, terms=["x"], horizons=[4, 1])
    assert axes.shape == (1, 2)
    assert [ax.get_title() for ax in axes[0]] == ["x, h=1", "x, h=4"]

    _, axes = plot_coefficients(_table(horizons=(0, 1, 2)))
    assert axes.shape == (2, 3)


def test_plot_highlights_ci_excluding_zero():
    excludes = _table(terms=("a",), quantiles=(0.5,), lower=0.5, upper=1.5)
    includes = _table(terms=("b",), quantiles=(0.5,), lower=-0.5, upper=0.5)
    negative = _table(terms=("c",), quantiles=(0.5,), lower=-2.0, upper=-1.0)
    _, axes = plot_coefficients(
        pd.concat([excludes, includes, negative], ignore_index=True)
    )
    colours = [[to_rgba(p.get_facecolor()) for p in ax.patches] for ax in axes[:, 0]]
    assert colours[0] == [to_rgba(HIGHLIGHT_COLOUR)]
    assert colours[1] == [to_rgba(NEUTRAL_COLOUR)]
    assert colours[2] == [to_rgba(HIGHLIGHT_COLOUR)]
    rect = axes[0, 0].patches[0]
    assert rect.get_y() == pytest.approx(0.5)
    assert rect.get_height() == pytest.approx(1.0)


def test_plot_nan_bounds_dots_only():
    table = _table(lower=np.nan, upper=np.nan)
    _, axes = plot_coefficients(table)
    for ax in axes.ravel():
        assert len(ax.patches) == 0
        assert _zero_line(ax)
        assert len(ax.collections) + len(ax.get_lines()) >= 2


def test_plot_quantile_subset_with_tolerance():
    _, axes = plot_coefficients(_table(), quantiles=[0.5 + 1e-12])
    assert len(axes[0, 0].patches) == 1


def test_plot_rejects_unknown_term():
    with pytest.raises(ValueError, match="nope"):
        plot_coefficients(_table(), terms=["nope"])


def test_plot_rejects_unknown_horizon():
    with pytest.raises(ValueError, match="7"):
        plot_coefficients(_table(), horizons=[7])


def test_plot_rejects_unknown_quantile():
    with pytest.raises(ValueError, match="0.3"):
        plot_coefficients(_table(), quantiles=[0.3])


def test_plot_rejects_unknown_vintage():
    table = _with_vintages(_table(), ["2021-06-30"])
    with pytest.raises(ValueError, match="2020-01-31"):
        plot_coefficients(table, vintage="2020-01-31")


def test_plot_rejects_vintage_without_column():
    with pytest.raises(ValueError, match="vintage_date"):
        plot_coefficients(_table(), vintage="2021-06-30")


def test_plot_rejects_missing_columns():
    with pytest.raises(ValueError, match="lower"):
        plot_coefficients(_table().drop(columns=["lower", "upper"]))
