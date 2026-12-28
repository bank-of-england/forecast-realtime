"""Tests for per-vintage coefficient tables."""

import copy

import numpy as np
import pandas as pd
import pytest

from forecast_realtime.models.quantile_regression import ForecastQuantileRegression
from forecast_realtime.qreg import coefficients_by_vintage

GRID = (0.25, 0.5, 0.75)
VINTAGES = pd.to_datetime(["2021-06-30", "2021-07-31", "2021-08-31"])


def _outturns():
    """Monthly noisy trend; each later vintage revises every value by 0.2."""
    dates = pd.date_range("2018-01-31", periods=48, freq="ME")
    noise = np.random.default_rng(0).normal(0.0, 0.5, len(dates))
    values = 100.0 + 0.75 * np.arange(len(dates)) + noise
    frames = []
    for number, vintage in enumerate(VINTAGES):
        available = dates <= vintage
        frames.append(
            pd.DataFrame(
                {
                    "date": dates[available],
                    "variable": "target",
                    "vintage_date": vintage,
                    "value": values[available] + 0.2 * number,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _by_vintage():
    outturns = _outturns()
    return {
        v: outturns.query("vintage_date == @v").pivot(
            index="date", columns="variable", values="value"
        )
        for v in VINTAGES
    }


def _model(steps=1):
    return ForecastQuantileRegression(steps=steps, quantiles=GRID)


def test_coefficients_by_vintage_matches_individual_fits():
    data = _by_vintage()
    model = _model(steps=2)
    table = coefficients_by_vintage(model, data)

    assert table.columns[0] == "vintage_date"
    assert list(table["vintage_date"].unique()) == list(VINTAGES)
    for v, y in data.items():
        expected = copy.deepcopy(model).fit(y).coefficients()
        got = table[table["vintage_date"] == v].drop(columns="vintage_date")
        pd.testing.assert_frame_equal(got.reset_index(drop=True), expected)
    assert model.quantile_fits_ == {}


def test_coefficients_by_vintage_subset():
    data = _by_vintage()
    table = coefficients_by_vintage(_model(), data, vintages=["2021-08-31", "2021-06-30"])
    assert list(table["vintage_date"].unique()) == [VINTAGES[0], VINTAGES[2]]

    string_keys = {str(k.date()): y for k, y in data.items()}
    from_strings = coefficients_by_vintage(_model(), string_keys)
    pd.testing.assert_frame_equal(from_strings, coefficients_by_vintage(_model(), data))


def test_unknown_vintage_raises():
    with pytest.raises(ValueError, match="2020-01-31"):
        coefficients_by_vintage(_model(), _by_vintage(), vintages=["2020-01-31"])


def test_empty_selection_raises():
    with pytest.raises(ValueError, match="vintage"):
        coefficients_by_vintage(_model(), _by_vintage(), vintages=[])


def test_empty_mapping_raises():
    with pytest.raises(ValueError, match="empty"):
        coefficients_by_vintage(_model(), {})


def test_non_mapping_raises():
    with pytest.raises(TypeError, match="Mapping"):
        coefficients_by_vintage(_model(), [_by_vintage()[VINTAGES[0]]])


@pytest.mark.parametrize("value", [np.zeros(3), (pd.DataFrame(),), "y"])
def test_bad_value_type_raises(value):
    with pytest.raises(TypeError, match="DataFrame"):
        coefficients_by_vintage(_model(), {"2021-06-30": value})


def test_duplicate_keys_raise():
    y = _by_vintage()[VINTAGES[0]]
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        coefficients_by_vintage(
            _model(), {"2021-06-30": y, pd.Timestamp("2021-06-30"): y}
        )


def test_bad_model_raises():
    with pytest.raises(TypeError, match="fit"):
        coefficients_by_vintage(object(), _by_vintage())


def test_tuple_values_and_fit_kwargs():
    data = _by_vintage()
    rng = np.random.default_rng(1)
    pairs = {
        v: (y, pd.DataFrame({"x": rng.normal(size=len(y))}, index=y.index))
        for v, y in data.items()
    }
    table = coefficients_by_vintage(_model(), pairs, fit_kwargs={"y_lags": 1})
    terms = set(table["term"])
    assert "x" in terms
    assert any("target" in t and "lag" in t for t in terms)

    v = VINTAGES[1]
    expected = copy.deepcopy(_model()).fit(*pairs[v], y_lags=1).coefficients()
    got = table[table["vintage_date"] == v].drop(columns="vintage_date")
    pd.testing.assert_frame_equal(got.reset_index(drop=True), expected)


def test_seeded_intervals_reproducible_and_distinct_across_vintages():
    y = _by_vintage()[VINTAGES[2]]
    same = {"2021-01-31": y, "2021-02-28": y}
    options = {"ci": "percentile", "method": "pairs", "n_boot": 10, "seed": 7}
    first = coefficients_by_vintage(_model(), same, **options)
    second = coefficients_by_vintage(_model(), same, **options)
    pd.testing.assert_frame_equal(first, second)

    a, b = (g[["lower", "upper"]].to_numpy() for _, g in first.groupby("vintage_date"))
    assert np.isfinite(a).all()
    np.testing.assert_array_equal(
        first.groupby("vintage_date").get_group(pd.Timestamp("2021-01-31"))["estimate"],
        first.groupby("vintage_date").get_group(pd.Timestamp("2021-02-28"))["estimate"],
    )
    assert not np.array_equal(a, b)
