"""Tests for the ForecastRandomWalk model."""

import numpy as np
import pandas as pd
import pytest

import forecast_realtime as rt


def _frame(**columns):
    n = len(next(iter(columns.values())))
    index = pd.date_range("2000-03-31", periods=n, freq="QE")
    return pd.DataFrame(columns, index=index)


def test_forecast_repeats_latest_observation_for_each_target():
    y = _frame(a=[1.0, 2.0, 3.0], b=[10.0, 20.0, 30.0])

    forecast = rt.models.ForecastRandomWalk().fit(y).forecast(steps=3)

    assert list(forecast.columns) == ["date", "variable", "value"]
    np.testing.assert_allclose(
        forecast.pivot(index="date", columns="variable", values="value").to_numpy(),
        [[3.0, 30.0]] * 3,
    )
    assert forecast["date"].iloc[0] == y.index[-1] + pd.offsets.QuarterEnd()


def test_forecast_uses_last_non_missing_observation():
    y = _frame(a=[1.0, 2.0, np.nan], b=[10.0, 20.0, 30.0])

    forecast = rt.models.ForecastRandomWalk().fit(y).forecast(steps=2)

    values = forecast.pivot(index="date", columns="variable", values="value")
    np.testing.assert_allclose(values["a"], [2.0, 2.0])


def test_fit_rejects_target_without_observations():
    y = _frame(a=[np.nan, np.nan], b=[1.0, 2.0])

    with pytest.raises(ValueError, match="No observations available for 'a'"):
        rt.models.ForecastRandomWalk().fit(y)


def test_model_is_available_from_public_exports():
    assert "ForecastRandomWalk" in rt.models.__all__
    assert rt.models.ForecastRandomWalk.__name__ == "ForecastRandomWalk"
