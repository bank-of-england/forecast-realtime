"""Tests for the ForecastARp model."""

import forecast_evaluation as fe
import numpy as np
import pandas as pd
import pytest
from forecast_evaluation.core.ar_p_model import fit_ar_t_mle, generate_ar_t_forecasts

import forecast_realtime as rt


def _ar1_series(n=60, phi=0.6, const=1.0, seed=0):
    rng = np.random.default_rng(seed)
    values = np.empty(n)
    values[0] = const / (1 - phi)
    for t in range(1, n):
        values[t] = const + phi * values[t - 1] + rng.standard_t(6) * 0.3
    return values


def _frame(**columns):
    n = len(next(iter(columns.values())))
    index = pd.date_range("2000-03-31", periods=n, freq="QE")
    return pd.DataFrame(columns, index=index)


def test_forecast_matches_forecast_evaluation_helpers():
    y = _frame(a=_ar1_series())
    model = rt.models.ForecastARp(max_lag=1, estimation_start_date=None)

    forecast = model.fit(y).forecast(steps=5)

    result = fit_ar_t_mle(y["a"], 1)
    expected = generate_ar_t_forecasts(y["a"], result, 5)
    assert list(forecast.columns) == ["date", "variable", "value"]
    np.testing.assert_allclose(forecast["value"], expected)
    assert forecast["date"].iloc[0] == y.index[-1] + pd.offsets.QuarterEnd()
    assert model.models_["a"]["lag"] == 1


def test_lag_selected_by_bic_within_max_lag():
    y = _frame(a=_ar1_series(n=120))
    model = rt.models.ForecastARp(max_lag=2, estimation_start_date=None).fit(y)

    bics = {p: fit_ar_t_mle(y["a"], p)["bic"] for p in (1, 2)}
    assert model.models_["a"]["lag"] == min(bics, key=bics.get)


def test_short_series_uses_ar1():
    y = _frame(a=_ar1_series(n=7))
    model = rt.models.ForecastARp(max_lag=2, estimation_start_date=None).fit(y)

    assert model.models_["a"]["lag"] == 1


def test_targets_are_modelled_independently():
    both = _frame(a=_ar1_series(seed=1), b=_ar1_series(seed=2, phi=0.3))
    only_b = both[["b"]]
    kwargs = {"max_lag": 2, "estimation_start_date": None}

    joint = rt.models.ForecastARp(**kwargs).fit(both).forecast(steps=4)
    single = rt.models.ForecastARp(**kwargs).fit(only_b).forecast(steps=4)

    np.testing.assert_allclose(
        joint.loc[joint["variable"] == "b", "value"], single["value"]
    )


def test_estimation_start_date_truncates_training_data():
    y = _frame(a=_ar1_series())
    cutoff = y.index[20]

    model = rt.models.ForecastARp(max_lag=1, estimation_start_date=cutoff).fit(y)
    forecast = model.forecast(steps=3)

    truncated = y["a"][y.index > cutoff]
    expected = generate_ar_t_forecasts(truncated, fit_ar_t_mle(truncated, 1), 3)
    np.testing.assert_allclose(forecast["value"], expected)


def test_trailing_missing_values_are_projected_to_the_forecast_origin():
    a = _ar1_series(seed=1)
    b = _ar1_series(seed=2)
    y = _frame(a=a, b=b)
    y.iloc[-1, y.columns.get_loc("b")] = np.nan
    model = rt.models.ForecastARp(max_lag=1, estimation_start_date=None).fit(y)

    forecast = model.forecast(steps=3)

    series_b = y["b"].dropna()
    path = generate_ar_t_forecasts(series_b, fit_ar_t_mle(series_b, 1), 4)
    np.testing.assert_allclose(
        forecast.loc[forecast["variable"] == "b", "value"], path[1:]
    )
    dates = forecast.pivot(index="date", columns="variable", values="value")
    assert dates.notna().all().all()


def test_failed_fit_falls_back_to_last_observation(monkeypatch):
    y = _frame(a=_ar1_series())
    monkeypatch.setattr(
        "forecast_realtime.models.ar_p.fit_ar_t_mle",
        lambda series, lag: {"success": False, "bic": np.inf},
    )

    forecast = rt.models.ForecastARp(estimation_start_date=None).fit(y).forecast(steps=3)

    np.testing.assert_allclose(forecast["value"], y["a"].iloc[-1])


def test_formula_selects_targets():
    y = _frame(a=_ar1_series(seed=1), b=_ar1_series(seed=2))
    model = rt.models.ForecastARp(formula="a ~ .", estimation_start_date=None)

    forecast = model.fit(y).forecast(steps=2)

    assert set(forecast["variable"]) == {"a"}


@pytest.mark.parametrize("max_lag", [0, 3])
def test_invalid_max_lag_is_rejected(max_lag):
    with pytest.raises(ValueError, match="max_lag must be 1 or 2"):
        rt.models.ForecastARp(max_lag=max_lag)


def test_no_observations_after_estimation_start_date_is_rejected():
    y = _frame(a=_ar1_series(n=10))

    with pytest.raises(ValueError, match="estimation_start_date"):
        rt.models.ForecastARp(estimation_start_date="2030-01-01").fit(y)


def test_quantiles_are_unsupported():
    model = rt.models.ForecastARp(estimation_start_date=None).fit(_frame(a=_ar1_series()))

    with pytest.raises(Exception, match="quantile"):
        model.forecast(steps=2, quantiles=True)


def test_realtime_forecasts_are_reconstructed_in_levels():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2000-03-31", periods=60, freq="QE")
    level = 100 * np.exp(np.cumsum(0.005 + 0.004 * rng.standard_normal(60)))
    vintage = dates[-1] + pd.Timedelta(days=45)
    outturns = pd.DataFrame(
        {
            "date": dates,
            "variable": "gdp",
            "vintage_date": vintage,
            "frequency": "Q",
            "value": level,
            "metric": "levels",
        }
    )
    data = fe.ForecastData(outturns_data=outturns, compute_levels=False, data_check=False)
    model = rt.models.ForecastARp(
        label="ar", estimation_start_date=None, data_transformation={"gdp": "log diff"}
    )
    realtime = rt.RealTimeModel(data=data, models=model)

    realtime.forecast(
        y_variables=["gdp"],
        steps=4,
        step_frequency="Q",
        first_vintage=str(vintage.date()),
        last_vintage=str(vintage.date()),
    )

    forecasts = realtime.data._raw_forecasts
    assert (forecasts["source"] == "ar").all()
    assert (forecasts["metric"] == "levels").all()
    assert list(forecasts["forecast_horizon"]) == [0, 1, 2, 3]
    assert forecasts["date"].iloc[0] == dates[-1] + pd.offsets.QuarterEnd()
    assert forecasts["value"].between(0.8 * level[-1], 1.2 * level[-1]).all()
