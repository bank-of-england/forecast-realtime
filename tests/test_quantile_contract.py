import forecast_evaluation as fe
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import forecast_realtime as rt
from forecast_realtime.forecast_model import (
    ForecastModel,
    ForecastResult,
    _normalise_quantiles,
)
from forecast_realtime.real_time_model import ForecastRunResult


class _FitQuantileSpyOLS(rt.models.ForecastOLS):
    """Record fit options while retaining the OLS density implementation."""

    fit_kwargs = []

    def _fit(self, y, X=None, **kwargs):
        type(self).fit_kwargs.append(kwargs.copy())
        return super()._fit(y, X=X, **kwargs)


class _QuantileRejectingOLS(rt.models.ForecastOLS):
    """Fail only when quantiles are requested."""

    def _forecast(self, *args, quantiles=None, **kwargs):
        if quantiles is not None:
            raise ValueError("Quantiles rejected.")
        return super()._forecast(*args, **kwargs)


class _OriginInclusiveOLS(rt.models.ForecastOLS):
    """Small density model whose forecast calendar includes its origin."""

    _forecast_dates_include_origin = True


class _OriginInclusiveMultiModel(ForecastModel):
    """Return deterministic multi-target forecasts on an origin-inclusive calendar."""

    _forecast_dates_include_origin = True
    _supports_quantiles = True

    def _fit(self, y, X=None, **kwargs):
        self._forecast_values = y.iloc[-1].to_numpy(dtype=float)
        return self

    def _forecast(
        self,
        steps=1,
        X=None,
        y=None,
        forecast_origin=None,
        quantiles=None,
        **kwargs,
    ):
        dates = self._forecast_dates(forecast_origin, steps)
        point = np.tile(self._forecast_values, (steps, 1))
        if quantiles is None:
            return pd.DataFrame(point, index=dates, columns=self.y.columns)
        rows = [
            {
                "date": date,
                "variable": variable,
                "quantile": probability,
                "value": value + probability,
            }
            for date, values in zip(dates, point, strict=True)
            for variable, value in zip(self.y.columns, values, strict=True)
            for probability in quantiles
        ]
        return pd.DataFrame(rows)


class _CorruptQuantileForecastOLS(rt.models.ForecastOLS):
    """Corrupt raw quantile output from the forecast hook."""

    corruption = None

    def _forecast(self, *args, quantiles=None, **kwargs):
        forecast = super()._forecast(*args, quantiles=quantiles, **kwargs)
        if quantiles is None or self.corruption is None:
            return forecast

        forecast = forecast.copy()
        probabilities = sorted(forecast["quantile"].unique())
        first_date = forecast["date"].iloc[0]
        first_variable = forecast["variable"].iloc[0]
        first_key = (forecast["date"] == first_date) & (
            forecast["variable"] == first_variable
        )
        if self.corruption == "nonfinite":
            forecast.loc[
                first_key & (forecast["quantile"] == probabilities[0]), "value"
            ] = np.inf
        elif self.corruption == "crossing":
            forecast.loc[
                first_key & (forecast["quantile"] == probabilities[0]), "value"
            ] = 1.0
            forecast.loc[
                first_key & (forecast["quantile"] == probabilities[-1]), "value"
            ] = -1.0
        elif self.corruption == "duplicate":
            forecast = pd.concat([forecast, forecast.iloc[[0]]], ignore_index=True)
        elif self.corruption == "missing":
            forecast = forecast.iloc[1:].reset_index(drop=True)
        else:
            raise AssertionError(f"Unknown corruption: {self.corruption}")
        return forecast


def _realtime_outturns():
    dates = pd.date_range("2018-01-31", periods=48, freq="ME")
    vintages = pd.to_datetime(["2021-06-30", "2021-07-31", "2021-08-31"])
    values = 100.0 + 0.75 * np.arange(len(dates))
    rows = []
    for vintage_number, vintage in enumerate(vintages):
        available_dates = dates[dates <= vintage]
        for date, value in zip(
            available_dates, values[: len(available_dates)], strict=True
        ):
            rows.append(
                {
                    "date": date,
                    "variable": "target",
                    "vintage_date": vintage,
                    "frequency": "M",
                    "value": value + 0.2 * vintage_number,
                    "metric": "levels",
                }
            )
    return pd.DataFrame(rows)


def _realtime_data():
    return fe.ForecastData(
        outturns_data=_realtime_outturns(),
        metric="levels",
        compute_levels=False,
        data_check=False,
    )


def _realtime_multitarget_data():
    outturns = _realtime_outturns()
    other = outturns.loc[outturns["date"] < outturns["vintage_date"]].copy()
    other["variable"] = "other"
    other["value"] += 10.0
    return fe.ForecastData(
        outturns_data=pd.concat([outturns, other], ignore_index=True),
        metric="levels",
        compute_levels=False,
        data_check=False,
    )


def _realtime_options(**overrides):
    options = {
        "y_variables": ["target"],
        "data_transformation": {"target": "levels"},
        "steps": 3,
        "first_forecast_horizon": 0,
        "first_vintage": "2021-06-30",
        "last_vintage": "2021-08-31",
    }
    options.update(overrides)
    return options


def _caller_forecasts():
    return pd.DataFrame(
        {
            "date": [pd.Timestamp("2021-06-30")],
            "vintage_date": [pd.Timestamp("2021-06-30")],
            "forecast_horizon": [0],
            "variable": ["target"],
            "value": [999.0],
            "metric": ["levels"],
            "source": ["caller"],
            "frequency": ["M"],
        }
    )


def test_realtime_rejects_bridge_density_before_fitting():
    runner = rt.RealTimeModel(_realtime_data(), rt.models.ForecastBridgeOLS())
    with pytest.raises(ValueError, match="does not support quantile"):
        runner.forecast(**_realtime_options(), quantiles=True)
    assert runner.quantiles is None
    assert runner.data.forecasts.empty


@pytest.mark.parametrize("parallel", [False, True])
def test_realtime_rejected_density_model_keeps_other_models(parallel, inline_executor):
    runner = rt.RealTimeModel(
        _realtime_data(),
        [
            rt.models.ForecastOLS(label="fixed"),
            _QuantileRejectingOLS(label="rejecting"),
        ],
    )
    original = runner.data.forecasts.copy(deep=True)
    with pytest.warns(UserWarning, match="Model 'rejecting' failed"):
        runner.forecast(**_realtime_options(parallel=parallel), quantiles=True)
    assert runner.quantiles is not None
    assert not runner.quantiles.empty
    assert set(runner.quantiles["source"]) == {"fixed"}
    pd.testing.assert_frame_equal(runner.data.forecasts, original)


def test_realtime_density_with_no_emitted_rows_raises_no_forecasts_error():
    empty = ForecastRunResult(pd.DataFrame(), None, False)
    with pytest.raises(ValueError, match="No forecasts could be produced"):
        rt.RealTimeModel._aggregate_forecast_results(
            [empty],
            outturns=pd.DataFrame(),
            y_variables=["target"],
            X_variables=None,
            reconstruct_levels=False,
            first_vintage="2021-06-30",
            last_vintage="2021-08-31",
            quantiles=True,
        )


def _regression_data(n_train=12, n_future=3):
    index = pd.date_range("2020-01-31", periods=n_train + n_future, freq="ME")
    regressor_values = np.linspace(-1.5, 1.5, len(index))
    noise = np.random.default_rng(20260922).normal(0, 0.35, len(index))
    target_values = 2.5 + 1.7 * regressor_values + noise
    target = pd.DataFrame({"target": target_values[:n_train]}, index=index[:n_train])
    regressors = pd.DataFrame({"x": regressor_values[:n_train]}, index=index[:n_train])
    future = pd.DataFrame({"x": regressor_values[n_train:]}, index=index[n_train:])
    return target, regressors, future


def _quantile_rows():
    dates = pd.date_range("2021-01-31", periods=2, freq="ME")
    variables = ["target", "other"]
    probabilities = (0.1, 0.9)
    rows = [
        {
            "date": date,
            "variable": variable,
            "quantile": probability,
            "value": date_number + variable_number + probability,
        }
        for date_number, date in enumerate(dates)
        for variable_number, variable in enumerate(variables)
        for probability in probabilities
    ]
    return dates, variables, probabilities, pd.DataFrame(rows)


def _prediction_quantiles(y, X, rows, probabilities):
    """Textbook OLS prediction quantiles for a full-rank design with intercept."""
    y = np.asarray(y, dtype=float).ravel()
    X = np.column_stack([np.ones(len(y)), np.asarray(X, dtype=float)])
    rows = np.column_stack([np.ones(len(rows)), np.asarray(rows, dtype=float)])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    df = len(y) - X.shape[1]
    s = np.sqrt(np.sum((y - X @ beta) ** 2) / df)
    leverage = np.einsum("ij,jk,ik->i", rows, XtX_inv, rows)
    scale = s * np.sqrt(1 + leverage)
    return (rows @ beta)[:, None] + scale[:, None] * stats.t.ppf(probabilities, df)


def _assert_matches_prediction_intervals(
    model,
    future,
    training_target,
    training_design,
    future_design,
    probabilities=(0.05, 0.5, 0.95),
):
    result = model.forecast(
        steps=len(future), X=future, quantiles=list(reversed(probabilities))
    )
    assert list(result.columns) == ["date", "variable", "quantile", "value"]
    assert result["quantile"].drop_duplicates().tolist() == list(probabilities)

    actual = result.pivot(index="date", columns="quantile", values="value")
    expected = _prediction_quantiles(
        training_target, training_design, future_design, probabilities
    )
    assert actual.index.equals(future.index)
    np.testing.assert_allclose(actual.to_numpy(), expected, rtol=1e-10, atol=1e-9)


@pytest.mark.parametrize(
    "quantiles",
    [
        [],
        [True, 0.5],
        [np.bool_(False), 0.5],
        [0.2, 0.2],
        [np.nan],
        [np.inf],
        [-np.inf],
        [0.0],
        [1.0],
    ],
)
def test_normalise_quantiles_rejects_invalid_probabilities(quantiles):
    with pytest.raises(ValueError):
        _normalise_quantiles(quantiles)


def test_normalise_quantiles_sorts_sequences_and_defaults():
    assert _normalise_quantiles(False) is None
    assert _normalise_quantiles(True) == (0.16, 0.5, 0.84)
    assert _normalise_quantiles([0.84, 0.16, 0.5]) == (0.16, 0.5, 0.84)


def test_forecast_result_reorders_complete_quantile_keys():
    dates, variables, probabilities, expected = _quantile_rows()
    shuffled = expected.sample(frac=1, random_state=7)

    result = ForecastResult(
        shuffled,
        expected_columns=variables,
        steps=len(dates),
        forecast_origin=pd.Timestamp("2020-12-31"),
        quantiles=probabilities,
    )

    pd.testing.assert_frame_equal(result.forecast, expected)


@pytest.mark.parametrize("quantiles", [False, (0.1, 0.9)])
def test_forecast_result_accepts_reordered_columns(quantiles):
    dates, variables, probabilities, rows = _quantile_rows()
    if quantiles is False:
        rows = rows.loc[rows["quantile"] == probabilities[0]].drop(columns="quantile")
    expected = rows.reset_index(drop=True)

    result = ForecastResult(
        rows.loc[:, list(reversed(rows.columns))],
        expected_columns=variables,
        steps=len(dates),
        forecast_origin=pd.Timestamp("2020-12-31"),
        quantiles=quantiles,
    )

    pd.testing.assert_frame_equal(result.forecast, expected)


def test_forecast_result_rejects_non_datetime_quantile_dates():
    dates, variables, probabilities, rows = _quantile_rows()
    rows["date"] = rows["date"].astype(str)

    with pytest.raises(TypeError, match="Forecast date must have a datetime dtype"):
        ForecastResult(
            rows,
            expected_columns=variables,
            steps=len(dates),
            forecast_origin=pd.Timestamp("2020-12-31"),
            quantiles=probabilities,
        )


@pytest.mark.parametrize(
    ("operation", "dimension"),
    [
        ("missing", "date"),
        ("missing", "variable"),
        ("missing", "quantile"),
        ("duplicate", None),
        ("extra", "date"),
        ("extra", "variable"),
        ("extra", "quantile"),
    ],
)
def test_forecast_result_rejects_invalid_quantile_key_coverage(operation, dimension):
    dates, variables, probabilities, rows = _quantile_rows()
    if operation == "missing":
        missing_values = {
            "date": dates[0],
            "variable": variables[0],
            "quantile": probabilities[0],
        }
        invalid = rows.loc[rows[dimension] != missing_values[dimension]]
    elif operation == "duplicate":
        invalid = pd.concat([rows, rows.iloc[[0]]], ignore_index=True)
    else:
        extra_values = {
            "date": dates[-1] + pd.offsets.MonthEnd(),
            "variable": "unexpected",
            "quantile": 0.5,
        }
        extra = rows.iloc[[0]].copy()
        extra[dimension] = extra_values[dimension]
        invalid = pd.concat([rows, extra], ignore_index=True)

    with pytest.raises(ValueError, match="Quantile|Forecast must have"):
        ForecastResult(
            invalid,
            expected_columns=variables,
            steps=len(dates),
            forecast_origin=pd.Timestamp("2020-12-31"),
            quantiles=probabilities,
        )


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_forecast_result_rejects_nonfinite_quantile_values(invalid_value):
    dates, variables, probabilities, rows = _quantile_rows()
    rows.loc[0, "value"] = invalid_value

    with pytest.raises(ValueError, match="finite"):
        ForecastResult(
            rows,
            expected_columns=variables,
            steps=len(dates),
            forecast_origin=pd.Timestamp("2020-12-31"),
            quantiles=probabilities,
        )


def test_forecast_result_rejects_crossing_quantile_values():
    dates, variables, probabilities, rows = _quantile_rows()
    rows.loc[rows["quantile"] == probabilities[0], "value"] = 2.0
    rows.loc[rows["quantile"] == probabilities[-1], "value"] = 1.0

    with pytest.raises(ValueError, match="must not cross"):
        ForecastResult(
            rows,
            expected_columns=variables,
            steps=len(dates),
            forecast_origin=pd.Timestamp("2020-12-31"),
            quantiles=probabilities,
        )


@pytest.mark.parametrize("decomp", [False, True])
def test_forecast_result_rejects_quantile_decomposition(decomp):
    dates, variables, probabilities, rows = _quantile_rows()

    with pytest.raises(ValueError, match="decomp=True"):
        ForecastResult(
            rows,
            expected_columns=variables,
            steps=len(dates),
            forecast_origin=pd.Timestamp("2020-12-31"),
            decomposition=None if decomp else pd.DataFrame(),
            quantiles=probabilities,
            decomp=decomp,
        )


def test_forecast_result_snaps_quantile_float_noise_to_requested_probabilities():
    dates, variables, probabilities, expected = _quantile_rows()
    noisy = expected.assign(quantile=expected["quantile"] + 1e-15)

    result = ForecastResult(
        noisy,
        expected_columns=variables,
        steps=len(dates),
        forecast_origin=pd.Timestamp("2020-12-31"),
        quantiles=probabilities,
    )

    pd.testing.assert_frame_equal(result.forecast, expected)


def test_forecast_result_rejects_quantiles_beyond_float_noise():
    dates, variables, probabilities, rows = _quantile_rows()
    rows["quantile"] = rows["quantile"] + 1e-3

    with pytest.raises(ValueError, match="cover every"):
        ForecastResult(
            rows,
            expected_columns=variables,
            steps=len(dates),
            forecast_origin=pd.Timestamp("2020-12-31"),
            quantiles=probabilities,
        )


def test_ols_density_defaults_are_sorted_and_point_mode_remains_separate():
    target, regressors, future = _regression_data()
    model = rt.models.ForecastOLS().fit(target, X=regressors)

    point = model.forecast(steps=len(future), X=future)
    default = model.forecast(steps=len(future), X=future, quantiles=True)
    custom = model.forecast(steps=len(future), X=future, quantiles=[0.84, 0.16, 0.5])

    assert list(default["quantile"].drop_duplicates()) == [0.16, 0.5, 0.84]
    assert list(custom["quantile"].drop_duplicates()) == [0.16, 0.5, 0.84]
    assert list(point.columns) == ["date", "variable", "value"]
    assert "quantile" not in point.columns


def test_ols_density_is_deterministic():
    target, regressors, future = _regression_data()
    first = rt.models.ForecastOLS().fit(target, X=regressors)
    second = rt.models.ForecastOLS().fit(target, X=regressors)
    first_result = first.forecast(steps=len(future), X=future, quantiles=True)
    pd.testing.assert_frame_equal(
        first_result,
        second.forecast(steps=len(future), X=future, quantiles=True),
    )


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("regressors", [False, True])
def test_ols_recursive_density_matches_prediction_intervals(scale, regressors):
    target, training, future = _regression_data()
    model = rt.models.ForecastOLS(scale=scale).fit(
        target, X=training if regressors else None
    )
    point = model.forecast(steps=len(future), X=future if regressors else None)
    result = model.forecast(
        steps=len(future), X=future if regressors else None, quantiles=[0.05, 0.5, 0.95]
    )

    actual = result.pivot(index="date", columns="quantile", values="value")
    expected = _prediction_quantiles(
        target,
        training if regressors else np.empty((len(target), 0)),
        future if regressors else np.empty((len(future), 0)),
        [0.05, 0.5, 0.95],
    )
    np.testing.assert_allclose(actual.to_numpy(), expected, rtol=1e-10, atol=1e-9)
    pd.testing.assert_frame_equal(
        point, model.forecast(steps=len(future), X=future if regressors else None)
    )


@pytest.mark.parametrize("y_lags", [0, 1])
def test_ols_direct_density_matches_prediction_intervals_per_horizon(y_lags):
    target, regressors, future = _regression_data(n_train=20)
    steps = 3
    model = rt.models.ForecastOLS(forecast_strategy="direct", steps=steps).fit(
        target, X=regressors, y_lags=y_lags
    )
    probabilities = [0.05, 0.5, 0.95]
    result = model.forecast(
        steps=steps, X=pd.concat([regressors, future]), quantiles=probabilities
    )

    origin = future.iloc[[0]]
    if y_lags:
        origin = origin.assign(target_lag1=target.iloc[-1, 0])
    y, X, n = model.y.to_numpy(), model.X.to_numpy(), len(model.y)
    expected = np.vstack(
        [
            _prediction_quantiles(y[h:], X[: n - h], origin, probabilities)
            for h in range(steps)
        ]
    )
    actual = result.pivot(index="date", columns="quantile", values="value")
    np.testing.assert_allclose(actual.to_numpy(), expected, rtol=1e-10, atol=1e-9)


def test_ols_rank_deficient_density_matches_full_rank_design():
    target, regressors, future = _regression_data()
    rank_deficient = regressors.assign(duplicate=regressors["x"])
    future_rank_deficient = future.assign(duplicate=future["x"])
    model = rt.models.ForecastOLS().fit(target, X=rank_deficient)
    expected_point = model.forecast(steps=len(future), X=future_rank_deficient)

    _assert_matches_prediction_intervals(
        model, future_rank_deficient, target, regressors, future
    )
    pd.testing.assert_frame_equal(
        model.forecast(steps=len(future), X=future_rank_deficient), expected_point
    )


def test_ols_nonpositive_residual_degrees_of_freedom_preserves_point_forecast():
    index = pd.date_range("2020-01-31", periods=3, freq="ME")
    target = pd.DataFrame({"target": [1.0, 2.0]}, index=index[:2])
    regressors = pd.DataFrame({"x": [0.0, 1.0]}, index=index[:2])
    future = pd.DataFrame({"x": [2.0]}, index=index[2:])
    model = rt.models.ForecastOLS().fit(target, X=regressors)
    expected_point = model.forecast(steps=1, X=future)

    with pytest.raises(ValueError, match="positive residual degrees of freedom"):
        model.forecast(steps=1, X=future, quantiles=[0.1, 0.9])

    pd.testing.assert_frame_equal(model.forecast(steps=1, X=future), expected_point)


def test_ols_recursive_density_rejects_target_lags():
    target, regressors, future = _regression_data()
    model = rt.models.ForecastOLS().fit(target, X=regressors, y_lags=1)

    with pytest.raises(ValueError, match="Recursive quantiles do not support target"):
        model.forecast(steps=2, X=future, quantiles=[0.1, 0.9])


_LINEAR_QUANTILE_MODELS = [
    pytest.param(rt.models.ForecastOLS, {}, id="ols"),
    pytest.param(
        rt.models.ForecastQuantileRegression, {"quantiles": (0.1, 0.5, 0.9)}, id="qr"
    ),
]


def _monthly_xy(n=40, n_future=2, seed=2):
    index = pd.date_range("2015-01-31", periods=n + n_future, freq="ME")
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x": rng.normal(size=n + n_future)}, index=index)
    y = pd.DataFrame(
        {"target": 1.0 + 2.0 * X["x"].iloc[:n] + rng.normal(size=n)}, index=index[:n]
    )
    return y, X.iloc[:n], X.iloc[n:]


@pytest.mark.parametrize(("model_class", "model_kwargs"), _LINEAR_QUANTILE_MODELS)
def test_recursive_quantiles_allowed_without_retained_target_lag(
    model_class, model_kwargs
):
    y, X, future = _monthly_xy()
    model = model_class(
        forecast_strategy="recursive", formula="target ~ x", **model_kwargs
    ).fit(y, X=X, y_lags=1)

    assert "target_lag1" not in model.X.columns
    result = model.forecast(steps=len(future), X=future, quantiles=[0.1, 0.9])
    no_lags = model_class(forecast_strategy="recursive", **model_kwargs).fit(
        y.loc[model.y.index], X=X.loc[model.y.index]
    )
    expected = no_lags.forecast(steps=len(future), X=future, quantiles=[0.1, 0.9])
    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize(("model_class", "model_kwargs"), _LINEAR_QUANTILE_MODELS)
def test_recursive_quantiles_reject_retained_target_lag(model_class, model_kwargs):
    y, X, future = _monthly_xy()
    model = model_class(
        forecast_strategy="recursive", formula="target ~ x + target_lag1", **model_kwargs
    ).fit(y, X=X, y_lags=1)

    with pytest.raises(ValueError, match="Recursive quantiles do not support target"):
        model.forecast(steps=len(future), X=future, quantiles=[0.1, 0.9])


@pytest.mark.parametrize("strategy", ["recursive", "direct"])
@pytest.mark.parametrize(("model_class", "model_kwargs"), _LINEAR_QUANTILE_MODELS)
def test_no_intercept_fitted_values_match_design(model_class, model_kwargs, strategy):
    y, X, _ = _monthly_xy()
    steps = {"steps": 2} if strategy == "direct" else {}
    model = model_class(
        fit_intercept=False, forecast_strategy=strategy, **steps, **model_kwargs
    ).fit(y, X=X)

    beta = np.ravel(model.betas_[0] if strategy == "direct" else model.beta_)
    assert beta.shape == (1,)
    np.testing.assert_allclose(
        model.fitted_values_.loc[model.X.index].to_numpy(),
        model.X.to_numpy(float) @ beta,
        atol=1e-10,
    )
    if model_class is rt.models.ForecastQuantileRegression:
        fit = model.quantile_fits_[0]
        assert fit.terms == ("x",)
        np.testing.assert_array_equal(beta, fit.coefficients_for(0.5))


OCT, NOV, DEC = pd.to_datetime(["2020-10-31", "2020-11-30", "2020-12-31"])


def _november_gap_data():
    """Complete predictors, no target lags and only November's target missing."""
    index = pd.date_range("2020-01-31", periods=24, freq="ME")
    t = np.arange(24.0)
    X = pd.DataFrame({"x": t}, index=index)
    # The target's value identifies its date, so a mispaired horizon shows up.
    y = pd.DataFrame({"target": 100.0 + t**2}, index=index)
    y.loc[NOV, "target"] = np.nan
    return y, X


def _calendar_pairs(y, X, h):
    pairs = pd.DataFrame({"x": X["x"], "target": y["target"].shift(-h)}).dropna()
    design = np.column_stack([np.ones(len(pairs)), pairs["x"].to_numpy()])
    return design, pairs["target"].to_numpy()


@pytest.mark.parametrize(("model_class", "model_kwargs"), _LINEAR_QUANTILE_MODELS)
def test_direct_pairs_respect_calendar_gap(model_class, model_kwargs):
    y, X = _november_gap_data()
    model = model_class(
        forecast_strategy="direct", steps=2, drop_nans=True, **model_kwargs
    ).fit(y, X=X)

    X1, y1 = model._direct_data_[1]
    assert OCT not in X1.index
    assert y1.index[X1.index.get_loc(NOV)] == DEC
    X2, y2 = model._direct_data_[2]
    assert y2.index[X2.index.get_loc(OCT)] == DEC
    for h in (1, 2):
        X_h, y_h = model._direct_data_[h]
        assert (y_h.index == X_h.index + pd.offsets.MonthEnd(h)).all()
        design, target = _calendar_pairs(y, X, h)
        if model_class is rt.models.ForecastOLS:
            expected = np.linalg.lstsq(design, target, rcond=None)[0]
            np.testing.assert_allclose(np.ravel(model.betas_[h]), expected, atol=1e-8)
        else:
            y_fit, X_fit = model._quantile_designs_[h]
            np.testing.assert_array_equal(X_fit, design)
            np.testing.assert_array_equal(y_fit, target)


def test_scaled_direct_ols_uses_calendar_pairs():
    y, X = _november_gap_data()
    model = rt.models.ForecastOLS(
        forecast_strategy="direct", steps=2, drop_nans=True, scale=True
    ).fit(y, X=X)
    # Every horizon reuses the horizon-0 scaling, fitted without an intercept.
    x0, y0 = model.X["x"].to_numpy(), model.y["target"].to_numpy()
    x_mean, x_std, y_mean, y_std = x0.mean(), x0.std(), y0.mean(), y0.std()

    for h in (1, 2):
        design, target = _calendar_pairs(y, X, h)
        scaled_x = ((design[:, 1] - x_mean) / x_std).reshape(-1, 1)
        slope = np.linalg.lstsq(scaled_x, (target - y_mean) / y_std, rcond=None)[0]
        slope = y_std / x_std * slope.item()
        expected = [y_mean - x_mean * slope, slope]
        np.testing.assert_allclose(np.ravel(model.betas_[h]), expected, rtol=1e-8)


def test_ols_interval_residuals_use_calendar_pairs():
    y, X = _november_gap_data()
    model = rt.models.ForecastOLS(forecast_strategy="direct", steps=2, drop_nans=True)
    model.fit(y, X=X)
    row = np.array([[1.0, 24.0]])

    for h in (1, 2):
        design, target = _calendar_pairs(y, X, h)
        beta = np.linalg.lstsq(design, target, rcond=None)[0]
        residuals = target - design @ beta
        df = len(target) - 2
        leverage = np.sum((row @ np.linalg.pinv(design)) ** 2, axis=1)
        expected = np.sqrt(residuals @ residuals / df * (1 + leverage))

        scale, dof = model._prediction_error(h, row)

        np.testing.assert_allclose(scale, expected, rtol=1e-8)
        np.testing.assert_array_equal(dof, [df])


@pytest.mark.parametrize(("model_class", "model_kwargs"), _LINEAR_QUANTILE_MODELS)
def test_no_gap_direct_fit_matches_positional_shift(model_class, model_kwargs):
    y, X, _ = _monthly_xy()
    model = model_class(forecast_strategy="direct", steps=3, **model_kwargs).fit(y, X=X)
    design = np.column_stack([np.ones(len(X)), X["x"].to_numpy()])
    target = y["target"].to_numpy()

    for h in range(4):
        X_h, y_h = design[: len(design) - h], target[h:]
        if model_class is rt.models.ForecastOLS:
            expected = np.linalg.lstsq(X_h, y_h, rcond=None)[0]
            np.testing.assert_allclose(np.ravel(model.betas_[h]), expected, atol=1e-10)
        else:
            y_fit, X_fit = model._quantile_designs_[h]
            np.testing.assert_array_equal(X_fit, X_h)
            np.testing.assert_array_equal(y_fit, y_h)


@pytest.mark.parametrize(
    ("model_name", "model_kwargs"),
    [
        ("ForecastRidge", {"alpha": 0.1}),
        ("ForecastLasso", {"alpha": 0.01}),
        ("ForecastElasticNet", {"alpha": 0.01, "l1_ratio": 0.5}),
    ],
)
def test_regularised_models_reject_density(model_name, model_kwargs):
    pytest.importorskip("sklearn")
    target, regressors, future = _regression_data()
    model = getattr(rt.models, model_name)(**model_kwargs).fit(target, X=regressors)

    assert not model.forecast(steps=len(future), X=future).empty
    with pytest.raises(ValueError, match="does not support quantile forecasts"):
        model.forecast(steps=len(future), X=future, quantiles=[0.1, 0.5, 0.9])


def _identity_component(components):
    return components["leaf"]


def test_forecast_tree_rejects_density():
    target, regressors, future = _regression_data()
    leaf = rt.models.ForecastOLS(label="leaf")
    tree = rt.ForecastTree(
        rt.TreeNode(
            transform=_identity_component,
            children=[leaf],
            name="root",
            target="target",
        )
    ).fit(target, X=regressors)

    with pytest.raises(ValueError, match="does not support quantile forecasts"):
        tree.forecast(steps=len(future), X=future, quantiles=[0.1, 0.9])


def test_ols_zero_residual_variance_produces_degenerate_quantiles():
    index = pd.date_range("2020-01-31", periods=10, freq="ME")
    regressor_values = np.linspace(-2.0, 2.0, len(index))
    target = pd.DataFrame({"target": 4.0 + 2.0 * regressor_values[:7]}, index=index[:7])
    regressors = pd.DataFrame({"x": regressor_values[:7]}, index=index[:7])
    future = pd.DataFrame({"x": regressor_values[7:]}, index=index[7:])
    model = rt.models.ForecastOLS().fit(target, X=regressors)

    point = model.forecast(steps=len(future), X=future)
    density = model.forecast(steps=len(future), X=future, quantiles=[0.1, 0.5, 0.9])
    values = density.pivot(index="date", columns="quantile", values="value")

    np.testing.assert_allclose(
        values.to_numpy(), np.repeat(point["value"].to_numpy()[:, None], 3, axis=1)
    )


def test_ols_forecast_accepts_an_explicit_forecast_context():
    target, regressors, future = _regression_data()
    model = rt.models.ForecastOLS().fit(target, X=regressors)
    context = rt.ForecastContext(
        y_history=target,
        X_history=regressors,
        X_conditioning=future,
        forecast_origin=target.index[-1],
    )
    probabilities = [0.1, 0.5, 0.9]

    expected = model.forecast(steps=len(future), X=future, quantiles=probabilities)
    result = model.forecast(context=context, steps=len(future), quantiles=probabilities)

    pd.testing.assert_frame_equal(result, expected)


def test_ols_formula_selection_matches_prediction_intervals():
    target, regressors, future = _regression_data()
    training_design = regressors.rename(columns={"x": "used"})
    training_design["unused"] = np.linspace(2.0, 3.0, len(training_design))
    future_design = future.rename(columns={"x": "used"})
    future_design["unused"] = np.linspace(3.0, 3.5, len(future_design))
    model = rt.models.ForecastOLS(formula="target ~ used").fit(target, X=training_design)

    _assert_matches_prediction_intervals(
        model,
        future_design,
        target["target"],
        training_design[["used"]],
        future_design[["used"]],
    )


def test_ols_dummy_selection_matches_prediction_intervals():
    target, regressors, future = _regression_data()
    dummy_date = target.index[4]
    training_dummy = (regressors.index == dummy_date).astype(float)
    future_dummy = (future.index == dummy_date).astype(float)
    training_design = regressors.assign(event=training_dummy)
    future_design = future.assign(event=future_dummy)
    model = rt.models.ForecastOLS().fit(
        target, X=regressors, dummies={"event": dummy_date}
    )

    _assert_matches_prediction_intervals(
        model,
        future,
        target["target"],
        training_design,
        future_design,
    )


def test_ols_missing_row_selection_matches_prediction_intervals():
    target, regressors, future = _regression_data()
    target_with_missing = target.copy()
    regressors_with_missing = regressors.copy()
    target_with_missing.iloc[2, 0] = np.nan
    regressors_with_missing.iloc[7, 0] = np.nan
    complete = (
        target_with_missing["target"].notna() & regressors_with_missing["x"].notna()
    )
    model = rt.models.ForecastOLS(drop_nans=True).fit(
        target_with_missing, X=regressors_with_missing
    )

    _assert_matches_prediction_intervals(
        model,
        future,
        target_with_missing.loc[complete, "target"],
        regressors_with_missing.loc[complete],
        future,
    )


def _sorted_realtime_rows(frame, columns):
    return (
        frame.loc[:, columns]
        .sort_values(["vintage_date", "date", "variable"])
        .reset_index(drop=True)
    )


def _sorted_quantile_rows(frame):
    return frame.sort_values(
        ["vintage_date", "date", "variable", "quantile"]
    ).reset_index(drop=True)


def test_realtime_density_preserves_caller_forecasts_and_does_not_pass_quantiles_to_fit():
    caller_data = fe.ForecastData(
        outturns_data=_realtime_outturns(),
        forecasts_data=_caller_forecasts(),
        metric="levels",
        compute_levels=False,
        data_check=False,
    )
    caller_before = caller_data.forecasts.copy(deep=True)
    _FitQuantileSpyOLS.fit_kwargs = []
    runner = rt.RealTimeModel(
        data=caller_data,
        models=_FitQuantileSpyOLS(label="density_spy"),
    )

    runner.forecast(**_realtime_options(quantiles=True))

    pd.testing.assert_frame_equal(caller_data.forecasts, caller_before)
    assert runner.data.forecasts.equals(caller_before)
    assert runner.quantiles is not None
    assert runner.quantiles["vintage_date"].nunique() == 3
    assert list(runner.quantiles["quantile"].drop_duplicates()) == [0.16, 0.5, 0.84]
    assert set(runner.quantiles["metric"]) == {"levels"}
    assert runner.native_forecasts is None
    assert runner.decompositions is None
    assert _FitQuantileSpyOLS.fit_kwargs
    assert all("quantiles" not in kwargs for kwargs in _FitQuantileSpyOLS.fit_kwargs)


def test_realtime_quantile_median_matches_point_metadata_and_calendar():
    point_data = _realtime_data()
    point_runner = rt.RealTimeModel(data=point_data, models=rt.models.ForecastOLS())
    point_runner.forecast(**_realtime_options(first_forecast_horizon=1))

    density_runner = rt.RealTimeModel(
        data=_realtime_data(), models=rt.models.ForecastOLS()
    )
    density_runner.forecast(
        **_realtime_options(first_forecast_horizon=1, quantiles=[0.1, 0.5, 0.9])
    )

    metadata = [
        "date",
        "vintage_date",
        "forecast_horizon",
        "variable",
        "metric",
        "source",
        "frequency",
    ]
    point = point_data.forecasts.query("source == 'ForecastOLS' and metric == 'levels'")
    median = density_runner.quantiles.query("quantile == 0.5")
    pd.testing.assert_frame_equal(
        _sorted_realtime_rows(point, metadata),
        _sorted_realtime_rows(median, metadata),
        check_dtype=False,
    )
    point_values = _sorted_realtime_rows(point, metadata + ["value"])
    median_values = _sorted_realtime_rows(median, metadata + ["value"])
    np.testing.assert_allclose(point_values["value"], median_values["value"])


def test_realtime_origin_inclusive_density_preserves_point_horizons():
    probabilities = [0.1, 0.5, 0.9]
    point_data = _realtime_data()
    point_runner = rt.RealTimeModel(
        data=point_data,
        models=_OriginInclusiveOLS(label="origin"),
    )
    point_runner.forecast(**_realtime_options(first_forecast_horizon=None))

    density_runner = rt.RealTimeModel(
        data=_realtime_data(),
        models=_OriginInclusiveOLS(label="origin"),
    )
    density_runner.forecast(
        **_realtime_options(
            first_forecast_horizon=None,
            quantiles=probabilities,
        )
    )

    columns = [
        "date",
        "vintage_date",
        "forecast_horizon",
        "variable",
        "metric",
        "source",
        "frequency",
    ]
    point = point_data.forecasts.query("source == 'origin' and metric == 'levels'")
    median = density_runner.quantiles.query("quantile == 0.5")
    pd.testing.assert_frame_equal(
        _sorted_realtime_rows(point, columns),
        _sorted_realtime_rows(median, columns),
        check_dtype=False,
    )
    assert set(point["forecast_horizon"]) == {1, 2}
    assert set(median["forecast_horizon"]) == {1, 2}
    assert set(density_runner.quantiles["quantile"]) == set(probabilities)


def test_realtime_origin_inclusive_density_masks_targets_independently():
    probabilities = [0.1, 0.5, 0.9]
    options = _realtime_options(
        y_variables=["target", "other"],
        data_transformation={"target": "levels", "other": "levels"},
        first_forecast_horizon=None,
    )
    point_data = _realtime_multitarget_data()
    rt.RealTimeModel(
        data=point_data,
        models=_OriginInclusiveMultiModel(label="multi"),
    ).forecast(**options)

    density_runner = rt.RealTimeModel(
        data=_realtime_multitarget_data(),
        models=_OriginInclusiveMultiModel(label="multi"),
    )
    density_runner.forecast(**(options | {"quantiles": probabilities}))

    columns = [
        "date",
        "vintage_date",
        "forecast_horizon",
        "variable",
        "metric",
        "source",
        "frequency",
    ]
    point = point_data.forecasts.query("metric == 'levels'")
    median = density_runner.quantiles.query("quantile == 0.5")
    pd.testing.assert_frame_equal(
        _sorted_realtime_rows(point, columns),
        _sorted_realtime_rows(median, columns),
        check_dtype=False,
    )
    assert set(point.loc[point["variable"] == "target", "forecast_horizon"]) == {2}
    assert set(point.loc[point["variable"] == "other", "forecast_horizon"]) == {1, 2}


@pytest.mark.parametrize(
    ("first_forecast_horizon", "minimum_emitted_horizon"),
    [(None, 1), (2, 2)],
)
def test_realtime_density_masks_published_rows_and_applies_cutoffs(
    first_forecast_horizon, minimum_emitted_horizon
):
    probabilities = [0.1, 0.5, 0.9]
    runner = rt.RealTimeModel(data=_realtime_data(), models=rt.models.ForecastOLS())
    runner.forecast(
        **_realtime_options(
            first_forecast_horizon=first_forecast_horizon,
            quantiles=probabilities,
        )
    )

    quantiles = runner.quantiles
    assert quantiles is not None
    horizons = [
        (pd.Period(date, freq="M") - pd.Period(vintage, freq="M")).n
        for date, vintage in zip(
            quantiles["date"], quantiles["vintage_date"], strict=True
        )
    ]
    assert min(horizons) >= minimum_emitted_horizon
    assert set(quantiles["quantile"]) == set(probabilities)

    grouped = quantiles.groupby(["vintage_date", "date", "variable"], sort=False)
    assert grouped.ngroups > 0
    assert all(sorted(rows["quantile"].tolist()) == probabilities for _, rows in grouped)


@pytest.mark.parametrize("transformation", ["logs", "diff", "pop"])
def test_realtime_density_keeps_native_metric_without_reconstruction(transformation):
    data = _realtime_data()
    forecasts_before = data.forecasts.copy(deep=True)
    runner = rt.RealTimeModel(data=data, models=rt.models.ForecastOLS())

    runner.forecast(
        **_realtime_options(
            data_transformation={"target": transformation},
            first_forecast_horizon=1,
            reconstruct_levels=True,
            quantiles=[0.1, 0.5, 0.9],
        )
    )

    pd.testing.assert_frame_equal(data.forecasts, forecasts_before)
    assert data.forecasts.empty
    assert runner.native_forecasts is None
    assert runner.quantiles is not None
    assert set(runner.quantiles["metric"]) == {transformation}
    assert np.isfinite(runner.quantiles["value"]).all()


def test_realtime_density_repeat_and_point_transitions_preserve_forecast_state():
    data = fe.ForecastData(
        outturns_data=_realtime_outturns(),
        forecasts_data=_caller_forecasts(),
        metric="levels",
        compute_levels=False,
        data_check=False,
    )
    caller_before = data.forecasts.copy(deep=True)
    runner = rt.RealTimeModel(data=data, models=rt.models.ForecastOLS())
    density_options = _realtime_options(
        first_forecast_horizon=1, quantiles=[0.1, 0.5, 0.9]
    )

    runner.forecast(**density_options)
    first_density = runner.quantiles.copy(deep=True)
    runner.forecast(**density_options)
    pd.testing.assert_frame_equal(
        _sorted_quantile_rows(runner.quantiles),
        _sorted_quantile_rows(first_density),
    )
    pd.testing.assert_frame_equal(data.forecasts, caller_before)

    runner.forecast(**_realtime_options(first_forecast_horizon=1))
    point_forecasts = data.forecasts.copy(deep=True)
    assert (point_forecasts["source"] == "caller").any()
    assert (point_forecasts["source"] == "ForecastOLS").any()

    runner.forecast(**density_options)
    pd.testing.assert_frame_equal(data.forecasts, point_forecasts)
    pd.testing.assert_frame_equal(
        _sorted_quantile_rows(runner.quantiles),
        _sorted_quantile_rows(first_density),
    )


@pytest.mark.parametrize(
    ("invalid", "message"),
    [
        ({"quantiles": [0.1, 0.1]}, "distinct"),
        ({"quantiles": True, "decomp": True}, "decomp=True"),
        ({"quantiles": True, "steps": 0}, "positive integer"),
    ],
)
def test_realtime_density_invalid_requests_leave_state_unchanged(invalid, message):
    data = fe.ForecastData(
        outturns_data=_realtime_outturns(),
        forecasts_data=_caller_forecasts(),
        metric="levels",
        compute_levels=False,
        data_check=False,
    )
    runner = rt.RealTimeModel(data=data, models=rt.models.ForecastOLS())
    runner.forecast(**_realtime_options(quantiles=[0.1, 0.5, 0.9]))
    quantiles_before = runner.quantiles.copy(deep=True)
    forecasts_before = data.forecasts.copy(deep=True)

    request = _realtime_options(quantiles=[0.1, 0.5, 0.9])
    request.update(invalid)
    with pytest.raises(ValueError, match=message):
        runner.forecast(**request)

    pd.testing.assert_frame_equal(runner.quantiles, quantiles_before)
    pd.testing.assert_frame_equal(data.forecasts, forecasts_before)
    assert runner.native_forecasts is None
    assert runner.decompositions is None


def test_realtime_density_sequential_matches_spawned_parallel_execution():
    probabilities = [0.1, 0.5, 0.9]
    sequential = rt.RealTimeModel(data=_realtime_data(), models=rt.models.ForecastOLS())
    sequential.forecast(**_realtime_options(quantiles=probabilities, parallel=False))

    parallel = rt.RealTimeModel(data=_realtime_data(), models=rt.models.ForecastOLS())
    parallel.forecast(
        **_realtime_options(
            quantiles=probabilities,
            parallel=True,
            batch_size=1,
            max_workers=2,
        )
    )

    pd.testing.assert_frame_equal(
        _sorted_quantile_rows(parallel.quantiles),
        _sorted_quantile_rows(sequential.quantiles),
    )
    assert parallel.data.forecasts.empty


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("nonfinite", "finite"),
        ("crossing", "must not cross"),
        ("duplicate", "unique"),
        ("missing", "cover every"),
    ],
)
@pytest.mark.parametrize("parallel", [False, True])
def test_realtime_rejects_invalid_raw_quantile_forecast(
    corruption, message, parallel, inline_executor
):
    probabilities = [0.1, 0.5, 0.9]
    data = _realtime_data()
    model = _CorruptQuantileForecastOLS(label="override")
    runner = rt.RealTimeModel(data=data, models=model)

    runner.forecast(**_realtime_options(first_forecast_horizon=1))
    point_before = data.forecasts.copy(deep=True)
    runner.forecast(
        **_realtime_options(
            first_forecast_horizon=1,
            quantiles=probabilities,
        )
    )
    quantiles_before = runner.quantiles.copy(deep=True)

    model.corruption = corruption
    options = _realtime_options(
        first_forecast_horizon=1,
        quantiles=probabilities,
        parallel=parallel,
    )
    if parallel:
        options.update(batch_size=1, max_workers=2)
    with pytest.raises(ValueError, match=message):
        runner.forecast(**options)

    pd.testing.assert_frame_equal(runner.quantiles, quantiles_before)
    pd.testing.assert_frame_equal(data.forecasts, point_before)
