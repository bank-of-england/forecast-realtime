"""Tests for the linear quantile regression model."""

import warnings

import numpy as np
import pandas as pd
import pytest

import forecast_realtime as rt
from forecast_realtime.models.quantile_regression import (
    DEFAULT_QUANTILES,
    ForecastQuantileRegression,
    FrequentistQuantileEstimator,
    QuantileFit,
)

from .sample_regression import sample_regression_data

GRID = (0.1, 0.5, 0.9)
COLUMNS = ["date", "variable", "quantile", "value"]


def _data(n_train=41, n_future=3, seed=0):
    """Monthly heteroskedastic data: the noise scale grows with |x|."""
    index = pd.date_range("2015-01-31", periods=n_train + n_future, freq="ME")
    rng = np.random.default_rng(seed)
    x = rng.normal(size=len(index))
    z = rng.normal(size=len(index))
    noise = (0.5 + 0.5 * np.abs(x)) * rng.normal(size=len(index))
    target = pd.DataFrame(
        {"target": (1.0 + 2.0 * x - 0.5 * z + noise)[:n_train]}, index=index[:n_train]
    )
    regressors = pd.DataFrame({"x": x, "z": z}, index=index)
    return target, regressors.iloc[:n_train], regressors.iloc[n_train:]


def _sample(n_train=61, n_test=4):
    y_train, X_train, y_test, X_test, _ = sample_regression_data(
        n_train=n_train, n_test=n_test, noise_std=0.5, random_seed=3
    )
    return y_train, X_train, X_test


def _design(model):
    """The intercept-first design LinearRegression builds for OLS."""
    return np.column_stack([np.ones(len(model.y)), model.X.to_numpy(float)])


def _wide(result):
    return result.pivot(index="date", columns="quantile", values="value")


def test_direct_quantiles_per_horizon():
    y, X, future = _sample()
    steps = 3
    model = ForecastQuantileRegression(steps=steps, quantiles=GRID).fit(y, X=X)

    result = model.forecast(steps=steps, X=future, quantiles=list(GRID))

    assert list(result.columns) == COLUMNS
    assert len(result) == steps * len(GRID)
    assert set(result["variable"]) == {"target"}
    origin = np.concatenate([[1.0], future.iloc[0].to_numpy(float)])
    expected = np.vstack(
        [origin @ model.quantile_fits_[h].coefficients for h in range(steps)]
    )
    np.testing.assert_allclose(_wide(result).to_numpy(), expected, atol=1e-12)
    assert not np.allclose(
        model.quantile_fits_[0].coefficients, model.quantile_fits_[1].coefficients
    )


def test_point_forecast_equals_median_quantile():
    y, X, future = _sample()
    model = ForecastQuantileRegression(steps=3, quantiles=GRID).fit(y, X=X)

    point = model.forecast(steps=3, X=future)
    density = model.forecast(steps=3, X=future, quantiles=[0.5])

    np.testing.assert_allclose(density["value"], point["value"], atol=1e-12)
    for h in range(4):
        np.testing.assert_array_equal(
            np.ravel(model.betas_[h]), model.quantile_fits_[h].coefficients_for(0.5)
        )


def test_true_requests_subset_of_default_grid():
    y, X, future = _data()
    model = ForecastQuantileRegression(forecast_strategy="recursive").fit(y, X=X)

    assert model.quantiles == DEFAULT_QUANTILES
    result = model.forecast(steps=len(future), X=future, quantiles=True)

    assert result["quantile"].drop_duplicates().tolist() == [0.16, 0.5, 0.84]
    assert len(result) == 3 * len(future)


def test_unfitted_level_raises():
    y, X, future = _data()
    model = ForecastQuantileRegression(forecast_strategy="recursive", quantiles=GRID).fit(
        y, X=X
    )

    with pytest.raises(ValueError, match=r"0\.25.*0\.1, 0\.5, 0\.9.*quantiles="):
        model.forecast(steps=len(future), X=future, quantiles=[0.25, 0.5])


def test_median_always_fitted():
    y, X, _ = _data()
    model = ForecastQuantileRegression(
        forecast_strategy="recursive", quantiles=(0.9, 0.1)
    ).fit(y, X=X)

    assert model.quantiles == (0.1, 0.5, 0.9)
    assert model.quantile_fits_[0].quantiles == (0.1, 0.5, 0.9)


def _crossing_model(crossing):
    y, X, future = _data()
    model = ForecastQuantileRegression(
        forecast_strategy="recursive", quantiles=GRID, crossing=crossing
    ).fit(y, X=X)
    fit = model.quantile_fits_[0]
    # Reversing the columns makes every forecast density decreasing in tau.
    model.quantile_fits_[0] = QuantileFit(
        fit.coefficients[:, ::-1], fit.quantiles, terms=fit.terms
    )
    return model, future


def test_output_never_crosses():
    model, future = _crossing_model("rearrange")
    rows = np.column_stack([np.ones(len(future)), future.to_numpy(float)])
    raw = rows @ model.quantile_fits_[0].coefficients
    assert (np.diff(raw, axis=1) < 0).any()

    with pytest.warns(UserWarning, match="Rearranged 3 of 3 densities"):
        result = model.forecast(steps=len(future), X=future, quantiles=list(GRID))

    values = _wide(result).to_numpy()
    assert (np.diff(values, axis=1) >= 0).all()
    np.testing.assert_allclose(values, np.sort(raw, axis=1), atol=1e-12)


def test_crossing_error_mode_raises():
    model, future = _crossing_model("error")

    with pytest.raises(ValueError, match="not non-decreasing in quantile"):
        model.forecast(steps=len(future), X=future, quantiles=list(GRID))


def test_rearranged_subset_matches_full_grid():
    model, future = _crossing_model("rearrange")

    with pytest.warns(UserWarning, match="Rearranged"):
        full = _wide(model.forecast(steps=len(future), X=future, quantiles=list(GRID)))
    for level in GRID:
        with pytest.warns(UserWarning, match="Rearranged"):
            alone = model.forecast(steps=len(future), X=future, quantiles=[level])
        np.testing.assert_allclose(
            alone["value"].to_numpy(), full[level].to_numpy(), atol=1e-12
        )


def test_rearranged_subset_review_example():
    dates = pd.date_range("2020-01-31", periods=5, freq="ME")
    X = pd.DataFrame({"x": [0, 0, 0, 1, 2]}, index=dates)
    y = pd.DataFrame({"y": [-1, 0, 1, 0]}, index=dates[:4])
    model = ForecastQuantileRegression(
        quantiles=GRID, forecast_strategy="recursive", crossing="rearrange"
    ).fit(y, X=X.iloc[:4])

    def p10(levels):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rows = model.forecast(steps=1, X=X.iloc[4:], quantiles=levels)
        return rows.loc[rows["quantile"] == 0.1, "value"].item()

    assert p10([0.1]) == p10(list(GRID))


def test_error_policy_ignores_omitted_crossing_level():
    model, future = _crossing_model("error")
    rows = np.column_stack([np.ones(len(future)), future.to_numpy(float)])
    raw = rows @ model.quantile_fits_[0].coefficients

    result = model.forecast(steps=len(future), X=future, quantiles=[0.1])

    np.testing.assert_allclose(result["value"].to_numpy(), raw[:, 0], atol=1e-12)
    with pytest.raises(ValueError, match="not non-decreasing in quantile"):
        model.forecast(steps=len(future), X=future, quantiles=[0.1, 0.9])


def test_point_forecast_remains_raw_median():
    y, X, future = _data()
    model = ForecastQuantileRegression(
        forecast_strategy="recursive", quantiles=GRID, crossing="rearrange"
    ).fit(y, X=X)
    fit = model.quantile_fits_[0]
    shifted = fit.coefficients.copy()
    shifted[0, 1] += 100.0  # push the median above the 0.9 level
    model.quantile_fits_[0] = QuantileFit(shifted, fit.quantiles, terms=fit.terms)
    rows = np.column_stack([np.ones(len(future)), future.to_numpy(float)])

    point = model.forecast(steps=len(future), X=future)
    with pytest.warns(UserWarning, match="Rearranged"):
        median = model.forecast(steps=len(future), X=future, quantiles=[0.5])

    np.testing.assert_allclose(point["value"].to_numpy(), rows @ np.ravel(model.beta_))
    np.testing.assert_allclose(
        median["value"].to_numpy(), rows @ fit.coefficients[:, 2], atol=1e-12
    )


def test_recursive_rejects_y_lags():
    y, X, future = _data()
    model = ForecastQuantileRegression(forecast_strategy="recursive", quantiles=GRID).fit(
        y, X=X, y_lags=1
    )

    assert not model.forecast(steps=2, X=future).empty
    with pytest.raises(ValueError, match="Recursive quantiles do not support target"):
        model.forecast(steps=2, X=future, quantiles=[0.1, 0.9])


def test_recursive_without_lags_matches_direct_h1():
    y, X, future = _data()
    recursive = ForecastQuantileRegression(
        forecast_strategy="recursive", quantiles=GRID
    ).fit(y, X=X)
    direct = ForecastQuantileRegression(steps=1, quantiles=GRID).fit(y, X=X)

    expected = recursive.forecast(steps=1, X=future, quantiles=list(GRID))
    pd.testing.assert_frame_equal(
        direct.forecast(steps=1, X=future, quantiles=list(GRID)), expected
    )


def test_recursive_quantiles_use_one_row_per_step():
    y, X, future = _data()
    model = ForecastQuantileRegression(forecast_strategy="recursive", quantiles=GRID).fit(
        y, X=X
    )

    result = model.forecast(steps=len(future), X=future, quantiles=list(GRID))

    rows = np.column_stack([np.ones(len(future)), future.to_numpy(float)])
    expected = rows @ model.quantile_fits_[0].coefficients
    np.testing.assert_allclose(_wide(result).to_numpy(), expected, atol=1e-12)
    assert _wide(result).index.equals(future.index)


@pytest.mark.parametrize("strategy", ["recursive", "direct"])
def test_fitted_values_contract(strategy):
    y, X, _ = _data()
    model = ForecastQuantileRegression(
        forecast_strategy=strategy, steps=2, quantiles=GRID
    ).fit(y, X=X)

    fitted = model.fitted_values_
    assert isinstance(fitted, pd.Series)
    assert fitted.name == "target"
    assert fitted.index.equals(model.y.index)
    median = _design(model) @ model.quantile_fits_[0].coefficients_for(0.5)
    np.testing.assert_allclose(fitted.to_numpy(), median, atol=1e-12)


def test_formula_and_dummies_supported():
    y, X, future = _data()
    extra = X.assign(unused=np.linspace(0.0, 1.0, len(X)))
    model = ForecastQuantileRegression(
        forecast_strategy="recursive", formula="target ~ x", quantiles=GRID
    ).fit(y, X=extra)
    assert model.quantile_fits_[0].terms == ("Intercept", "x")
    result = model.forecast(
        steps=len(future), X=future.assign(unused=1.0), quantiles=list(GRID)
    )
    assert len(result) == len(future) * len(GRID)

    dummy_date = y.index[4]
    model = ForecastQuantileRegression(forecast_strategy="recursive", quantiles=GRID).fit(
        y, X=X, dummies={"event": dummy_date}
    )
    fit = model.quantile_fits_[0]
    assert fit.terms == ("Intercept", "x", "z", "event")
    # Dummies are fitted jointly, never partialled out as for OLS.
    expected = FrequentistQuantileEstimator().fit(
        y.to_numpy(float).ravel(), _design(model), GRID
    )
    np.testing.assert_allclose(fit.coefficients, expected.coefficients, atol=1e-8)
    result = model.forecast(steps=len(future), X=future, quantiles=list(GRID))
    assert len(result) == len(future) * len(GRID)


def test_deterministic():
    y, X, future = _data()
    first = ForecastQuantileRegression(steps=2, quantiles=GRID).fit(y, X=X)
    second = ForecastQuantileRegression(steps=2, quantiles=GRID).fit(y, X=X)

    pd.testing.assert_frame_equal(
        first.forecast(steps=2, X=future, quantiles=list(GRID)),
        second.forecast(steps=2, X=future, quantiles=list(GRID)),
    )


def test_unknown_estimator_raises():
    with pytest.raises(ValueError, match="Unknown estimator"):
        ForecastQuantileRegression(steps=1, estimator="bayesian")
    with pytest.raises(ValueError, match="bogus"):
        ForecastQuantileRegression(steps=1, estimator_options={"bogus": 1})


def test_invalid_crossing_raises():
    with pytest.raises(ValueError, match="crossing"):
        ForecastQuantileRegression(steps=1, crossing="ignore")


def test_invalid_quantile_grid_raises():
    with pytest.raises(ValueError):
        ForecastQuantileRegression(steps=1, quantiles=(0.1, 1.0))


def test_direct_default_requires_steps():
    with pytest.raises(ValueError, match="steps"):
        ForecastQuantileRegression()


def test_quantile_fits_terms_and_shapes():
    y, X, _ = _sample()
    model = ForecastQuantileRegression(steps=2, quantiles=GRID).fit(y, X=X)

    assert sorted(model.quantile_fits_) == [0, 1, 2]
    for fit in model.quantile_fits_.values():
        assert fit.coefficients.shape == (3, len(GRID))
        assert fit.terms == ("Intercept", "x1", "x2")
        assert fit.quantiles == GRID

    recursive = ForecastQuantileRegression(
        forecast_strategy="recursive", quantiles=GRID
    ).fit(y, X=X)
    assert list(recursive.quantile_fits_) == [0]
    np.testing.assert_array_equal(
        np.ravel(recursive.beta_), recursive.quantile_fits_[0].coefficients_for(0.5)
    )


def test_matches_kernel_on_same_design():
    y, X, _ = _sample()
    steps = 2
    model = ForecastQuantileRegression(steps=steps, quantiles=GRID).fit(y, X=X)

    design = _design(model)
    target = model.y.to_numpy(float).ravel()
    n = len(target)
    for h in range(steps + 1):
        expected = FrequentistQuantileEstimator().fit(target[h:], design[: n - h], GRID)
        np.testing.assert_allclose(
            model.quantile_fits_[h].coefficients, expected.coefficients, atol=1e-8
        )


def test_custom_estimator_instance_is_used():
    class Recording(FrequentistQuantileEstimator):
        calls = 0

        def fit(self, y, X, quantiles, terms=None):
            Recording.calls += 1
            return super().fit(y, X, quantiles, terms=terms)

    y, X, _ = _data()
    estimator = Recording()
    model = ForecastQuantileRegression(steps=2, quantiles=GRID, estimator=estimator)
    model.fit(y, X=X)

    assert isinstance(model.estimator, Recording)
    assert Recording.calls == 3


def test_scale_option():
    y, X, future = _data()
    unscaled = ForecastQuantileRegression(
        forecast_strategy="recursive", quantiles=GRID
    ).fit(y, X=X)
    big = X.assign(x=1000.0 * X["x"])
    scaled = ForecastQuantileRegression(
        forecast_strategy="recursive", quantiles=GRID, scale=True
    ).fit(1000.0 * y, X=big)

    # Quantile regression is equivariant, so coefficients come back in raw units.
    units = np.array([[1000.0], [1.0], [1000.0]])
    expected = unscaled.quantile_fits_[0].coefficients * units
    np.testing.assert_allclose(
        scaled.quantile_fits_[0].coefficients, expected, rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        np.ravel(scaled.beta_), scaled.quantile_fits_[0].coefficients_for(0.5)
    )
    result = scaled.forecast(
        steps=len(future), X=future.assign(x=1000.0 * future["x"]), quantiles=[0.5]
    )
    point = unscaled.forecast(steps=len(future), X=future)
    np.testing.assert_allclose(
        result["value"], 1000.0 * point["value"], rtol=1e-6, atol=1e-6
    )


def test_public_export():
    assert "ForecastQuantileRegression" in rt.models.__all__
    assert rt.models.ForecastQuantileRegression is ForecastQuantileRegression


QUANTILE_HELPERS = (
    "DEFAULT_QUANTILES",
    "FrequentistQuantileEstimator",
    "QUANTILE_TOLERANCE",
    "QuantileEstimator",
    "QuantileFit",
    "apply_crossing_policy",
    "bootstrap_coefficients",
    "coefficients_by_vintage",
    "fit_linear_quantile",
    "moving_block_indices",
    "pairs_indices",
    "plot_coefficients",
    "rearrange_quantiles",
    "resolve_estimator",
    "summarise_intervals",
    "tick_loss",
    "validate_quantiles",
    "wild_bootstrap_responses",
)


def test_public_quantile_helpers_importable_from_model_module():
    import forecast_realtime.models.quantile_regression as module

    for name in QUANTILE_HELPERS:
        assert hasattr(module, name), name
        assert name in module.__all__, name
    assert "ForecastQuantileRegression" in module.__all__


def test_qreg_subpackage_removed():
    import importlib.util

    assert importlib.util.find_spec("forecast_realtime.qreg") is None


CI_GRID = (0.25, 0.5, 0.75)
TABLE_COLUMNS = ["horizon", "quantile", "term", "estimate", "lower", "upper"]


def _ci_model(steps=1, **kwargs):
    y, X, future = _data()
    model = ForecastQuantileRegression(steps=steps, quantiles=CI_GRID, **kwargs)
    return model.fit(y, X=X), future


def test_coefficients_schema_and_terms():
    model, _ = _ci_model(steps=2)

    table = model.coefficients()

    assert list(table.columns) == TABLE_COLUMNS
    assert len(table) == 3 * len(CI_GRID) * 3
    assert table["horizon"].dtype.kind == "i"
    assert table["quantile"].dtype == float
    for column in ("estimate", "lower", "upper"):
        assert table[column].dtype == float
    assert table["horizon"].drop_duplicates().tolist() == [0, 1, 2]
    for h, group in table.groupby("horizon", sort=False):
        fit = model.quantile_fits_[h]
        assert group["quantile"].drop_duplicates().tolist() == list(fit.quantiles)
        for j, (tau, block) in enumerate(group.groupby("quantile", sort=False)):
            assert block["term"].tolist() == ["Intercept", "x", "z"]
            assert tau == fit.quantiles[j]
            np.testing.assert_array_equal(block["estimate"], fit.coefficients[:, j])


def test_coefficients_terms_match_dummy_design():
    y, X, _ = _data()
    model = ForecastQuantileRegression(forecast_strategy="recursive", quantiles=GRID).fit(
        y, X=X, dummies={"event": y.index[4]}
    )

    table = model.coefficients()

    assert table["horizon"].unique().tolist() == [0]
    assert table["term"].iloc[:4].tolist() == ["Intercept", "x", "z", "event"]


def test_coefficients_ci_none_has_nan_bounds(monkeypatch):
    model, _ = _ci_model()

    def forbidden(*args, **kwargs):
        raise AssertionError("bootstrap must not run when ci=None")

    monkeypatch.setattr(
        "forecast_realtime.models.quantile_regression.bootstrap_coefficients", forbidden
    )
    table = model.coefficients()

    assert table["lower"].isna().all()
    assert table["upper"].isna().all()


@pytest.mark.parametrize("ci", ["normal", "percentile"])
def test_coefficients_ci_contains_estimate_typically(ci):
    model, _ = _ci_model()

    # Short blocks: with n=41, the default 24 leaves few distinct resamples.
    table = model.coefficients(ci=ci, n_boot=50, block_size=4, seed=0)

    assert np.isfinite(table[["lower", "upper"]].to_numpy()).all()
    inside = (table["lower"] <= table["estimate"]) & (table["estimate"] <= table["upper"])
    assert inside.mean() >= 0.9
    assert (table["lower"] <= table["upper"]).all()


def test_coefficients_reproducible_with_seed():
    model, future = _ci_model()
    before = model.forecast(steps=1, X=future, quantiles=list(CI_GRID))
    fits = {h: fit.coefficients.copy() for h, fit in model.quantile_fits_.items()}

    first = model.coefficients(ci="normal", method="pairs", n_boot=20, seed=7)
    second = model.coefficients(ci="normal", method="pairs", n_boot=20, seed=7)
    other = model.coefficients(ci="normal", method="pairs", n_boot=20, seed=8)

    pd.testing.assert_frame_equal(first, second)
    assert not np.allclose(first["lower"], other["lower"])
    from_sequence = model.coefficients(
        ci="normal", method="pairs", n_boot=20, seed=np.random.SeedSequence(7)
    )
    pd.testing.assert_frame_equal(first, from_sequence)
    pd.testing.assert_frame_equal(
        model.forecast(steps=1, X=future, quantiles=list(CI_GRID)), before
    )
    for h, coefficients in fits.items():
        np.testing.assert_array_equal(model.quantile_fits_[h].coefficients, coefficients)


def test_coefficients_require_fit():
    model = ForecastQuantileRegression(steps=1, quantiles=CI_GRID)
    with pytest.raises(AttributeError, match="not been fitted"):
        model.coefficients()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (dict(ci="basic"), "ci"),
        (dict(ci="normal", method="jackknife"), "method"),
        (dict(ci="normal", level=1.5), "level"),
        (dict(ci="normal", n_boot=1), "n_boot"),
        (dict(ci="normal", seed=True), "seed"),
        (dict(ci="normal", method="pairs", block_size=4), "block_size"),
        (dict(ci="normal", block_size=1000), r"block_size=1000.*n=41"),
        (dict(ci="normal", block_size=41), r"block_size=41.*n=41.*horizon 0"),
        (dict(method="jackknife"), "method"),
    ],
)
def test_coefficients_invalid_options(kwargs, match):
    model, _ = _ci_model()
    with pytest.raises(ValueError, match=match):
        model.coefficients(**kwargs)


def test_coefficients_default_block_size_quarterly(monkeypatch):
    import forecast_realtime.models.quantile_regression as module

    index = pd.date_range("2000-03-31", periods=30, freq="QE")
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=30)}, index=index)
    y = pd.DataFrame({"target": 1.0 + X["x"] + rng.normal(size=30)}, index=index)
    model = ForecastQuantileRegression(
        forecast_strategy="recursive", quantiles=CI_GRID
    ).fit(y, X=X)
    seen = []
    original = module.bootstrap_coefficients

    def spy(*args, **kwargs):
        seen.append(kwargs["block_size"])
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "bootstrap_coefficients", spy)
    model.coefficients(ci="normal", n_boot=5, seed=0)

    assert seen == [8]


def test_coefficients_default_block_size_monthly(monkeypatch):
    import forecast_realtime.models.quantile_regression as module

    y, X, _ = _data()
    model = ForecastQuantileRegression(
        forecast_strategy="recursive", quantiles=CI_GRID
    ).fit(y, X=X)
    seen = []
    original = module.bootstrap_coefficients

    def spy(*args, **kwargs):
        seen.append(kwargs["block_size"])
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "bootstrap_coefficients", spy)
    model.coefficients(ci="normal", n_boot=5, seed=0)

    assert seen == [24]


def test_block_size_equal_to_n_rejected_names_horizon():
    y, X, _ = _data(n_train=25)
    model = ForecastQuantileRegression(steps=1, quantiles=CI_GRID).fit(y, X=X)

    with pytest.raises(
        ValueError, match=r"block_size=24.*n=24.*horizon 1.*smaller block_size"
    ):
        model.coefficients(ci="percentile", n_boot=5, seed=0)


def test_default_block_size_uses_retained_quarter_ends(monkeypatch):
    import forecast_realtime.models.quantile_regression as module

    index = pd.date_range("2015-01-31", periods=60, freq="ME")
    rng = np.random.default_rng(3)
    position = index.month % 3
    X = pd.DataFrame(
        {
            "x1": np.where(position != 1, rng.normal(size=60), np.nan),
            "x2": np.where(position != 2, rng.normal(size=60), np.nan),
        },
        index=index,
    )
    y = pd.DataFrame({"target": rng.normal(size=60)}, index=index)
    model = ForecastQuantileRegression(
        forecast_strategy="recursive", quantiles=CI_GRID, drop_nans=True
    ).fit(y, X=X)
    seen = []
    original = module.bootstrap_coefficients

    def spy(*args, **kwargs):
        seen.append(kwargs["block_size"])
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "bootstrap_coefficients", spy)
    model.coefficients(ci="normal", n_boot=5, seed=0)

    assert len(model.y) == 20
    assert (model.y.index.month % 3 == 0).all()
    assert seen == [8]


def test_coefficients_wild_smoke():
    model, _ = _ci_model()

    table = model.coefficients(ci="percentile", method="wild", n_boot=20, seed=1)

    assert np.isfinite(table[["lower", "upper"]].to_numpy()).all()
    assert (table["lower"] <= table["upper"]).all()


def test_coefficients_with_scale():
    y, X, _ = _data()
    plain = ForecastQuantileRegression(
        forecast_strategy="recursive", quantiles=CI_GRID
    ).fit(y, X=X)
    scaled = ForecastQuantileRegression(
        forecast_strategy="recursive", quantiles=CI_GRID, scale=True
    ).fit(y, X=X)

    table = scaled.coefficients(ci="normal", method="pairs", n_boot=20, seed=2)

    assert np.isfinite(table[["lower", "upper"]].to_numpy()).all()
    np.testing.assert_allclose(
        table["estimate"], plain.coefficients()["estimate"], rtol=1e-6, atol=1e-6
    )
