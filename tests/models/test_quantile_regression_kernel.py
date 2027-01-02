"""Tests for the quantile regression estimation kernel."""

import warnings

import numpy as np
import pytest

from forecast_realtime.models.quantile_regression import (
    DEFAULT_QUANTILES,
    apply_crossing_policy,
    fit_linear_quantile,
    rearrange_quantiles,
    tick_loss,
    validate_quantiles,
)


def heteroskedastic_sample(n: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Intercept plus two regressors with errors whose scale grows with x1."""
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0.0, 2.0, n)
    x2 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1, x2])
    y = 1.0 + 2.0 * x1 - 0.5 * x2 + (0.5 + x1) * rng.normal(size=n)
    return y, X


@pytest.fixture(scope="module")
def hetero() -> tuple[np.ndarray, np.ndarray]:
    return heteroskedastic_sample()


def test_default_quantiles_grid():
    assert len(DEFAULT_QUANTILES) == 21
    assert list(DEFAULT_QUANTILES) == sorted(DEFAULT_QUANTILES)
    for level in (0.05, 0.16, 0.5, 0.84, 0.95):
        assert level in DEFAULT_QUANTILES


def test_tick_loss_matches_definition():
    residuals = np.array([-2.0, -0.5, 0.0, 1.0, 3.0])
    tau = 0.3
    expected = sum(u * (tau - (u < 0)) for u in residuals)
    assert tick_loss(residuals, tau) == pytest.approx(expected)
    assert tick_loss(residuals, tau) == pytest.approx(0.7 * 2.5 + 0.3 * 4.0)
    with pytest.raises(ValueError, match="tau"):
        tick_loss(residuals, 1.0)


@pytest.mark.parametrize("tau", [0.1, 0.5, 0.9])
def test_intercept_only_recovers_empirical_quantile(tau):
    # n * tau is not an integer, so the sample tau-quantile is unique.
    rng = np.random.default_rng(1)
    y = rng.normal(size=201)
    beta = fit_linear_quantile(y, np.ones((201, 1)), tau)

    assert beta.shape == (1,)
    assert beta[0] == pytest.approx(np.quantile(y, tau, method="inverted_cdf"))
    best_sample_point = min(tick_loss(y - c, tau) for c in y)
    assert tick_loss(y - beta[0], tau) == pytest.approx(best_sample_point)


@pytest.mark.parametrize("tau", [0.05, 0.16, 0.5, 0.84, 0.95])
def test_lp_objective_not_worse_than_statsmodels(tau, hetero):
    sm = pytest.importorskip("statsmodels.api")
    y, X = hetero
    beta_lp = fit_linear_quantile(y, X, tau)
    beta_sm = sm.QuantReg(y, X).fit(q=tau).params

    loss_lp = tick_loss(y - X @ beta_lp, tau)
    loss_sm = tick_loss(y - X @ beta_sm, tau)
    assert loss_lp <= loss_sm * (1 + 1e-8)


@pytest.mark.parametrize("tau", [0.16, 0.5, 0.84])
def test_lp_coefficients_close_to_statsmodels(tau, hetero):
    # statsmodels uses IRLS, which only approximates the exact LP vertex.
    sm = pytest.importorskip("statsmodels.api")
    y, X = hetero
    beta_lp = fit_linear_quantile(y, X, tau)
    beta_sm = sm.QuantReg(y, X).fit(q=tau, max_iter=2000, p_tol=1e-10).params

    np.testing.assert_allclose(beta_lp, beta_sm, atol=1e-2)


@pytest.mark.parametrize("tau", [0.1, 0.5, 0.9])
def test_lp_minimises_tick_loss_against_perturbations(tau, hetero):
    y, X = hetero
    beta = fit_linear_quantile(y, X, tau)
    best = tick_loss(y - X @ beta, tau)

    rng = np.random.default_rng(2)
    for step in (1e-4, 1e-2, 1e-1):
        for _ in range(20):
            direction = rng.normal(size=beta.shape)
            perturbed = beta + step * direction
            assert tick_loss(y - X @ perturbed, tau) >= best - 1e-9


def test_fit_linear_quantile_validates_inputs():
    y, X = heteroskedastic_sample(n=20)
    for tau in (0.0, 1.0, -0.1, 1.5, np.nan):
        with pytest.raises(ValueError, match="tau"):
            fit_linear_quantile(y, X, tau)
    with pytest.raises(ValueError, match="rows"):
        fit_linear_quantile(y[:-1], X, 0.5)
    with pytest.raises(ValueError, match="2-D"):
        fit_linear_quantile(y, X[:, 0], 0.5)
    with pytest.raises(ValueError, match="1-D"):
        fit_linear_quantile(y[:, None], X, 0.5)
    y_bad = y.copy()
    y_bad[3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fit_linear_quantile(y_bad, X, 0.5)
    X_bad = X.copy()
    X_bad[0, 1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        fit_linear_quantile(y, X_bad, 0.5)


def test_fit_linear_quantile_rejects_empty_data():
    with pytest.raises(ValueError, match="observation"):
        fit_linear_quantile(np.zeros(0), np.zeros((0, 2)), 0.5)
    with pytest.raises(ValueError, match="column"):
        fit_linear_quantile(np.zeros(3), np.zeros((3, 0)), 0.5)


def test_rearrange_sorts_and_preserves_monotone_rows():
    values = np.array([[1.0, 2.0, 3.0], [3.0, 1.0, 2.0], [0.0, 0.0, 1.0]])
    rearranged = rearrange_quantiles(values)

    np.testing.assert_array_equal(rearranged[0], values[0])
    np.testing.assert_array_equal(rearranged[1], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(rearranged[2], values[2])
    np.testing.assert_array_equal(values[1], [3.0, 1.0, 2.0])


def test_crossing_policy_no_warning_when_monotone():
    values = np.array([[1.0, 1.0, 2.0], [0.0, 1.0, 5.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = apply_crossing_policy(values)
        result_error = apply_crossing_policy(values, crossing="error")

    np.testing.assert_array_equal(result, values)
    np.testing.assert_array_equal(result_error, values)


def test_crossing_policy_warns_with_counts():
    values = np.array([[1.0, 2.0, 3.0], [2.0, 1.5, 3.0], [4.0, 1.0, 2.0]])
    with pytest.warns(UserWarning) as record:
        result = apply_crossing_policy(values, crossing="rearrange")

    assert len(record) == 1
    message = str(record[0].message)
    assert message == (
        "Rearranged 2 of 3 densities because values were not non-decreasing in quantile "
        "(largest absolute change 3). Check the model that produced them."
    )
    np.testing.assert_array_equal(result, np.sort(values, axis=-1))


def test_crossing_policy_error_raises():
    values = np.array([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(
        ValueError,
        match=r"^1 of 2 densities have values that are not non-decreasing in quantile\.$",
    ):
        apply_crossing_policy(values, crossing="error")


def test_crossing_policy_rejects_unknown():
    values = np.array([[1.0, 2.0]])
    with pytest.raises(
        ValueError, match="crossing must be one of 'rearrange' or 'error'"
    ):
        apply_crossing_policy(values, crossing="ignore")


def test_validate_quantiles():
    assert validate_quantiles([0.9, 0.1, 0.5]) == (0.1, 0.5, 0.9)
    assert validate_quantiles((0.5,)) == (0.5,)
    for bad in ([True], [0.0, 0.5], [0.5, 1.0], [0.5, 0.5], [np.nan], [], ["0.5"]):
        with pytest.raises(ValueError):
            validate_quantiles(bad)


def test_validate_quantiles_near_duplicates_rejected():
    with pytest.raises(ValueError, match="distinct"):
        validate_quantiles([0.15, 0.1 + 0.05])


@pytest.mark.parametrize("tau", ["0.5", True, None, float("inf")])
def test_tau_rejects_invalid_types(tau):
    with pytest.raises(ValueError, match="tau must lie strictly between 0 and 1"):
        tick_loss(np.zeros(3), tau)


def test_tau_accepts_numpy_and_int_types():
    residuals = np.array([-1.0, 2.0])
    expected = tick_loss(residuals, 0.5)
    assert tick_loss(residuals, np.float64(0.5)) == pytest.approx(expected)
    assert tick_loss(residuals, np.float32(0.5)) == pytest.approx(expected)
    y, X = heteroskedastic_sample(n=20)
    np.testing.assert_allclose(
        fit_linear_quantile(y, X, np.float64(0.5)), fit_linear_quantile(y, X, 0.5)
    )


def test_rank_deficient_X_solves_with_optimal_objective(hetero):
    y, X = hetero
    X_dup = np.column_stack([X, X[:, 1]])
    tau = 0.3
    beta_dup = fit_linear_quantile(y, X_dup, tau)
    beta = fit_linear_quantile(y, X, tau)

    assert beta_dup.shape == (4,)
    loss_dup = tick_loss(y - X_dup @ beta_dup, tau)
    loss = tick_loss(y - X @ beta, tau)
    assert loss_dup == pytest.approx(loss, rel=1e-7)


def test_integer_n_tau_objective_matches_best_sample_point():
    # n * tau is an integer, so any point between two order statistics is optimal.
    rng = np.random.default_rng(3)
    y = rng.normal(size=20)
    tau = 0.5
    beta = fit_linear_quantile(y, np.ones((20, 1)), tau)

    best_sample_point = min(tick_loss(y - c, tau) for c in y)
    assert tick_loss(y - beta[0], tau) == pytest.approx(best_sample_point, abs=1e-9)


def test_apply_crossing_policy_1d_input():
    monotone = np.array([1.0, 2.0, 2.0, 3.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = apply_crossing_policy(monotone)
    assert result.shape == monotone.shape
    np.testing.assert_array_equal(result, monotone)

    crossing = np.array([1.0, 3.0, 2.0])
    with pytest.warns(UserWarning, match="Rearranged 1 of 1 densities"):
        rearranged = apply_crossing_policy(crossing)
    assert rearranged.shape == crossing.shape
    np.testing.assert_array_equal(rearranged, [1.0, 2.0, 3.0])
