"""Tests for quantile regression estimators and the estimator registry."""

import numpy as np
import pytest

from forecast_realtime.models.quantile_regression import (
    FrequentistQuantileEstimator,
    QuantileFit,
    fit_linear_quantile,
    resolve_estimator,
)


def sample(n: int = 100, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1])
    y = 0.5 + 1.5 * x1 + (1.0 + 0.5 * np.abs(x1)) * rng.normal(size=n)
    return y, X


def test_quantile_fit_shapes_and_draws_none():
    y, X = sample()
    quantiles = (0.16, 0.5, 0.84)
    fit = FrequentistQuantileEstimator().fit(y, X, quantiles)

    assert isinstance(fit, QuantileFit)
    assert fit.coefficients.shape == (2, 3)
    assert fit.quantiles == quantiles
    assert fit.draws is None
    for j, tau in enumerate(quantiles):
        np.testing.assert_allclose(fit.coefficients[:, j], fit_linear_quantile(y, X, tau))
        np.testing.assert_array_equal(fit.coefficients_for(tau), fit.coefficients[:, j])


def test_quantile_fit_rejects_inconsistent_shapes():
    with pytest.raises(ValueError):
        QuantileFit(coefficients=np.zeros((2, 3)), quantiles=(0.1, 0.5))
    with pytest.raises(ValueError):
        QuantileFit(coefficients=np.zeros(3), quantiles=(0.1, 0.5, 0.9))
    with pytest.raises(ValueError):
        QuantileFit(
            coefficients=np.zeros((2, 3)),
            quantiles=(0.1, 0.5, 0.9),
            draws=np.zeros((10, 3, 3)),
        )
    fit = QuantileFit(
        coefficients=np.zeros((2, 3)),
        quantiles=(0.1, 0.5, 0.9),
        draws=np.zeros((10, 2, 3)),
    )
    assert fit.draws.shape == (10, 2, 3)


def test_coefficients_for_unknown_level_raises():
    fit = QuantileFit(
        coefficients=np.arange(6.0).reshape(2, 3), quantiles=(0.1, 0.5, 0.9)
    )
    np.testing.assert_array_equal(fit.coefficients_for(0.5 + 1e-12), [1.0, 4.0])
    with pytest.raises(ValueError, match=r"0\.25.*0\.1, 0\.5, 0\.9"):
        fit.coefficients_for(0.25)


def test_predict_matches_matrix_product():
    y, X = sample()
    fit = FrequentistQuantileEstimator().fit(y, X, (0.1, 0.5, 0.9))
    X_new = X[:5]
    np.testing.assert_allclose(fit.predict(X_new), X_new @ fit.coefficients)
    assert fit.predict(X_new).shape == (5, 3)


def test_resolve_estimator_string_and_instance():
    resolved = resolve_estimator("frequentist")
    assert isinstance(resolved, FrequentistQuantileEstimator)
    assert resolved.name == "frequentist"
    assert isinstance(
        resolve_estimator("frequentist", {"solver": "highs"}),
        FrequentistQuantileEstimator,
    )

    instance = FrequentistQuantileEstimator()
    assert resolve_estimator(instance) is instance


def test_resolve_estimator_rejects_unknown():
    with pytest.raises(ValueError, match="frequentist"):
        resolve_estimator("bayesian")
    with pytest.raises(ValueError):
        resolve_estimator(object())


def test_resolve_estimator_rejects_options_with_instance():
    with pytest.raises(ValueError, match="options"):
        resolve_estimator(FrequentistQuantileEstimator(), {"solver": "highs"})


def test_frequentist_rejects_unknown_solver():
    with pytest.raises(ValueError, match="highs"):
        FrequentistQuantileEstimator(solver="fnm")


def test_fit_sorts_unsorted_quantiles():
    y, X = sample()
    fit = FrequentistQuantileEstimator().fit(y, X, (0.9, 0.1, 0.5))

    assert fit.quantiles == (0.1, 0.5, 0.9)
    for j, tau in enumerate(fit.quantiles):
        np.testing.assert_allclose(
            fit.coefficients[:, j], fit_linear_quantile(y, X, tau), atol=1e-8
        )


def test_fit_passes_terms_through():
    y, X = sample()
    estimator = FrequentistQuantileEstimator()
    fit = estimator.fit(y, X, (0.5,), terms=("Intercept", "x1"))
    assert fit.terms == ("Intercept", "x1")
    assert estimator.fit(y, X, (0.5,)).terms is None


def test_quantile_fit_rejects_unsorted_or_duplicate_levels():
    for quantiles in ((0.5, 0.1), (0.5, 0.5), (0.0, 0.5)):
        with pytest.raises(ValueError, match="sorted, distinct"):
            QuantileFit(coefficients=np.zeros((2, 2)), quantiles=quantiles)


@pytest.mark.parametrize("quantiles", [("0.5",), (None,), None, (True,)])
def test_quantile_fit_rejects_non_numeric_levels(quantiles):
    with pytest.raises(ValueError, match="sorted, distinct"):
        QuantileFit(coefficients=np.zeros((2, 1)), quantiles=quantiles)


@pytest.mark.parametrize("tau", ["0.5", None, True, 1.5, float("nan")])
def test_coefficients_for_rejects_invalid_tau(tau):
    fit = QuantileFit(coefficients=np.zeros((2, 1)), quantiles=(0.5,))
    with pytest.raises(ValueError, match="tau must lie strictly between 0 and 1"):
        fit.coefficients_for(tau)


def test_quantile_fit_terms_length_checked():
    with pytest.raises(ValueError, match="terms"):
        QuantileFit(np.zeros((2, 1)), (0.5,), terms=("Intercept",))
    fit = QuantileFit(np.zeros((2, 1)), (0.5,), terms=["Intercept", "x1"])
    assert fit.terms == ("Intercept", "x1")


def test_quantile_fit_arrays_read_only_and_copied():
    coefficients = np.zeros((2, 1))
    draws = np.zeros((4, 2, 1))
    fit = QuantileFit(coefficients, (0.5,), draws=draws)

    coefficients[0, 0] = 1.0
    draws[0, 0, 0] = 1.0
    assert fit.coefficients[0, 0] == 0.0
    assert fit.draws is not None
    assert fit.draws[0, 0, 0] == 0.0
    with pytest.raises(ValueError):
        fit.coefficients[0, 0] = 2.0
    with pytest.raises(ValueError):
        fit.draws[0, 0, 0] = 2.0


def test_quantile_fit_equality_does_not_raise():
    fit_a = QuantileFit(np.zeros((2, 2)), (0.1, 0.9))
    fit_b = QuantileFit(np.zeros((2, 2)), (0.1, 0.9))
    assert (fit_a == fit_b) is False
    assert fit_a == fit_a


def test_resolve_estimator_rejects_unknown_options():
    with pytest.raises(ValueError, match="bogus"):
        resolve_estimator("frequentist", {"bogus": 1})


def test_resolve_estimator_requires_name():
    class Nameless:
        def fit(self, y, X, quantiles, terms=None):
            raise NotImplementedError

    with pytest.raises(ValueError, match="name"):
        resolve_estimator(Nameless())
