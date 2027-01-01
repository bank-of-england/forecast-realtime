"""Tests for bootstrap inference on quantile regression coefficients."""

import numpy as np
import pytest
from scipy import stats

from forecast_realtime._quantile_inference import _wild_weights
from forecast_realtime.models.quantile_regression import (
    FrequentistQuantileEstimator,
    bootstrap_coefficients,
    moving_block_indices,
    pairs_indices,
    summarise_intervals,
    wild_bootstrap_responses,
)

FIT = FrequentistQuantileEstimator().fit


def sample(n: int = 80, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1])
    y = 0.5 + 1.5 * x1 + rng.normal(size=n)
    return y, X


def test_block_indices_contiguous():
    rng = np.random.default_rng(0)
    n, b = 23, 5
    idx = moving_block_indices(n, b, rng)

    assert idx.shape == (n,)
    assert idx.min() >= 0 and idx.max() < n
    blocks = [idx[i : i + b] for i in range(0, n, b)]
    for block in blocks:
        np.testing.assert_array_equal(np.diff(block), 1)
        assert block[0] <= n - b


@pytest.mark.parametrize(
    ("n", "block_size"), [(10, 0), (10, 11), (10, 2.5), (0, 1), (10, True), (5.0, 2)]
)
def test_block_indices_invalid(n, block_size):
    with pytest.raises(ValueError):
        moving_block_indices(n, block_size, np.random.default_rng(0))


def test_pairs_indices_range_and_replacement():
    idx = pairs_indices(50, np.random.default_rng(1))

    assert idx.shape == (50,)
    assert idx.min() >= 0 and idx.max() < 50
    assert len(np.unique(idx)) < 50
    with pytest.raises(ValueError):
        pairs_indices(0, np.random.default_rng(1))


@pytest.mark.parametrize("tau", [0.1, 0.25, 0.5, 0.9])
def test_wild_weights_mean_zero_and_tau_split(tau):
    w = _wild_weights(200_000, tau, np.random.default_rng(2))

    assert set(np.unique(w)) <= {-2 * tau, 2 * (1 - tau)}
    assert abs(np.mean(w < 0) - tau) < 0.005
    score = tau - (w < 0)
    assert abs(score.mean()) < 0.005
    assert abs(w.mean() - 2 * (1 - 2 * tau)) < 0.01
    if tau == 0.5:
        assert abs(w.mean()) < 0.01


def test_wild_responses_keep_design_and_shape():
    y, X = sample()
    beta = FIT(y, X, (0.5,)).coefficients[:, 0]
    X_before = X.copy()
    first = wild_bootstrap_responses(y, X, beta, 0.5, np.random.default_rng(3))
    again = wild_bootstrap_responses(y, X, beta, 0.5, np.random.default_rng(3))

    assert first.shape == y.shape
    np.testing.assert_array_equal(X, X_before)
    np.testing.assert_array_equal(first, again)
    assert not np.allclose(first, y)


def test_block_bootstrap_reproducible_with_seed():
    y, X = sample()
    state = np.random.get_state()
    kwargs = dict(method="block", n_boot=10, block_size=8)
    first = bootstrap_coefficients(y, X, (0.25, 0.5), FIT, seed=4, **kwargs)
    second = bootstrap_coefficients(y, X, (0.25, 0.5), FIT, seed=4, **kwargs)
    other = bootstrap_coefficients(y, X, (0.25, 0.5), FIT, seed=5, **kwargs)
    after = np.random.get_state()

    assert first.shape == (10, 2, 2)
    assert first.dtype == float
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)
    assert state[0] == after[0]
    np.testing.assert_array_equal(state[1], after[1])
    assert state[2:] == after[2:]


@pytest.mark.parametrize("method", ["pairs", "wild"])
def test_other_methods_shape(method):
    y, X = sample()
    draws = bootstrap_coefficients(
        y, X, (0.25, 0.75), FIT, method=method, n_boot=5, seed=0
    )

    assert draws.shape == (5, 2, 2)
    assert np.isfinite(draws).all()


def test_normal_and_percentile_intervals():
    estimate = np.array([[1.0, 2.0]])
    column = np.arange(1.0, 102.0)
    draws = np.stack([column, 2 * column], axis=1)[:, None, :]
    sd = np.array([[column.std(ddof=1), 2 * column.std(ddof=1)]])

    lower, upper = summarise_intervals(estimate, draws, ci="normal", level=0.9)
    z = stats.norm.ppf(0.95)
    np.testing.assert_allclose(lower, estimate - z * sd)
    np.testing.assert_allclose(upper, estimate + z * sd)

    lower, upper = summarise_intervals(estimate, draws, ci="percentile", level=0.9)
    np.testing.assert_allclose(lower, [[6.0, 12.0]])
    np.testing.assert_allclose(upper, [[96.0, 192.0]])


def test_bootstrap_sd_comparable_to_statsmodels_se():
    sm = pytest.importorskip("statsmodels.api")
    y, X = sample(n=300, seed=11)
    draws = bootstrap_coefficients(y, X, (0.5,), FIT, method="pairs", n_boot=200, seed=0)
    sd = draws[:, :, 0].std(axis=0, ddof=1)
    bse = sm.QuantReg(y, X).fit(q=0.5).bse

    ratio = sd / np.asarray(bse)
    assert np.all((ratio > 0.6) & (ratio < 1.6)), ratio


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(method="jackknife"),
        dict(method="pairs", n_boot=1),
        dict(method="pairs", n_boot=2.0),
        dict(method="pairs", seed=True),
        dict(method="pairs", seed=1.5),
        dict(method="pairs", block_size=4),
        dict(method="block"),
        dict(method="block", block_size=0),
        dict(method="block", block_size=80),
        dict(method="block", block_size=81),
    ],
)
def test_bootstrap_invalid_arguments(kwargs):
    y, X = sample()
    with pytest.raises(ValueError):
        bootstrap_coefficients(y, X, (0.5,), FIT, **kwargs)


@pytest.mark.parametrize(
    "kwargs", [dict(ci="basic"), dict(level=0.0), dict(level=1.0), dict(level=True)]
)
def test_summarise_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        summarise_intervals(np.zeros((1, 1)), np.zeros((3, 1, 1)), **kwargs)


def test_summarise_rejects_inconsistent_shapes():
    with pytest.raises(ValueError):
        summarise_intervals(np.zeros((2, 1)), np.zeros((3, 1, 1)))
