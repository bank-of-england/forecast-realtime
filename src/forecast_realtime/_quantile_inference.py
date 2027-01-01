r"""Bootstrap inference for linear quantile regression coefficients.

Three resampling schemes are provided, each returning draws of the coefficient
matrix :math:`\hat B` (K regressors by Q levels):

- ``"block"``: the overlapping moving-block bootstrap of Künsch (1989), which
  resamples runs of consecutive rows (y_t, x_t) and so keeps the serial
  dependence within each block (as in the MTP ``overlapping_bst_SL``).
- ``"pairs"``: the iid (x, y) pairs bootstrap (quantreg ``boot.rq``, "xy").
- ``"wild"``: the wild bootstrap of Feng, He and Hu (2011), which keeps the
  design fixed and perturbs the residuals (quantreg ``boot.rq``, "wild", and
  MATRX ``dowildbootstrap``).

``summarise_intervals`` turns the draws into normal or percentile intervals.
All randomness comes from a local ``np.random.Generator``; the global NumPy
state is never touched.
"""

import math
from collections.abc import Callable

import numpy as np
from scipy import stats

from ._quantile_estimators import QuantileFit
from ._quantile_kernel import _validate_data, _validate_tau, validate_quantiles

BOOTSTRAP_METHODS: tuple[str, ...] = ("block", "pairs", "wild")
INTERVAL_METHODS: tuple[str, ...] = ("normal", "percentile")


def _is_int(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def moving_block_indices(n: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    """Draw row indices for one overlapping moving-block bootstrap sample.

    Block starts are drawn uniformly from ``0, ..., n - block_size`` and each
    contributes the run ``start, ..., start + block_size - 1``. ``ceil(n /
    block_size)`` blocks are drawn and the concatenation is truncated to ``n``,
    so every sample has exactly ``n`` rows (drawing ``floor(n / block_size)``
    blocks would give shorter samples whenever ``block_size`` does not divide
    ``n``).

    Parameters
    ----------
    n : int
        Number of observations, at least 1.
    block_size : int
        Block length, between 1 and ``n``.
    rng : np.random.Generator
        Source of randomness.

    Returns
    -------
    np.ndarray
        Integer indices of length ``n``, each in ``[0, n)``.

    Raises
    ------
    ValueError
        If ``n`` or ``block_size`` is not an integer, or ``block_size`` is not
        between 1 and ``n``.
    """
    if not _is_int(n) or n < 1:
        raise ValueError(f"n must be a positive integer; got {n!r}.")
    if not _is_int(block_size) or not 1 <= block_size <= n:
        raise ValueError(
            f"block_size must be an integer between 1 and n={n}; got {block_size!r}."
        )
    n_blocks = math.ceil(n / block_size)
    starts = rng.integers(0, n - block_size + 1, size=n_blocks)
    return (starts[:, None] + np.arange(block_size)[None, :]).ravel()[:n]


def pairs_indices(n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n`` row indices independently and with replacement.

    Parameters
    ----------
    n : int
        Number of observations, at least 1.
    rng : np.random.Generator
        Source of randomness.

    Returns
    -------
    np.ndarray
        Integer indices of length ``n``, each in ``[0, n)``.

    Raises
    ------
    ValueError
        If ``n`` is not a positive integer.
    """
    if not _is_int(n) or n < 1:
        raise ValueError(f"n must be a positive integer; got {n!r}.")
    return rng.integers(0, n, size=n)


def _wild_weights(n: int, tau: float, rng: np.random.Generator) -> np.ndarray:
    r"""Draw Feng–He–Hu wild bootstrap weights.

    Each weight is :math:`-2\tau` with probability :math:`\tau` and
    :math:`2(1-\tau)` otherwise. So :math:`P(w < 0) = \tau`: the
    :math:`\tau`-quantile of :math:`w` is 0 and the quantile score
    :math:`\psi_\tau(w) = \tau - \mathbf 1[w < 0]` has mean zero. The raw mean
    :math:`E[w] = 2(1 - 2\tau)` is zero only at :math:`\tau = 0.5`.
    """
    negative = rng.random(n) < tau
    return np.where(negative, -2.0 * tau, 2.0 * (1.0 - tau))


def _hat_diagonal(X: np.ndarray) -> np.ndarray:
    # SVD with a rank cut-off keeps leverages correct for rank-deficient designs.
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    tol = s.max(initial=0.0) * max(X.shape) * np.finfo(float).eps
    U = U[:, s > tol]
    return np.sum(U**2, axis=1)


def _wild_residuals(
    y: np.ndarray, X: np.ndarray, beta: np.ndarray, tau: float
) -> np.ndarray:
    r"""Residuals with the Feng–He–Hu finite-sample correction.

    :math:`r_c = r + h_{ii}(\tau - \mathbf 1[r < 0]) / \hat f(0)`, where
    :math:`h_{ii}` is the leverage of row i and :math:`\hat f(0)` a Gaussian
    kernel density estimate (Silverman bandwidth) of the residuals at 0. The
    correction is skipped when the density cannot be estimated.
    """
    r = y - X @ beta
    try:
        f0 = float(stats.gaussian_kde(r, bw_method="silverman")(0.0)[0])
    except (np.linalg.LinAlgError, ValueError):
        return r
    if not np.isfinite(f0) or f0 <= 0.0:
        return r
    return r + _hat_diagonal(X) * (tau - (r < 0)) / f0


def wild_bootstrap_responses(
    y: np.ndarray,
    X: np.ndarray,
    coefficients: np.ndarray,
    tau: float,
    rng: np.random.Generator,
) -> np.ndarray:
    r"""Generate one wild bootstrap response vector with the design held fixed.

    Following Feng, He and Hu (2011), :math:`y^* = X\hat\beta(\tau) + w\,|r_c|`,
    where :math:`r_c` are the leverage-corrected residuals and :math:`w` are
    weights equal to :math:`-2\tau` with probability :math:`\tau` and
    :math:`2(1-\tau)` otherwise, so that 0 is the :math:`\tau`-quantile of
    :math:`w`. The raw mean of :math:`w` is :math:`2(1-2\tau)`, zero only at
    the median; it is the quantile score, not :math:`w`, that is mean zero.

    Parameters
    ----------
    y : np.ndarray
        Response vector of length n.
    X : np.ndarray
        Design matrix of shape (n, K), treated as fixed.
    coefficients : np.ndarray
        Point estimate :math:`\hat\beta(\tau)` of length K.
    tau : float
        Quantile level in (0, 1).
    rng : np.random.Generator
        Source of randomness.

    Returns
    -------
    np.ndarray
        Bootstrap responses of length n.
    """
    tau = _validate_tau(tau)
    y, X = _validate_data(y, X)
    beta = np.asarray(coefficients, dtype=float).ravel()
    residuals = _wild_residuals(y, X, beta, tau)
    return X @ beta + _wild_weights(len(y), tau, rng) * np.abs(residuals)


def _validate_bootstrap_options(
    method: str, n_boot: int, block_size: int | None, seed: object
) -> None:
    if method not in BOOTSTRAP_METHODS:
        raise ValueError(
            f"method must be one of 'block', 'pairs' or 'wild'; got {method!r}."
        )
    if not _is_int(n_boot) or n_boot < 2:
        raise ValueError(f"n_boot must be an integer of at least 2; got {n_boot!r}.")
    if method == "block":
        if block_size is None:
            raise ValueError("block_size is required when method='block'.")
        if not _is_int(block_size) or block_size < 1:
            raise ValueError(
                f"block_size must be a positive integer; got {block_size!r}."
            )
    elif block_size is not None:
        raise ValueError(
            f"block_size applies only to method='block'; got block_size="
            f"{block_size!r} with method={method!r}."
        )
    valid_seed = seed is None or isinstance(seed, np.random.SeedSequence)
    if not valid_seed and not (_is_int(seed) and seed >= 0):
        raise ValueError(
            "seed must be None, a non-negative integer or a "
            f"numpy.random.SeedSequence; got {seed!r}."
        )


def _validate_interval_options(ci: str, level: float) -> None:
    if ci not in INTERVAL_METHODS:
        raise ValueError(f"ci must be one of 'normal' or 'percentile'; got {ci!r}.")
    valid = isinstance(level, (int, float, np.integer, np.floating)) and not isinstance(
        level, bool
    )
    if not valid or not 0.0 < float(level) < 1.0:
        raise ValueError(f"level must be a number strictly in (0, 1); got {level!r}.")


def bootstrap_coefficients(
    y: np.ndarray,
    X: np.ndarray,
    quantiles: tuple[float, ...],
    fit: Callable[[np.ndarray, np.ndarray, tuple[float, ...]], QuantileFit],
    *,
    method: str = "block",
    n_boot: int = 1000,
    block_size: int | None = None,
    seed: int | np.random.SeedSequence | None = None,
) -> np.ndarray:
    """Draw bootstrap replicates of the quantile regression coefficients.

    For ``"block"`` and ``"pairs"`` the rows ``(y, X)`` are resampled and all
    levels are refitted together. For ``"wild"`` the point estimate
    ``fit(y, X, quantiles)`` is computed once; then, for each level, responses
    are regenerated with that level's weights and only that level is refitted.
    The wild and pairs schemes treat ``X`` as exogenous, so regressors that are
    lags of the target are not regenerated.

    Parameters
    ----------
    y : np.ndarray
        Response vector of length n.
    X : np.ndarray
        Design matrix of shape (n, K).
    quantiles : tuple[float, ...]
        Levels to estimate; the result follows their sorted order.
    fit : Callable[[np.ndarray, np.ndarray, tuple[float, ...]], QuantileFit]
        Fitting function, for example ``FrequentistQuantileEstimator().fit``.
    method : str
        ``"block"`` (default), ``"pairs"`` or ``"wild"``.
    n_boot : int
        Number of replicates, at least 2. Default is 1000.
    block_size : int | None
        Block length, required for ``"block"`` (between 1 and n - 1) and not
        allowed otherwise.
    seed : int | np.random.SeedSequence | None
        Seed for a local ``np.random.default_rng``. Default None (fresh entropy).

    Returns
    -------
    np.ndarray
        Float array of shape (n_boot, K, Q).

    Raises
    ------
    ValueError
        If an option is invalid or ``block_size`` is not smaller than n.
    """
    _validate_bootstrap_options(method, n_boot, block_size, seed)
    quantiles = validate_quantiles(quantiles)
    y, X = _validate_data(y, X)
    n, K = X.shape
    if method == "block" and block_size >= n:
        raise ValueError(
            f"block_size={block_size} must be smaller than the n={n} observations "
            "available, or every resample repeats the original sample."
        )
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, K, len(quantiles)))

    if method == "wild":
        estimate = fit(y, X, quantiles)
        for j, tau in enumerate(quantiles):
            beta = estimate.coefficients[:, j]
            fitted = X @ beta
            scale = np.abs(_wild_residuals(y, X, beta, tau))
            for b in range(n_boot):
                y_star = fitted + _wild_weights(n, tau, rng) * scale
                draws[b, :, j] = fit(y_star, X, (tau,)).coefficients[:, 0]
        return draws

    for b in range(n_boot):
        if method == "block":
            idx = moving_block_indices(n, block_size, rng)
        else:
            idx = pairs_indices(n, rng)
        draws[b] = fit(y[idx], X[idx], quantiles).coefficients
    return draws


def summarise_intervals(
    estimate: np.ndarray,
    draws: np.ndarray,
    *,
    ci: str = "normal",
    level: float = 0.68,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Turn bootstrap draws into lower and upper interval bounds.

    ``"normal"`` gives :math:`\hat\beta \pm z\,\mathrm{sd}^*` with
    :math:`z = \Phi^{-1}(1/2 + \text{level}/2)` and the bootstrap standard
    deviation (``ddof=1``). ``"percentile"`` gives the
    :math:`(1 \mp \text{level})/2` quantiles of the draws.

    Parameters
    ----------
    estimate : np.ndarray
        Point estimates of shape (K, Q).
    draws : np.ndarray
        Bootstrap draws of shape (B, K, Q) with B at least 2.
    ci : str
        ``"normal"`` (default) or ``"percentile"``.
    level : float
        Coverage strictly in (0, 1). Default is 0.68.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Lower and upper bounds, each of shape (K, Q).

    Raises
    ------
    ValueError
        If ``ci`` or ``level`` is invalid or the shapes are inconsistent.
    """
    _validate_interval_options(ci, level)
    estimate = np.asarray(estimate, dtype=float)
    draws = np.asarray(draws, dtype=float)
    if estimate.ndim != 2 or draws.ndim != 3 or draws.shape[1:] != estimate.shape:
        raise ValueError(
            "estimate must have shape (K, Q) and draws shape (B, K, Q); got "
            f"{estimate.shape} and {draws.shape}."
        )
    if draws.shape[0] < 2:
        raise ValueError(f"At least 2 draws are required; got {draws.shape[0]}.")
    level = float(level)
    if ci == "normal":
        half = stats.norm.ppf(0.5 + level / 2) * draws.std(axis=0, ddof=1)
        return estimate - half, estimate + half
    lower, upper = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return lower, upper
