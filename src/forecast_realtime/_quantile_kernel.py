"""Tick loss, the primal LP for linear quantile regression, and rearrangement."""

import math
import warnings
from collections.abc import Iterable

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

DEFAULT_QUANTILES: tuple[float, ...] = tuple(
    sorted({round(0.05 * k, 2) for k in range(1, 20)} | {0.16, 0.84})
)

QUANTILE_TOLERANCE: float = 1e-9

_REAL_TYPES = (int, float, np.integer, np.floating)


def _validate_tau(tau: float) -> float:
    message = f"tau must lie strictly between 0 and 1; got {tau!r}."
    if isinstance(tau, bool) or not isinstance(tau, _REAL_TYPES):
        raise ValueError(message)
    value = float(tau)
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError(message)
    return value


def validate_quantiles(quantiles: Iterable[float]) -> tuple[float, ...]:
    """Check a quantile grid and return it sorted.

    Parameters
    ----------
    quantiles : Iterable[float]
        Quantile levels. Each must be a finite real number strictly in (0, 1),
        and levels must be distinct (further apart than ``QUANTILE_TOLERANCE``).

    Returns
    -------
    tuple[float, ...]
        The levels as floats in increasing order.

    Raises
    ------
    ValueError
        If the grid is empty, contains booleans or non-numbers, levels outside
        (0, 1), non-finite values or duplicates.
    """
    levels = []
    for q in quantiles:
        if isinstance(q, bool) or not isinstance(q, _REAL_TYPES):
            raise ValueError(f"Quantile levels must be real numbers; got {q!r}.")
        if not math.isfinite(q) or not 0.0 < q < 1.0:
            raise ValueError(f"Quantile levels must lie strictly in (0, 1); got {q!r}.")
        levels.append(float(q))
    if not levels:
        raise ValueError("At least one quantile level is required.")
    levels.sort()
    if np.any(np.diff(levels) <= QUANTILE_TOLERANCE):
        raise ValueError(f"Quantile levels must be distinct; got {levels}.")
    return tuple(levels)


def tick_loss(residuals: np.ndarray, tau: float) -> float:
    r"""Sum of the check (tick) loss :math:`\sum_i \rho_\tau(u_i)`.

    The check function is :math:`\rho_\tau(u) = u\,(\tau - \mathbf 1[u < 0])`, so
    positive residuals cost :math:`\tau` per unit and negative ones
    :math:`1 - \tau`.

    Parameters
    ----------
    residuals : np.ndarray
        Residuals :math:`u = y - X\beta`.
    tau : float
        Quantile level in (0, 1).

    Returns
    -------
    float
        Total tick loss.
    """
    tau = _validate_tau(tau)
    u = np.asarray(residuals, dtype=float)
    return float(np.sum(u * (tau - (u < 0))))


def fit_linear_quantile(y: np.ndarray, X: np.ndarray, tau: float) -> np.ndarray:
    r"""Estimate linear quantile regression coefficients by solving the primal LP.

    Minimising :math:`\sum_i \rho_\tau(y_i - x_i'\beta)` is the linear programme

    .. math::

        \min_{\beta,u,v}\ \tau\mathbf 1'u + (1-\tau)\mathbf 1'v
        \quad \text{s.t.}\quad X\beta + u - v = y,\ u, v \ge 0,\ \beta \text{ free},

    where :math:`u` and :math:`v` are the positive and negative parts of the
    residual. It is solved with HiGHS to its default tolerances (about 1e-7).
    When the minimiser is not unique (for example :math:`n\tau` is an integer
    or ``X`` is rank deficient) any optimal solution may be returned, so compare
    objectives rather than coefficients. ``X`` is used as given, so include a
    column of ones for an intercept.

    Parameters
    ----------
    y : np.ndarray
        Response vector of length n.
    X : np.ndarray
        Design matrix of shape (n, K).
    tau : float
        Quantile level in (0, 1).

    Returns
    -------
    np.ndarray
        Coefficient vector :math:`\hat\beta(\tau)` of length K.

    Raises
    ------
    ValueError
        If ``tau`` is outside (0, 1), the shapes are inconsistent or the data
        are not finite.
    RuntimeError
        If the solver does not report success.
    """
    tau = _validate_tau(tau)
    y, X = _validate_data(y, X)
    A_eq, bounds = _build_lp(X)
    return _solve_quantile_lp(A_eq, bounds, y, tau, X.shape[1])


def _validate_data(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D; got shape {y.shape}.")
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D; got shape {X.shape}.")
    n = X.shape[0]
    if y.shape[0] != n:
        raise ValueError(f"y has {y.shape[0]} rows but X has {n} rows.")
    if n == 0:
        raise ValueError("At least one observation is required.")
    if X.shape[1] == 0:
        raise ValueError("X must have at least one column.")
    if not (np.isfinite(y).all() and np.isfinite(X).all()):
        raise ValueError("y and X must contain only finite values.")
    return y, X


def _build_lp(
    X: np.ndarray,
) -> tuple[sparse.csr_matrix, list[tuple[float | None, float | None]]]:
    # Decision vector z = [beta (K), u (n), v (n)].
    n, K = X.shape
    I_n = sparse.identity(n, format="csr")
    A_eq = sparse.hstack([sparse.csr_matrix(X), I_n, -I_n], format="csr")
    free: list[tuple[float | None, float | None]] = [(None, None)] * K
    nonneg: list[tuple[float | None, float | None]] = [(0.0, None)] * (2 * n)
    return A_eq, free + nonneg


def _solve_quantile_lp(
    A_eq: sparse.csr_matrix,
    bounds: list[tuple[float | None, float | None]],
    y: np.ndarray,
    tau: float,
    K: int,
) -> np.ndarray:
    n = y.shape[0]
    c = np.concatenate([np.zeros(K), tau * np.ones(n), (1 - tau) * np.ones(n)])
    result = linprog(c, A_eq=A_eq, b_eq=y, bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError(
            f"Quantile regression LP failed at tau={tau}: {result.message}"
        )
    return result.x[:K]


def rearrange_quantiles(values: np.ndarray) -> np.ndarray:
    """Sort values along the last (quantile) axis.

    On a finite grid of quantile levels, the monotone rearrangement of
    Chernozhukov, Fernández-Val and Galichon (2010, Econometrica) is a sort.

    Parameters
    ----------
    values : np.ndarray
        Values ordered by increasing quantile along the last axis.

    Returns
    -------
    np.ndarray
        A sorted copy of ``values``.
    """
    return np.sort(np.asarray(values, dtype=float), axis=-1)


def apply_crossing_policy(values: np.ndarray, crossing: str = "rearrange") -> np.ndarray:
    """Handle quantile crossing (a strict decrease across levels) in each row.

    Mirrors ``crossing`` in forecast_evaluation's ``DensityForecastData``.
    Ties are not crossings.

    Parameters
    ----------
    values : np.ndarray
        Either a 1-D array holding a single density (its shape is kept) or a
        2-D array of shape (n_rows, n_quantiles), ordered by increasing
        quantile along the last axis.
    crossing : str
        ``"rearrange"`` sorts crossing rows and emits one ``UserWarning``;
        ``"error"`` raises instead.

    Returns
    -------
    np.ndarray
        ``values`` unchanged if no row crosses, else the rearranged array, with
        the same shape as the input.

    Raises
    ------
    ValueError
        If ``crossing`` is unknown, or is ``"error"`` and a row crosses.
    """
    if crossing not in ("rearrange", "error"):
        raise ValueError("crossing must be one of 'rearrange' or 'error'.")
    values = np.asarray(values, dtype=float)
    crosses = np.atleast_1d((np.diff(values, axis=-1) < 0).any(axis=-1))
    affected = int(crosses.sum())
    if not affected:
        return values

    total = int(crosses.size)
    if crossing == "error":
        raise ValueError(
            f"{affected} of {total} densities have values that are not "
            "non-decreasing in quantile."
        )
    rearranged = rearrange_quantiles(values)
    largest_change = float(np.abs(rearranged - values).max())
    warnings.warn(
        f"Rearranged {affected} of {total} densities because values were not "
        f"non-decreasing in quantile (largest absolute change {largest_change:g}). "
        "Check the model that produced them.",
        UserWarning,
        stacklevel=2,
    )
    return rearranged
