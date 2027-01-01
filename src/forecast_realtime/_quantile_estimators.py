"""Quantile regression estimators: a common fit result and a string registry."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from ._quantile_kernel import (
    QUANTILE_TOLERANCE,
    _build_lp,
    _solve_quantile_lp,
    _validate_data,
    _validate_tau,
    validate_quantiles,
)


@dataclass(frozen=True, eq=False)
class QuantileFit:
    r"""Coefficients estimated at each quantile level.

    The arrays are copied on construction and made read-only.

    Parameters
    ----------
    coefficients : np.ndarray
        Matrix of shape (K, Q); column j holds :math:`\hat\beta(\tau_j)`. For
        Bayesian estimators this is the posterior median.
    quantiles : tuple[float, ...]
        The Q fitted levels, sorted, distinct and strictly in (0, 1), in the
        column order of ``coefficients``.
    terms : tuple[str, ...] | None
        Regressor names of length K in row order of ``coefficients`` (for
        example ``"Intercept"`` first), or ``None`` if unnamed.
    draws : np.ndarray | None
        Posterior draws of shape (S, K, Q) for Bayesian estimators; ``None`` for
        point estimators.
    """

    coefficients: np.ndarray
    quantiles: tuple[float, ...]
    terms: tuple[str, ...] | None = None
    draws: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Validate the fields, copy the arrays and make them read-only.

        Raises
        ------
        ValueError
            If the quantiles are not sorted and distinct, or the shapes of
            ``coefficients``, ``terms`` and ``draws`` are inconsistent.
        """
        try:
            raw = tuple(self.quantiles)
            quantiles = validate_quantiles(raw)
            valid = raw == quantiles
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError(
                "quantiles must be sorted, distinct and strictly in (0, 1); "
                f"got {self.quantiles!r}."
            )
        object.__setattr__(self, "quantiles", quantiles)

        coefficients = np.array(self.coefficients, dtype=float, copy=True)
        if coefficients.ndim != 2 or coefficients.shape[1] != len(quantiles):
            raise ValueError(
                f"coefficients must have shape (K, {len(quantiles)}); "
                f"got {coefficients.shape}."
            )
        coefficients.flags.writeable = False
        object.__setattr__(self, "coefficients", coefficients)

        if self.terms is not None:
            terms = tuple(str(t) for t in self.terms)
            if len(terms) != coefficients.shape[0]:
                raise ValueError(
                    f"terms must have length {coefficients.shape[0]}; got {len(terms)}."
                )
            object.__setattr__(self, "terms", terms)

        if self.draws is not None:
            draws = np.array(self.draws, dtype=float, copy=True)
            if draws.ndim != 3 or draws.shape[1:] != coefficients.shape:
                raise ValueError(
                    f"draws must have shape (S, {coefficients.shape[0]}, "
                    f"{coefficients.shape[1]}); got {draws.shape}."
                )
            draws.flags.writeable = False
            object.__setattr__(self, "draws", draws)

    def coefficients_for(self, tau: float) -> np.ndarray:
        """Return the coefficient vector for one fitted level.

        Parameters
        ----------
        tau : float
            A level in ``quantiles`` (matched to within ``QUANTILE_TOLERANCE``).

        Returns
        -------
        np.ndarray
            Coefficient vector of length K.

        Raises
        ------
        ValueError
            If ``tau`` is invalid or was not fitted.
        """
        tau = _validate_tau(tau)
        for j, q in enumerate(self.quantiles):
            if abs(q - tau) <= QUANTILE_TOLERANCE:
                return self.coefficients[:, j]
        fitted = ", ".join(f"{q:g}" for q in self.quantiles)
        raise ValueError(f"Quantile {tau:g} was not fitted; fitted levels are {fitted}.")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return :math:`X B`, the predicted quantiles (not rearranged).

        Parameters
        ----------
        X : np.ndarray
            Design matrix of shape (n, K).

        Returns
        -------
        np.ndarray
            Predictions of shape (n, Q), one column per fitted level.
        """
        return np.asarray(X, dtype=float) @ self.coefficients


@runtime_checkable
class QuantileEstimator(Protocol):
    """Interface every quantile regression estimator implements."""

    name: str

    def fit(
        self,
        y: np.ndarray,
        X: np.ndarray,
        quantiles: tuple[float, ...],
        terms: tuple[str, ...] | None = None,
    ) -> QuantileFit:
        """Estimate coefficients at each quantile level.

        Parameters
        ----------
        y : np.ndarray
            Response vector of length n.
        X : np.ndarray
            Design matrix of shape (n, K).
        quantiles : tuple[float, ...]
            Levels to estimate.
        terms : tuple[str, ...] | None
            Names of the K columns of ``X``, passed through to the result.

        Returns
        -------
        QuantileFit
            Coefficients of shape (K, Q).
        """
        ...


class FrequentistQuantileEstimator:
    """Koenker–Bassett quantile regression, one LP per level.

    Parameters
    ----------
    solver : str
        LP solver; only ``"highs"`` is supported.

    Raises
    ------
    ValueError
        If ``solver`` is not supported.
    """

    name = "frequentist"

    def __init__(self, solver: str = "highs") -> None:
        if solver != "highs":
            raise ValueError(f"solver must be 'highs'; got {solver!r}.")
        self.solver = solver

    def fit(
        self,
        y: np.ndarray,
        X: np.ndarray,
        quantiles: tuple[float, ...],
        terms: tuple[str, ...] | None = None,
    ) -> QuantileFit:
        """Solve the primal LP at each level and stack the coefficients.

        Parameters
        ----------
        y : np.ndarray
            Response vector of length n.
        X : np.ndarray
            Design matrix of shape (n, K), including any intercept column.
        quantiles : tuple[float, ...]
            Levels to estimate, in any order; the result is sorted.
        terms : tuple[str, ...] | None
            Names of the K columns of ``X``, passed through to the result.

        Returns
        -------
        QuantileFit
            Coefficients of shape (K, Q), with ``draws=None``.
        """
        quantiles = validate_quantiles(quantiles)
        y, X = _validate_data(y, X)
        A_eq, bounds = _build_lp(X)
        K = X.shape[1]
        columns = [_solve_quantile_lp(A_eq, bounds, y, tau, K) for tau in quantiles]
        return QuantileFit(np.column_stack(columns), quantiles, terms=terms)


_ESTIMATORS: dict[str, type] = {"frequentist": FrequentistQuantileEstimator}


def resolve_estimator(
    estimator: str | QuantileEstimator, options: Mapping[str, object] | None = None
) -> QuantileEstimator:
    """Return an estimator from a registered name or an existing instance.

    Parameters
    ----------
    estimator : str | QuantileEstimator
        A registered name (for example ``"frequentist"``) or an object with a
        string ``name`` and a ``fit(y, X, quantiles, terms)`` method.
    options : Mapping[str, object] | None
        Constructor options, used only when ``estimator`` is a name.

    Returns
    -------
    QuantileEstimator
        The estimator instance.

    Raises
    ------
    ValueError
        If the name is unknown, the options are not accepted by the registered
        estimator, the object lacks a ``fit`` method or a string ``name``, or
        options are passed alongside an instance.
    """
    if isinstance(estimator, str):
        if estimator not in _ESTIMATORS:
            available = ", ".join(sorted(_ESTIMATORS))
            raise ValueError(
                f"Unknown estimator {estimator!r}; available estimators: {available}."
            )
        options = options or {}
        try:
            return _ESTIMATORS[estimator](**options)
        except TypeError as exc:
            raise ValueError(
                f"Invalid options {sorted(options)} for estimator {estimator!r}: {exc}"
            ) from exc
    if not callable(getattr(estimator, "fit", None)) or not isinstance(
        getattr(estimator, "name", None), str
    ):
        raise ValueError(
            "estimator must be a registered name or an object with a string name "
            f"and a fit method; got {type(estimator).__name__}."
        )
    if options:
        raise ValueError(
            f"Estimator options {sorted(options)} cannot be combined with an "
            "estimator instance; configure the instance directly."
        )
    return estimator
