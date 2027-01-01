"""Linear quantile regression model for time series forecasting."""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from forecast_realtime._model_data import infer_frequency_from_dates
from forecast_realtime._quantile_estimators import (
    FrequentistQuantileEstimator,
    QuantileEstimator,
    QuantileFit,
    resolve_estimator,
)
from forecast_realtime._quantile_inference import (
    _validate_bootstrap_options,
    _validate_interval_options,
    bootstrap_coefficients,
    moving_block_indices,
    pairs_indices,
    summarise_intervals,
    wild_bootstrap_responses,
)
from forecast_realtime._quantile_kernel import (
    DEFAULT_QUANTILES,
    QUANTILE_TOLERANCE,
    apply_crossing_policy,
    fit_linear_quantile,
    rearrange_quantiles,
    tick_loss,
    validate_quantiles,
)
from forecast_realtime._quantile_plotting import plot_coefficients
from forecast_realtime._quantile_vintages import coefficients_by_vintage
from forecast_realtime.linear_regression import LinearRegression

__all__ = [
    "DEFAULT_QUANTILES",
    "ForecastQuantileRegression",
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
]

_CROSSING_POLICIES = ("rearrange", "error")
# MTP convention: two years of observations per block.
_DEFAULT_BLOCK_SIZES = {"Q": 8, "M": 24}
_TABLE_COLUMNS = ["horizon", "quantile", "term", "estimate", "lower", "upper"]


class ForecastQuantileRegression(LinearRegression):
    r"""Linear quantile regression: :math:`Q_{y}(\tau \mid x) = x'\beta(\tau)`.

    Every level in ``quantiles`` is fitted on the same intercept-first design
    that ``ForecastOLS`` uses, by minimising the tick loss
    :math:`\sum_i \rho_\tau(y_i - x_i'\beta)` (see ``fit_linear_quantile``).
    With ``forecast_strategy="direct"`` (the default, a local projection) each
    horizon :math:`h` regresses :math:`y_{t+h}` on :math:`x_t` separately. The
    point forecast is the median (0.5 is always fitted).

    After fitting, ``quantile_fits_`` maps each horizon to its ``QuantileFit``
    (key 0 for the recursive strategy), and ``beta_``/``betas_`` hold the median
    coefficients, so point forecasts, ``fitted_values_`` and decompositions
    follow ``ForecastOLS``. Rearranging crossing quantiles can move the median
    away from the point forecast.

    Parameters
    ----------
    quantiles : Sequence[float]
        Levels to estimate. Forecasts can request any subset of them. 0.5 is
        added if missing. Defaults to ``DEFAULT_QUANTILES`` (0.05 to 0.95 in
        steps of 0.05, plus 0.16 and 0.84).
    estimator : str | QuantileEstimator
        A registered estimator name or an estimator instance. Default is
        ``"frequentist"``.
    estimator_options : Mapping[str, object] | None
        Options for a named estimator, for example ``{"solver": "highs"}``.
    crossing : str
        ``"rearrange"`` sorts the forecasts for the full fitted grid when they
        cross, with a ``UserWarning``, then returns the requested levels, so a
        level does not depend on which others are requested. ``"error"``
        raises if the requested levels cross. Coefficients are never changed.
        Default is ``"rearrange"``.
    fit_intercept : bool
        Whether to include an intercept term. Default is True.
    forecast_strategy : str
        ``"direct"`` (default) or ``"recursive"``. Recursive quantile forecasts
        do not support target lags.
    steps : int | None
        Horizon to fit. Required when ``forecast_strategy="direct"``.
    scale : bool
        Whether to divide y and each design column by its standard deviation
        before solving. Quantile regression is equivariant, so this only
        improves conditioning; coefficients are reported in original units.
        Default is False.
    label : str | None
        Name used to identify the model's forecasts. Defaults to the class
        name.
    formula : str | None
        Optional patsy-style formula selecting the regressors. Default is None.
    data_transformation : dict[str, str] | None
        Optional model-owned raw-input transformation configuration.
    drop_nans : bool
        Whether to remove rows containing missing values before fitting.
    align_start_dates : bool
        Whether to align the starts of the target and regressor series.
    conditioning : dict | None
        Optional model-owned conditioning configuration.
    """

    _supports_quantiles = True

    def __init__(
        self,
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        estimator: str | QuantileEstimator = "frequentist",
        estimator_options: Mapping[str, object] | None = None,
        crossing: str = "rearrange",
        fit_intercept: bool = True,
        forecast_strategy: str = "direct",
        steps: int | None = None,
        scale: bool = False,
        label: str | None = None,
        formula: str | None = None,
        data_transformation: dict[str, str] | None = None,
        drop_nans: bool = False,
        align_start_dates: bool = True,
        conditioning: dict | None = None,
    ):
        if crossing not in _CROSSING_POLICIES:
            raise ValueError(
                f"crossing must be one of 'rearrange' or 'error'; got {crossing!r}."
            )
        levels = validate_quantiles(quantiles)
        if not any(abs(q - 0.5) <= QUANTILE_TOLERANCE for q in levels):
            levels = tuple(sorted((*levels, 0.5)))
        resolved = resolve_estimator(estimator, estimator_options)
        super().__init__(
            fit_intercept=fit_intercept,
            forecast_strategy=forecast_strategy,
            steps=steps,
            scale=scale,
            label=label,
            formula=formula,
            data_transformation=data_transformation,
            drop_nans=drop_nans,
            align_start_dates=align_start_dates,
            conditioning=conditioning,
        )
        self.quantiles = levels
        self.estimator = resolved
        self.estimator_options = estimator_options
        self.crossing = crossing
        self.quantile_fits_: dict[int, QuantileFit] = {}
        self._quantile_designs_: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _fit(self, y: pd.DataFrame, X: pd.DataFrame | None = None, **kwargs):
        intercept = ("Intercept",) if self.fit_intercept else ()
        if X is None:
            self._terms = intercept
        elif isinstance(X, pd.DataFrame):
            self._terms = intercept + tuple(str(column) for column in X.columns)
        else:
            self._terms = None
        # LinearRegression calls _fit_reg once per horizon, in horizon order.
        self._horizon_fits = []
        self._horizon_designs = []
        super()._fit(y, X, **kwargs)
        self.quantile_fits_ = dict(enumerate(self._horizon_fits))
        self._quantile_designs_ = dict(enumerate(self._horizon_designs))
        del self._horizon_fits, self._horizon_designs, self._terms
        return self

    def _estimate(self, y, X, quantiles, terms=None):
        """Fit ``quantiles`` on ``(y, X)``, honouring ``scale``, in original units."""
        if not self.scale:
            return self.estimator.fit(y, X, quantiles, terms=terms)
        x_scale = X.std(axis=0)
        x_scale[x_scale == 0] = 1.0
        y_scale = y.std() if y.std() > 0 else 1.0
        fit = self.estimator.fit(y / y_scale, X / x_scale, quantiles, terms=terms)
        units = y_scale / x_scale
        return QuantileFit(
            fit.coefficients * units[:, None],
            fit.quantiles,
            terms=fit.terms,
            draws=None if fit.draws is None else fit.draws * units[None, :, None],
        )

    def _fit_reg(self, y, X):
        """Fit every level on one horizon's design and return the median."""
        y = np.asarray(y, dtype=float).ravel()
        X = np.asarray(X, dtype=float)
        fit = self._estimate(y, X, self.quantiles, terms=self._terms)
        self._horizon_fits.append(fit)
        self._horizon_designs.append((y.copy(), X.copy()))
        return np.array(fit.coefficients_for(0.5)).reshape(-1, 1)

    def _fit_partialled(self, y, X_design, unpen_idx, pen_idx):
        # Partialling out (FWL) is exact for least squares only, so fit jointly.
        return self._fit_reg(y=y, X=X_design)

    def _scale(self, X, y):
        # Scaling happens per horizon inside _fit_reg, with the intercept kept.
        return X, y

    def _rescale_beta_X(self, beta):
        return beta

    def coefficients(
        self,
        ci: str | None = None,
        method: str = "block",
        n_boot: int = 1000,
        block_size: int | None = None,
        level: float = 0.68,
        seed: int | np.random.SeedSequence | None = None,
    ) -> pd.DataFrame:
        """Return the fitted coefficients, optionally with bootstrap intervals.

        Rows are ordered by horizon (the keys of ``quantile_fits_``: 0 to
        ``steps`` for the direct strategy, 0 for recursive), then quantile
        ascending, then term in design order (``Intercept`` first when fitted).
        The intervals are for the coefficients, not for predictive quantiles.

        Each horizon is bootstrapped on its own stored design and refitted
        with the model's estimator and scaling. Per-horizon streams come from
        ``np.random.SeedSequence(seed).spawn``, so a given seed reproduces the
        table and horizons are independent. The pairs and wild schemes treat
        the design as fixed: with target lags among the regressors they are not
        regenerated recursively (the MATRX autoregressive wild bootstrap is not
        ported), so those intervals assume exogenous regressors. Intervals for
        impulse dummies are unreliable, because resamples can omit the dummy's
        only nonzero row. Each replicate solves one LP per level and horizon,
        so the defaults can take a while on large grids.

        Parameters
        ----------
        ci : str | None
            ``None`` (default) returns NaN bounds without any bootstrapping;
            ``"normal"`` or ``"percentile"`` selects the interval type.
        method : str
            Bootstrap scheme: ``"block"`` (default, overlapping moving blocks),
            ``"pairs"`` or ``"wild"``.
        n_boot : int
            Number of bootstrap replicates, at least 2. Default is 1000.
        block_size : int | None
            Block length for ``method="block"`` only, smaller than every
            horizon's sample size. Default None uses 8 when the retained
            estimation dates are quarterly spaced and 24 when they are monthly
            spaced (two years either way), whatever the target's original
            frequency.
        level : float
            Interval coverage strictly in (0, 1). Default is 0.68.
        seed : int | np.random.SeedSequence | None
            Non-negative seed for reproducible intervals. Default None.

        Returns
        -------
        pd.DataFrame
            Columns ``horizon, quantile, term, estimate, lower, upper``.

        Raises
        ------
        AttributeError
            If the model has not been fitted.
        ValueError
            If an option is invalid, the default block size cannot be inferred,
            or ``block_size`` is not smaller than a horizon's sample size.
        NotImplementedError
            If intervals are requested for an estimator that returns draws.
        """
        if not self.quantile_fits_:
            raise AttributeError("Model has not been fitted yet; call fit() first.")
        _validate_interval_options("normal" if ci is None else ci, level)
        # A default block size is resolved later, only if intervals are wanted.
        deferred = method == "block" and block_size is None
        _validate_bootstrap_options(method, n_boot, 1 if deferred else block_size, seed)

        horizons = sorted(self.quantile_fits_)
        bounds = {}
        if ci is not None:
            if any(self.quantile_fits_[h].draws is not None for h in horizons):
                raise NotImplementedError("Bootstrap intervals need a point estimator.")
            if method == "block" and block_size is None:
                block_size = self._default_block_size()
            if method == "block":
                for h in horizons:
                    n = len(self._quantile_designs_[h][0])
                    if block_size >= n:
                        raise ValueError(
                            f"block_size={block_size} must be smaller than the n={n} "
                            f"observations at horizon {h}, or every resample repeats "
                            "the original sample; pass a smaller block_size."
                        )
            if not isinstance(seed, np.random.SeedSequence):
                seed = np.random.SeedSequence(seed)
            streams = seed.spawn(len(horizons))
            for h, stream in zip(horizons, streams, strict=True):
                fit = self.quantile_fits_[h]
                y, X = self._quantile_designs_[h]
                draws = bootstrap_coefficients(
                    y,
                    X,
                    fit.quantiles,
                    self._estimate,
                    method=method,
                    n_boot=n_boot,
                    block_size=block_size,
                    seed=stream,
                )
                bounds[h] = summarise_intervals(
                    fit.coefficients, draws, ci=ci, level=level
                )

        frames = []
        for h in horizons:
            fit = self.quantile_fits_[h]
            K, Q = fit.coefficients.shape
            terms = fit.terms or tuple(f"x{k}" for k in range(K))
            lower, upper = bounds.get(h, (np.full((K, Q), np.nan),) * 2)
            frames.append(
                pd.DataFrame(
                    {
                        "horizon": np.full(K * Q, h, dtype=np.int64),
                        "quantile": np.repeat(np.asarray(fit.quantiles, float), K),
                        "term": pd.Series(np.tile(terms, Q), dtype=object),
                        "estimate": fit.coefficients.T.ravel(),
                        "lower": np.asarray(lower, float).T.ravel(),
                        "upper": np.asarray(upper, float).T.ravel(),
                    }
                )
            )
        return pd.concat(frames, ignore_index=True)[_TABLE_COLUMNS]

    def _default_block_size(self) -> int:
        try:
            frequency = infer_frequency_from_dates(self.y.index, "the fitted target")
        except ValueError as error:
            raise ValueError(
                "Cannot infer a default block_size from the target dates; pass "
                "block_size explicitly."
            ) from error
        return _DEFAULT_BLOCK_SIZES[frequency]

    def _forecast(
        self, steps=None, X=None, y=None, forecast_origin=None, quantiles=None, **kwargs
    ):
        if quantiles is not None:
            missing = [
                q
                for q in quantiles
                if not any(abs(q - f) <= QUANTILE_TOLERANCE for f in self.quantiles)
            ]
            if missing:
                requested = ", ".join(f"{q:g}" for q in missing)
                fitted = ", ".join(f"{q:g}" for q in self.quantiles)
                raise ValueError(
                    f"Quantiles {requested} were not fitted; fitted levels are "
                    f"{fitted}. Pass them to {type(self).__name__}(quantiles=...)."
                )
        direct = self.forecast_strategy == "direct"
        if (
            quantiles is not None
            and not direct
            and self._fitted_model_configuration.design.y_lags
        ):
            raise ValueError("Recursive quantiles do not support target lags.")
        point = super()._forecast(
            steps=steps, X=X, y=y, forecast_origin=forecast_origin, **kwargs
        )
        if quantiles is None:
            return point

        rows = self._forecast_design(len(point), X, y, forecast_origin).to_numpy(float)
        # Rearranging the full fitted grid keeps each level independent of the request.
        levels = self.quantiles if self.crossing == "rearrange" else tuple(quantiles)

        def coefficients(h):
            fit = self.quantile_fits_[h]
            return np.column_stack([fit.coefficients_for(q) for q in levels])

        if direct:
            values = np.vstack([rows[:1] @ coefficients(h) for h in range(len(point))])
        else:
            values = rows @ coefficients(0)
        values = apply_crossing_policy(values, self.crossing)
        columns = [
            next(i for i, f in enumerate(levels) if abs(q - f) <= QUANTILE_TOLERANCE)
            for q in quantiles
        ]
        values = values[:, columns]
        return pd.DataFrame(
            {
                "date": np.repeat(point.index, len(quantiles)),
                "variable": self.y.columns[0],
                "quantile": np.tile(quantiles, len(point)),
                "value": values.reshape(-1),
            }
        )
