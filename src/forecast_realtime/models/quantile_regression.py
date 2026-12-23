"""Linear quantile regression model for time series forecasting."""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from forecast_realtime.linear_regression import LinearRegression
from forecast_realtime.qreg import (
    DEFAULT_QUANTILES,
    QUANTILE_TOLERANCE,
    QuantileEstimator,
    QuantileFit,
    apply_crossing_policy,
    resolve_estimator,
    validate_quantiles,
)

_CROSSING_POLICIES = ("rearrange", "error")


class ForecastQuantileRegression(LinearRegression):
    r"""Linear quantile regression: :math:`Q_{y}(\tau \mid x) = x'\beta(\tau)`.

    Every level in ``quantiles`` is fitted on the same intercept-first design
    that ``ForecastOLS`` uses, by minimising the tick loss
    :math:`\sum_i \rho_\tau(y_i - x_i'\beta)` (see ``forecast_realtime.qreg``).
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
        ``"rearrange"`` sorts forecast quantiles that cross, with a
        ``UserWarning``; ``"error"`` raises instead. Coefficients are never
        changed. Default is ``"rearrange"``.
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
        super()._fit(y, X, **kwargs)
        self.quantile_fits_ = dict(enumerate(self._horizon_fits))
        del self._horizon_fits, self._terms
        return self

    def _fit_reg(self, y, X):
        """Fit every level on one horizon's design and return the median."""
        y = np.asarray(y, dtype=float).ravel()
        X = np.asarray(X, dtype=float)
        if self.scale:
            x_scale = X.std(axis=0)
            x_scale[x_scale == 0] = 1.0
            y_scale = y.std() if y.std() > 0 else 1.0
            fit = self.estimator.fit(
                y / y_scale, X / x_scale, self.quantiles, terms=self._terms
            )
            units = y_scale / x_scale
            fit = QuantileFit(
                fit.coefficients * units[:, None],
                fit.quantiles,
                terms=fit.terms,
                draws=None if fit.draws is None else fit.draws * units[None, :, None],
            )
        else:
            fit = self.estimator.fit(y, X, self.quantiles, terms=self._terms)
        self._horizon_fits.append(fit)
        return np.array(fit.coefficients_for(0.5)).reshape(-1, 1)

    def _fit_partialled(self, y, X_design, unpen_idx, pen_idx):
        # Partialling out (FWL) is exact for least squares only, so fit jointly.
        return self._fit_reg(y=y, X=X_design)

    def _scale(self, X, y):
        # Scaling happens per horizon inside _fit_reg, with the intercept kept.
        return X, y

    def _rescale_beta_X(self, beta):
        return beta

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

        def coefficients(h):
            fit = self.quantile_fits_[h]
            return np.column_stack([fit.coefficients_for(q) for q in quantiles])

        if direct:
            values = np.vstack([rows[:1] @ coefficients(h) for h in range(len(point))])
        else:
            values = rows @ coefficients(0)
        values = apply_crossing_policy(values, self.crossing)
        return pd.DataFrame(
            {
                "date": np.repeat(point.index, len(quantiles)),
                "variable": self.y.columns[0],
                "quantile": np.tile(quantiles, len(point)),
                "value": values.reshape(-1),
            }
        )
