"""Univariate AR(p) model with Student-t errors, estimated by maximum likelihood."""

import numpy as np
import pandas as pd
from forecast_evaluation.core.ar_p_model import fit_ar_t_mle, generate_ar_t_forecasts

from forecast_realtime.forecast_model import ForecastModel

# Below this many observations the lag is not selected by BIC and AR(1) is used.
_MIN_OBS_FOR_LAG_SELECTION = 8


class ForecastARp(ForecastModel):
    """Independent AR(p) models with Student-t errors, one per target variable.

    Each target is modelled on its own: y_t = c + φ₁ y_{t-1} + ... + φₚ y_{t-p} + ε_t
    with ε_t ~ t(0, σ², ν). Parameters are estimated by maximum likelihood
    (``forecast_evaluation.core.ar_p_model.fit_ar_t_mle``) and the lag length p
    in ``1..max_lag`` is chosen by BIC. Forecasts are conditional means, produced
    recursively. Regressors (``X``) are ignored.

    Whether the AR is in levels, differences or growth rates is set through
    ``data_transformation``; forecasts are back-transformed by ``RealTimeModel``.

    Parameters
    ----------
    max_lag : int
        Maximum AR order considered, 1 or 2. Default is 2.
    estimation_start_date : str | pd.Timestamp | None
        Only observations strictly after this date are used for estimation.
        ``None`` uses all data. Default is ``"1997-07-01"``.
    label : str | None
        Name used to identify the model's forecasts. Defaults to the class name.
    formula : str | None
        Optional formula selecting the target variables, e.g. ``"a + b ~ ."``.
    data_transformation : dict[str, str] | None
        Optional model-owned raw-input transformation configuration.

    Attributes
    ----------
    models_ : dict[str, dict]
        Per target variable: the estimation ``series``, the ``fit_ar_t_mle``
        ``result``, the selected ``lag`` and the number of trailing missing
        periods (``gap``) between the series' last observation and the
        forecast origin.
    """

    _needs_ragged_edge_imputation = False

    def __init__(
        self,
        max_lag: int = 2,
        estimation_start_date: str | pd.Timestamp | None = "1997-07-01",
        label: str | None = None,
        formula: str | None = None,
        data_transformation: dict[str, str] | None = None,
    ):
        if max_lag not in (1, 2):
            raise ValueError(f"max_lag must be 1 or 2, got: {max_lag}")
        super().__init__(
            label=label,
            formula=formula,
            data_transformation=data_transformation,
        )
        self.max_lag = max_lag
        self.estimation_start_date = (
            None if estimation_start_date is None else pd.Timestamp(estimation_start_date)
        )
        self.models_ = {}

    def _select_lag(self, series: pd.Series) -> int:
        """Return the AR order in ``1..max_lag`` with the lowest BIC."""
        if self.max_lag == 1 or len(series) < _MIN_OBS_FOR_LAG_SELECTION:
            return 1
        best_lag, best_bic = 1, np.inf
        for lag in range(1, self.max_lag + 1):
            try:
                result = fit_ar_t_mle(series, lag)
            except Exception:
                continue
            if result["success"] and result["bic"] < best_bic:
                best_lag, best_bic = lag, result["bic"]
        return best_lag

    def _fit(self, y: pd.DataFrame, X: pd.DataFrame | None = None, **kwargs):
        """Fit one AR(p) model per column of ``y``.

        Parameters
        ----------
        y : pd.DataFrame
            Transformed targets with a DatetimeIndex.
        X : pd.DataFrame, optional
            Not used by this model (accepted for interface compatibility).
        **kwargs
            Ignored.

        Returns
        -------
        ForecastARp
            The fitted model.
        """
        self.models_ = {}
        for column in y.columns:
            series = y[column]
            gap = int((series.index > series.last_valid_index()).sum())
            series = series.dropna()
            if self.estimation_start_date is not None:
                series = series[series.index > self.estimation_start_date]
            if series.empty:
                raise ValueError(
                    f"No observations for {column!r} after "
                    f"estimation_start_date={self.estimation_start_date.date()}."
                )
            lag = self._select_lag(series)
            self.models_[column] = {
                "series": series,
                "result": fit_ar_t_mle(series, lag),
                "lag": lag,
                "gap": gap,
            }
        return self

    def _forecast(
        self,
        steps: int = 1,
        X: pd.DataFrame | None = None,
        y: pd.DataFrame | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Forecast each target recursively from its fitted AR(p).

        Parameters
        ----------
        steps : int
            Number of periods to forecast.
        X : pd.DataFrame, optional
            Not used by this model.
        y : pd.DataFrame, optional
            Not used; target conditioning is unsupported.
        **kwargs
            Ignored.

        Returns
        -------
        np.ndarray
            Forecasts of shape ``(steps, n_targets)``.
        """
        paths = []
        for model in self.models_.values():
            # A series ending before the forecast origin is projected through the gap.
            horizon = steps + model["gap"]
            if model["result"]["success"]:
                path = generate_ar_t_forecasts(model["series"], model["result"], horizon)
            else:
                path = np.full(horizon, model["series"].iloc[-1])
            paths.append(path[model["gap"] :])
        return np.column_stack(paths)
