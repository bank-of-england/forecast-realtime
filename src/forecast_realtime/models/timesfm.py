"""Local forecasting with Google's TimesFM 3.0 model."""

from functools import lru_cache

import numpy as np
import pandas as pd

from forecast_realtime.forecast_model import ForecastModel


def _timestamps(frame):
    if isinstance(frame.index, pd.PeriodIndex):
        return frame.set_axis(frame.index.to_timestamp(how="end").normalize())
    return frame


def _numeric_rows(predictors):
    try:
        return predictors.to_numpy(dtype=float, na_value=np.nan, copy=True).T
    except (TypeError, ValueError):
        for name, column in predictors.items():
            try:
                column.to_numpy(dtype=float, na_value=np.nan)
            except (TypeError, ValueError) as error:
                raise TypeError(
                    f"TimesFM takes numeric or boolean predictors; "
                    f"{name!r} has {column.dtype} values."
                ) from error
        raise


@lru_cache(maxsize=4)
def _load_forecaster(model_id, device):
    try:
        from timesfm3 import TimesFM3Forecaster
    except ModuleNotFoundError as error:
        if error.name != "timesfm3":
            raise
        raise ModuleNotFoundError(
            'Install TimesFM 3.0 with pip install "forecast-realtime[timesfm]".',
            name="timesfm3",
        ) from error
    return TimesFM3Forecaster.from_pretrained(model_id, device=device)


class ForecastTimesFM(ForecastModel):
    """Forecast locally with pretrained TimesFM 3.0 weights.

    ``fit()`` stores the history and loads the checkpoint without fine-tuning.
    Pass known future predictor values as ``X`` to ``forecast()``. TimesFM
    receives the history and future values of those predictors, and only the
    history of predictors with no values in the forecast horizon. Predictors
    must be numeric or boolean.

    Point forecasts are medians. Calls use the backend's default settings.
    Requested quantiles are linearly interpolated within the checkpoint's output
    grid; extrapolation is not supported.
    The backend interpolates missing observations and owns its
    multi-horizon inference; ``forecast_strategy`` is not supported.

    TimesFM 3.0 weights have a separate non-commercial, non-production licence.
    Commercial or production use of downloaded weights is not permitted.
    The wrapper does not support the different TimesFM 2.5 API or checkpoints.

    Parameters
    ----------
    model_id : str
        Hugging Face checkpoint or local TimesFM 3.0 checkpoint directory.
        Defaults to ``google/timesfm-3.0-pytorch``, approximately 330 million
        parameters with nine quantiles from 0.1 to 0.9.
    device : str
        PyTorch device. Defaults to ``cpu``.

    Notes
    -----
    Additional keyword arguments, such as ``label`` and ``formula``, go to
    ``ForecastModel``.
    """

    _supports_quantiles = True
    _handles_mixed_frequencies = False

    def __init__(
        self, model_id: str = "google/timesfm-3.0-pytorch", device: str = "cpu", **kwargs
    ):
        super().__init__(**kwargs)
        self.model_id = model_id
        self.device = device

    def _fit(self, y, X=None, **kwargs):
        if kwargs:
            raise TypeError(f"Unexpected fit options: {sorted(kwargs)}")
        if X is not None:
            _numeric_rows(X)
        _load_forecaster(self.model_id, self.device)
        return self

    def _forecast(
        self, steps=1, X=None, y=None, forecast_origin=None, quantiles=None, **kwargs
    ):
        if kwargs:
            raise TypeError(f"Unexpected forecast options: {sorted(kwargs)}")
        backend = _load_forecaster(self.model_id, self.device)
        if quantiles is not None:
            levels = np.asarray(backend.config.quantiles, dtype=float)
            for probability in quantiles:
                if probability < levels[0] - 1e-8 or probability > levels[-1] + 1e-8:
                    raise ValueError(f"Backend does not provide quantile {probability}.")
        columns = self.y.columns
        history = self.y if y is None else y
        history = _timestamps(history.loc[:forecast_origin].reindex(columns=columns))
        dates = self._forecast_dates(forecast_origin, steps)
        design = self._fitted_model_configuration.design
        frequency = design.frequency
        if frequency in ("M", "Q"):
            frequency += "S" if design.month_start else "E"
        calendar = pd.date_range(history.index[0], forecast_origin, freq=frequency)
        history = history.reindex(calendar)
        past_covariates = None
        covariates = None
        if self.X is not None:
            regressors = _timestamps(self.X if X is None else X).reindex(
                index=calendar.append(dates), columns=self.X.columns
            )
            known = regressors.loc[dates].notna().any()
            if (~known).any():
                past_covariates = _numeric_rows(regressors.loc[calendar, ~known])
            if known.any():
                covariates = _numeric_rows(regressors.loc[:, known])
        prediction = backend.predict(
            history.to_numpy(dtype=float, na_value=np.nan, copy=True).T,
            horizon=steps,
            past_only_covariates=past_covariates,
            past_future_covariates=covariates,
            return_quantiles=quantiles is not None,
        )
        values = prediction.forecast if quantiles is None else prediction.quantiles
        if hasattr(values, "detach"):
            values = values.detach().cpu().numpy()
        values = np.asarray(values)
        if len(columns) == 1 and values.ndim == (1 if quantiles is None else 2):
            values = values[None, ...]
        expected = (len(columns), steps)
        if quantiles is not None:
            expected += (len(levels),)
        if values.shape != expected:
            raise ValueError(
                f"Backend forecasts have shape {values.shape}; expected {expected}."
            )
        if quantiles is None:
            return values.T
        requested = np.clip(quantiles, levels[0], levels[-1])
        values = np.apply_along_axis(
            lambda row: np.interp(requested, levels, row), -1, values
        )
        return pd.DataFrame(
            {
                "date": dates.repeat(len(columns) * len(quantiles)),
                "variable": np.tile(np.repeat(columns, len(quantiles)), steps),
                "quantile": np.tile(quantiles, steps * len(columns)),
                "value": values.transpose(1, 0, 2).reshape(-1),
            }
        )
