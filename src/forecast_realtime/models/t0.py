"""Local forecasting with The Forecasting Company's t0 model."""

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
                    f"t0 takes numeric or boolean predictors; "
                    f"{name!r} has {column.dtype} values."
                ) from error
        raise


@lru_cache(maxsize=4)
def _load_forecaster(model_id, device):
    try:
        from t0 import T0Forecaster
    except ModuleNotFoundError as error:
        if error.name != "t0":
            raise
        raise ModuleNotFoundError(
            'Install the local t0 model with pip install "forecast-realtime[t0]".',
            name="t0",
        ) from error
    return T0Forecaster.from_pretrained(model_id).to(device).eval()


class ForecastT0(ForecastModel):
    """Forecast locally with pretrained t0 weights.

    ``fit()`` stores the history and loads the checkpoint without fine-tuning.
    t0 forecasts target columns jointly. A predictor with a non-missing value on
    a requested forecast date goes to the backend as a known-future covariate.
    Supply those values as ``X`` to ``forecast()``. As the t0 README describes,
    any other predictor joins the targets as an extra context variate. The
    backend forecasts it with the targets, and the wrapper drops its forecast.
    Predictors must be numeric or boolean.

    Calls use the backend's default prediction settings. A point forecast is the
    median of a call with the default quantile levels, 0.1, 0.5 and 0.9. No API
    key is required. The backend predicts horizons jointly within each block and
    rolls longer horizons forward along paths for the requested quantile levels.
    Beyond one block, the median of a quantile request can therefore differ from
    the point forecast. The linear-model option ``forecast_strategy`` is not
    supported; backend block recursion remains enabled.

    Parameters
    ----------
    model_id : str
        Hugging Face checkpoint. Defaults to ``theforecastingcompany/t0-gamma``.
        Available checkpoints (approximate parameter counts):

        - ``theforecastingcompany/t0-alpha``: 102 million parameters.
        - ``theforecastingcompany/t0-beta``: 256 million parameters.
        - ``theforecastingcompany/t0-gamma``: 256 million parameters.

        Alpha has five trained quantile levels; beta and gamma have 21.
        Other requested quantiles are interpolated or extrapolated by the backend.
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
        self,
        model_id: str = "theforecastingcompany/t0-gamma",
        device: str = "cpu",
        **kwargs,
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
        columns = self.y.columns
        history = self.y if y is None else y
        history = _timestamps(history.loc[:forecast_origin].reindex(columns=columns))
        dates = self._forecast_dates(forecast_origin, steps)
        design = self._fitted_model_configuration.design
        frequency = design.frequency
        if frequency in ("M", "Q"):
            frequency += "S" if design.month_start else "E"
        calendar = pd.date_range(history.index[0], forecast_origin, freq=frequency)
        context = (
            history.reindex(calendar).to_numpy(dtype=float, na_value=np.nan, copy=True).T
        )
        future = None
        if self.X is not None:
            regressors = _timestamps(self.X if X is None else X).reindex(
                index=calendar.append(dates), columns=self.X.columns
            )
            known = regressors.loc[dates].notna().any()
            past = _numeric_rows(regressors.loc[calendar, ~known])
            context = np.concatenate([context, past])
            if known.any():
                future = _numeric_rows(regressors.loc[:, known])[None, ...]
        options = {} if quantiles is None else {"quantile_levels": tuple(quantiles)}
        prediction = _load_forecaster(self.model_id, self.device).predict(
            context[None, ...], horizon=steps, future_covariates=future, **options
        )
        values = prediction.median if quantiles is None else prediction.quantiles
        if hasattr(values, "detach"):
            values = values.detach().cpu().numpy()
        values = np.asarray(values)
        expected = (1, len(context), steps)
        if quantiles is not None:
            levels = np.asarray(prediction.quantile_levels, dtype=float)
            expected += (len(levels),)
        if values.shape != expected:
            name = "forecasts" if quantiles is None else "quantiles"
            raise ValueError(
                f"Backend {name} have shape {values.shape}; expected {expected}."
            )
        values = values[0, : len(columns)]
        if quantiles is None:
            return values.T
        selected = []
        for probability in quantiles:
            matches = np.flatnonzero(np.isclose(levels, probability, rtol=0, atol=1e-8))
            if len(matches) != 1:
                raise ValueError(f"Backend does not provide quantile {probability}.")
            selected.append(int(matches[0]))
        values = np.take(values, selected, axis=-1).transpose(1, 0, 2)
        return pd.DataFrame(
            {
                "date": dates.repeat(len(columns) * len(quantiles)),
                "variable": np.tile(np.repeat(columns, len(quantiles)), steps),
                "quantile": np.tile(quantiles, steps * len(columns)),
                "value": values.reshape(-1),
            }
        )
