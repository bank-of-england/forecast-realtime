"""Local forecasting with Amazon's Chronos-2 models."""

from functools import lru_cache

import numpy as np
import pandas as pd

from forecast_realtime.forecast_model import ForecastModel


def _timestamps(frame):
    if isinstance(frame.index, pd.PeriodIndex):
        return frame.set_axis(frame.index.to_timestamp(how="end").normalize())
    return frame


@lru_cache(maxsize=4)
def _load_forecaster(model_id, device):
    try:
        from chronos import Chronos2Pipeline
    except ModuleNotFoundError as error:
        if error.name != "chronos":
            raise
        raise ModuleNotFoundError(
            'Install Chronos-2 with pip install "forecast-realtime[chronos2]".',
            name="chronos",
        ) from error
    return Chronos2Pipeline.from_pretrained(model_id, device_map=device)


class ForecastChronos2(ForecastModel):
    """Forecast locally with pretrained Chronos-2 weights.

    ``fit()`` stores the history and loads the checkpoint without fine-tuning.
    Chronos-2 receives all target columns as one multivariate series. It uses
    the history of every fitted predictor, even if its future values are
    unknown. It encodes categorical and boolean predictors natively. Pass
    known future predictor values as ``X`` to ``forecast()``.

    Point forecasts are medians. The backend interpolates requested quantiles;
    probabilities outside its trained grid are clipped to the grid endpoints.
    Forecasting uses the backend's native multi-horizon inference and quantile-path
    rollout for longer horizons. ``forecast_strategy`` is not supported.

    Parameters
    ----------
    model_id : str
        Hugging Face checkpoint or local checkpoint directory.
        Defaults to ``amazon/chronos-2``. Available checkpoints:

        - ``amazon/chronos-2``: approximately 120 million parameters.
        - ``autogluon/chronos-2-synth``: approximately 120 million parameters.
        - ``autogluon/chronos-2-small``: approximately 28 million parameters.

    device : str
        PyTorch device. Defaults to ``cpu``.

    Notes
    -----
    Additional keyword arguments, such as ``label`` and ``formula``, go to
    ``ForecastModel``.
    """

    _supports_quantiles = True
    _handles_mixed_frequencies = False

    def __init__(self, model_id: str = "amazon/chronos-2", device: str = "cpu", **kwargs):
        super().__init__(**kwargs)
        self.model_id = model_id
        self.device = device

    def _fit(self, y, X=None, **kwargs):
        if kwargs:
            raise TypeError(f"Unexpected fit options: {sorted(kwargs)}")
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
        history = history.reindex(calendar)
        inputs = {"target": history.to_numpy(dtype=float, na_value=np.nan, copy=True).T}
        if self.X is not None:
            regressors = _timestamps(self.X if X is None else X).reindex(
                index=calendar.append(dates), columns=self.X.columns
            )
            known = regressors.loc[dates].notna().any()
            numeric = self.X.select_dtypes(include="number").columns
            past, future = {}, {}
            for name, is_known in known.items():
                # Chronos selects its categorical encoder by NumPy dtype.
                values = regressors[name].to_numpy(
                    dtype=float if name in numeric else object, na_value=np.nan, copy=True
                )
                past[name] = values[: len(history)]
                if is_known:
                    future[name] = values[len(history) :]
            inputs.update(past_covariates=past, future_covariates=future)
        probabilities = [0.5] if quantiles is None else list(quantiles)
        backend = _load_forecaster(self.model_id, self.device)
        distributions, points = backend.predict_quantiles(
            inputs=[inputs], prediction_length=steps, quantile_levels=probabilities
        )
        values = points[0] if quantiles is None else distributions[0]
        if hasattr(values, "detach"):
            values = values.detach().cpu().numpy()
        values = np.asarray(values)
        expected = (len(columns), steps)
        if quantiles is not None:
            expected += (len(probabilities),)
        if values.shape != expected:
            raise ValueError(
                f"Backend forecasts have shape {values.shape}; expected {expected}."
            )
        if quantiles is None:
            return values.T
        return pd.DataFrame(
            {
                "date": dates.repeat(len(columns) * len(probabilities)),
                "variable": np.tile(np.repeat(columns, len(probabilities)), steps),
                "quantile": np.tile(probabilities, steps * len(columns)),
                "value": values.transpose(1, 0, 2).reshape(-1),
            }
        )
