"""Local forecasting with Mistral's Timestral models."""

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
        from timestral import TimestralForecaster
    except ModuleNotFoundError as error:
        if error.name != "timestral":
            raise
        raise ModuleNotFoundError(
            "Install Timestral with pip install "
            "git+https://github.com/mistralai/timestral.git.",
            name="timestral",
        ) from error
    return TimestralForecaster.from_pretrained(model_id, device=device)


def _category_codes(path, history_length, dtype=None):
    """Code labels in a fitted categorical's declared order, else sorted history labels.

    The fitted ``dtype`` sets the order because forecast-time data can hold plain
    labels. Other labels are appended in order of appearance so they cannot
    renumber known ones. Missing labels become NaN.
    """
    if isinstance(dtype, pd.CategoricalDtype):
        categories = dtype.categories
    elif pd.api.types.is_bool_dtype(dtype):
        return path.to_numpy(dtype=float, na_value=np.nan)
    else:
        categories = pd.Categorical(path.iloc[:history_length]).categories
    labels = np.asarray(path.dropna().unique(), dtype=object)
    new = pd.Index(labels).difference(categories, sort=False)
    if len(new):
        categories = categories.append(new)
    codes = pd.Categorical(path, categories=categories).codes
    return np.where(codes < 0, np.nan, codes)


class ForecastTimestral(ForecastModel):
    """Forecast locally with pretrained Timestral weights.

    ``fit()`` stores the history and loads the checkpoint without fine-tuning.
    Timestral forecasts target columns jointly. A predictor with no values in
    the forecast horizon goes to the backend as past-only; otherwise the backend
    receives both its history and its future values. String, pandas categorical,
    and boolean predictors use Timestral's categorical inputs. Codes follow the
    declared order of a categorical passed to ``fit()``, otherwise sorted labels,
    so ``False`` is 0 and ``True`` is 1. With one target, Timestral target-encodes
    them; with several targets, it uses the codes as numbers. Covariate support
    depends on the checkpoint.

    Point forecasts are medians. Calls use the backend's default settings unless
    ``symmetric_averaging`` or ``clip_nonnegative`` overrides them. Requested
    quantiles are linearly interpolated within the checkpoint's output grid;
    extrapolation is not supported.
    The backend predicts horizons jointly within each block and rolls longer
    horizons forward using predicted medians. The linear-model option
    ``forecast_strategy`` is not supported; backend block recursion remains enabled.

    Parameters
    ----------
    model_id : str
        Hugging Face checkpoint or local checkpoint directory.
        Defaults to ``mistralai/Timestral-209M``.
        Available checkpoints (approximate parameter counts):

        - ``mistralai/Timestral-5M``: 5 million parameters.
        - ``mistralai/Timestral-28M``: 28 million parameters.
        - ``mistralai/Timestral-123M``: 123 million parameters.
        - ``mistralai/Timestral-209M``: 209 million parameters.

    device : str
        PyTorch device. Defaults to ``cpu``.
    symmetric_averaging : bool
        Average with the reflected forecast of the negated history, which runs
        the model twice. Defaults to ``True``, the backend default.
    clip_nonnegative : bool
        Clamp forecasts at zero for targets whose observed history is
        non-negative. Defaults to ``True``, the backend default.

    Notes
    -----
    Additional keyword arguments, such as ``label`` and ``formula``, go to
    ``ForecastModel``.
    """

    _supports_quantiles = True
    _handles_mixed_frequencies = False

    def __init__(
        self,
        model_id: str = "mistralai/Timestral-209M",
        device: str = "cpu",
        *,
        symmetric_averaging: bool = True,
        clip_nonnegative: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model_id = model_id
        self.device = device
        self.symmetric_averaging = symmetric_averaging
        self.clip_nonnegative = clip_nonnegative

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
        context = history.to_numpy(dtype=float, na_value=np.nan, copy=True).T
        covariates = {"past_covariates": None, "known_covariates": None}
        if self.X is not None:
            regressors = _timestamps(self.X if X is None else X).reindex(
                index=calendar.append(dates), columns=self.X.columns
            )
            known = regressors.loc[dates].notna().any()
            numeric = self.X.select_dtypes(include="number").columns
            groups = {}
            for name, is_known in known.items():
                role = "known_covariates" if is_known else "past_covariates"
                path = regressors[name]
                if not is_known:
                    path = path.iloc[: len(history)]
                if name in numeric:
                    row = path.to_numpy(dtype=float, na_value=np.nan, copy=True)
                else:
                    row = _category_codes(path, len(history), self.X[name].dtype)
                    role = f"categorical_{role}"
                groups.setdefault(role, []).append(row)
            covariates.update(
                {role: np.stack(rows)[None, ...] for role, rows in groups.items()}
            )
        prediction = _load_forecaster(self.model_id, self.device).forecast(
            context[None, ...],
            prediction_length=steps,
            symmetric_averaging=self.symmetric_averaging,
            clip_nonnegative=self.clip_nonnegative,
            **covariates,
        )
        values = prediction.median if quantiles is None else prediction.quantiles
        if hasattr(values, "detach"):
            values = values.detach().cpu().numpy()
        values = np.asarray(values)
        expected = (1, len(columns), steps)
        if quantiles is not None:
            levels = np.asarray(prediction.quantile_levels, dtype=float)
            expected += (len(levels),)
        if values.shape != expected:
            name = "forecasts" if quantiles is None else "quantiles"
            raise ValueError(
                f"Backend {name} have shape {values.shape}; expected {expected}."
            )
        if quantiles is None:
            return values[0].T
        for probability in quantiles:
            if probability < levels[0] - 1e-8 or probability > levels[-1] + 1e-8:
                raise ValueError(f"Backend does not provide quantile {probability}.")
        requested = np.clip(quantiles, levels[0], levels[-1])
        values = np.apply_along_axis(
            lambda row: np.interp(requested, levels, row), -1, values[0]
        )
        return pd.DataFrame(
            {
                "date": dates.repeat(len(columns) * len(quantiles)),
                "variable": np.tile(np.repeat(columns, len(quantiles)), steps),
                "quantile": np.tile(quantiles, steps * len(columns)),
                "value": values.transpose(1, 0, 2).reshape(-1),
            }
        )
