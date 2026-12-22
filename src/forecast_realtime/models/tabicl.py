"""Local forecasting with TabICLv2."""

from contextvars import ContextVar
from importlib import import_module
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from forecast_realtime.forecast_model import ForecastModel
from forecast_realtime.models._tabular import forecast_tabular

_show_series_progress = ContextVar("tabicl_show_series_progress", default=True)


def _series_progress(iterable, **options):
    if (
        options.get("desc") == "Predicting time series"
        and not _show_series_progress.get()
    ):
        options["disable"] = True
    return tqdm(iterable, **options)


class ForecastTabICLv2(ForecastModel):
    """Forecast each target series independently with the local TabICLv2 forecaster.

    ``fit()`` prepares ``TabICLForecaster`` without fine-tuning its weights.
    ``forecast()`` uses the history through the forecast origin. Point forecasts
    use the backend's mean; quantile requests return the requested quantiles.
    Supply predictor history as ``X`` at fit time and known future values as ``X``
    at forecast time. Without feature matching, past-only predictors remain in
    the context. TabICL 2.2.0's
    time-series forecaster requires predictors that can be converted to numbers;
    it does not accept raw string labels.

    Parameters
    ----------
    device : str
        Inference device. Use ``"cuda"`` for a CUDA-capable GPU. This argument
        takes precedence over the device in ``estimator_kwargs``.
    model_id : str | Path | None
        Published regression checkpoint filename (a string) or an existing local
        checkpoint file. An explicit selection takes precedence over checkpoint
        settings in ``estimator_kwargs``. Omit it to keep the backend defaults.
    estimator_kwargs : dict | None
        Options for the underlying TabICL regressor, passed to the forecaster
        as ``tabicl_config``.
    progressbar : bool
        Show TabICL's per-series prediction bar. Default is False.
    match_forecast_features : bool | None
        For each forecast date, train only on predictor columns with a value on
        that date. The default (None) enables matching when fitting with target
        or predictor lags. True always matches; False keeps native inputs.

    Notes
    -----
    Additional keyword arguments, such as ``label`` and ``formula``, go to
    ``ForecastModel``.

    Install the optional backend with ``pip install "forecast-realtime[tabicl]"``.
    """

    _supports_quantiles = True
    _handles_mixed_frequencies = False
    _handles_missing_forecast_features = True

    def __init__(
        self,
        *,
        device: str = "cpu",
        model_id: str | Path | None = None,
        estimator_kwargs: dict | None = None,
        progressbar: bool = False,
        match_forecast_features: bool | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.device = device
        self.model_id = model_id
        self.estimator_kwargs = dict(estimator_kwargs or {})
        self.progressbar = progressbar
        self.match_forecast_features = match_forecast_features

    def _fit(self, y, X=None):
        try:
            from tabicl import TabICLForecaster
        except ModuleNotFoundError as error:
            if error.name != "tabicl":
                raise
            raise ModuleNotFoundError(
                'Install TabICLv2 with pip install "forecast-realtime[tabicl]".',
                name="tabicl",
            ) from error
        config = {**self.estimator_kwargs, "device": self.device}
        if self.model_id is not None:
            path = Path(self.model_id)
            if path.is_file():
                config["model_path"] = path
            elif isinstance(self.model_id, str) and self.model_id == path.name:
                config.pop("model_path", None)
                config["checkpoint_version"] = self.model_id
            else:
                raise FileNotFoundError(f"TabICL checkpoint file not found: {path}")
        self._backend = TabICLForecaster(tabicl_config=config)
        # TabICL has no progress option. The wrapper only hides the bar inside
        # forecast() calls with progressbar=False; other callers still see it.
        try:
            dispatch = import_module("tabicl.forecast._dispatch")
        except ImportError:
            dispatch = None
        if dispatch is not None and getattr(dispatch, "tqdm", None) is tqdm:
            dispatch.tqdm = _series_progress
        return self

    def _forecast(self, steps=1, X=None, y=None, forecast_origin=None, quantiles=None):
        return forecast_tabular(self, steps, X, y, forecast_origin, quantiles)

    def _predict(self, history, dates, regressors, quantiles):
        steps = len(dates)
        context = history.rename_axis(index="timestamp", columns="item_id")
        context = context.stack(future_stack=True).rename("target").reset_index()
        index = pd.MultiIndex.from_product(
            [dates, history.columns], names=["timestamp", "item_id"]
        )

        # The backend counts rows, not periods, so forecast each series from its
        # last observation and return only the requested dates.
        paths = []
        for name, series in history.items():
            end = series.last_valid_index() if series.count() > 1 else history.index[-1]
            gap = self._calendar_between(end, dates[0])
            timestamps = gap[gap < dates[0]].append(dates)
            paths.append(pd.DataFrame({"timestamp": timestamps, "item_id": name}))
        future = pd.concat(paths, ignore_index=True).sort_values(
            "timestamp", kind="stable", ignore_index=True
        )
        requested = pd.MultiIndex.from_frame(future)
        if regressors is not None:
            known = regressors.reindex(dates).dropna(axis=1, how="all").columns
            names = {
                name: f"covariate_{number}" for number, name in enumerate(regressors)
            }
            if names:
                context = context.join(regressors.rename(columns=names), on="timestamp")
                future = future.join(
                    regressors[known].rename(columns=names), on="timestamp"
                )

        inferred = history.index.inferred_freq if len(history) >= 3 else None
        regular = (
            inferred is not None
            and len(requested) == len(index)
            and pd.date_range(history.index[-1], periods=steps + 1, freq=inferred)[
                1:
            ].equals(dates)
        )
        options = (
            {"prediction_length": steps}
            if regular and len(future.columns) == 2
            else {"future_df": future}
        )
        token = _show_series_progress.set(self.progressbar)
        try:
            prediction = self._backend.predict_df(
                context_df=context,
                quantiles=None if quantiles is None else list(quantiles),
                **options,
            ).reorder_levels(index.names)
        finally:
            _show_series_progress.reset(token)
        if (
            not prediction.index.is_unique
            or len(prediction) != len(requested)
            or not requested.isin(prediction.index).all()
        ):
            raise ValueError(
                "Backend forecasts do not match the requested dates and targets."
            )
        prediction = prediction.reindex(index)
        if quantiles is None:
            return prediction["target"].to_numpy().reshape(steps, len(history.columns))
        prediction.columns = prediction.columns.map(str)
        values = prediction[[str(level) for level in quantiles]]
        values = values.set_axis(quantiles, axis=1)
        values = values.rename_axis(index=["date", "variable"], columns="quantile")
        return values.stack(future_stack=True).rename("value").reset_index()
