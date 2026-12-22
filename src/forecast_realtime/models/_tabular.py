"""Forecast inputs shared by TabICLv2 and TabPFN."""

import numpy as np
import pandas as pd


def _timestamps(frame):
    if isinstance(frame.index, pd.PeriodIndex):
        return frame.set_axis(frame.index.to_timestamp(how="end").normalize())
    return frame


def forecast_tabular(model, steps, X, y, forecast_origin, quantiles):
    """Predict each date using the same features in its history and forecast row."""
    history = _timestamps(model.y if y is None else y).loc[
        :forecast_origin, model.y.columns
    ]
    dates = model._forecast_dates(forecast_origin, steps)
    predictors = None
    if model.X is not None:
        predictors = _timestamps(model.X if X is None else X).reindex(
            columns=model.X.columns
        )
    match = getattr(model, "match_forecast_features", None)
    if match is None:
        match = model.y_lags > 0 or any(lag > 0 for lag in model.X_lags.values())
    if not match or predictors is None:
        return model._predict(history, dates, predictors, quantiles)

    available = predictors.reindex(dates).notna()
    groups = {}
    for position, mask in enumerate(map(tuple, available.to_numpy())):
        groups.setdefault(mask, []).append(position)
    if len(groups) == 1:
        return model._predict(
            history, dates, predictors.loc[:, available.iloc[0]], quantiles
        )
    rows = [None] * len(dates)
    for mask, positions in groups.items():
        # One call per feature set, through its last date; earlier dates feed the
        # backend's lag and rolling features.
        path = model._predict(
            history,
            dates[: positions[-1] + 1],
            predictors.loc[:, np.array(mask)],
            quantiles,
        )
        for position in positions:
            rows[position] = (
                path[position : position + 1]
                if quantiles is None
                else path.loc[path["date"].eq(dates[position])]
            )
    return (
        np.concatenate(rows) if quantiles is None else pd.concat(rows, ignore_index=True)
    )
