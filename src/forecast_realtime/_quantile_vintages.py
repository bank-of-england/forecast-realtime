"""Coefficient tables refitted vintage by vintage."""

import copy
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd


def _split_value(key: pd.Timestamp, value: object) -> tuple[pd.DataFrame, Any]:
    if isinstance(value, pd.DataFrame):
        return value, None
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[0], pd.DataFrame)
        and (value[1] is None or isinstance(value[1], pd.DataFrame))
    ):
        return value
    raise TypeError(
        f"Vintage {key.date()} must map to a DataFrame y or a (y, X) tuple of "
        f"DataFrames; got {type(value).__name__}."
    )


def coefficients_by_vintage(
    model: Any,
    data: Mapping[Any, pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame | None]],
    vintages: Sequence[Any] | None = None,
    *,
    fit_kwargs: Mapping[str, Any] | None = None,
    **ci_kwargs: Any,
) -> pd.DataFrame:
    """Refit a model on each data vintage and stack its coefficient tables.

    This mirrors ``RealTimeModel`` conceptually, but takes the per-vintage
    frames explicitly: each vintage is fitted on exactly the frames given, so
    any trimming (for example to the last observed date) is the caller's
    responsibility. Each vintage is fitted on a deep copy of ``model``, which
    is left unfitted. Other keyword arguments (``ci_kwargs``, such as ``ci``
    and ``n_boot``) are passed to ``coefficients``.

    If ``ci_kwargs`` contains an integer or ``SeedSequence`` ``seed``,
    per-vintage seeds are spawned from it: the table is reproducible and the
    vintages draw independent bootstrap samples, even on identical data.

    Parameters
    ----------
    model : Any
        An unfitted model with ``fit`` and ``coefficients`` methods, such as
        ``ForecastQuantileRegression``.
    data : Mapping[Any, pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame | None]]
        Maps each vintage date (anything ``pd.Timestamp`` accepts) to that
        vintage's wide ``y`` DataFrame or a ``(y, X)`` tuple.
    vintages : Sequence[Any] | None
        Vintages to fit. Default None fits every key of ``data``. They are
        always fitted and returned in ascending date order.
    fit_kwargs : Mapping[str, Any] | None
        Extra keyword arguments for ``fit``, such as ``y_lags``. Default None.

    Returns
    -------
    pd.DataFrame
        A ``vintage_date`` column followed by the model's coefficient table,
        ordered by vintage and then the model's own row order.

    Raises
    ------
    TypeError
        If ``model`` lacks ``fit`` or ``coefficients``, ``data`` is not a
        Mapping, or a value is not a DataFrame or ``(y, X)`` tuple.
    ValueError
        If ``data`` is empty, two keys are the same date, or the selected
        vintages are empty or not in ``data``.

    Examples
    --------
    Build the mapping from long outturns with columns ``date``, ``variable``,
    ``vintage_date`` and ``value``:

    >>> data = {
    ...     v: frame.pivot(index="date", columns="variable", values="value")
    ...     for v, frame in outturns.groupby("vintage_date")
    ... }
    >>> model = ForecastQuantileRegression(steps=2)
    >>> table = coefficients_by_vintage(model, data, ci="percentile", seed=0)
    """
    for name in ("fit", "coefficients"):
        if not callable(getattr(model, name, None)):
            raise TypeError(f"model must have callable fit and coefficients; no {name}.")
    if not isinstance(data, Mapping):
        raise TypeError(f"data must be a Mapping; got {type(data).__name__}.")
    if not data:
        raise ValueError("data is empty; pass at least one vintage.")

    frames: dict[pd.Timestamp, tuple[pd.DataFrame, Any]] = {}
    for key, value in data.items():
        stamp = pd.Timestamp(key).as_unit("ns")
        if stamp in frames:
            raise ValueError(f"Duplicate vintage {stamp.date()} in data keys.")
        frames[stamp] = _split_value(stamp, value)

    available = sorted(frames)
    if vintages is None:
        selected = available
    else:
        selected = sorted({pd.Timestamp(v).as_unit("ns") for v in vintages})
        unknown = [v for v in selected if v not in frames]
        if unknown:
            names = ", ".join(str(v.date()) for v in unknown)
            choices = ", ".join(str(v.date()) for v in available)
            raise ValueError(f"Unknown vintage(s) {names}; available: {choices}.")
    if not selected:
        raise ValueError("No vintages selected.")

    seed = ci_kwargs.get("seed")
    seeds: list[Any] = [seed] * len(selected)
    if isinstance(seed, np.random.SeedSequence):
        seeds = seed.spawn(len(selected))
    # bool and negative seeds are left for coefficients() to reject.
    elif isinstance(seed, (int, np.integer)) and not isinstance(seed, bool) and seed >= 0:
        seeds = np.random.SeedSequence(seed).spawn(len(selected))

    tables = []
    for vintage, vintage_seed in zip(selected, seeds, strict=True):
        y, X = frames[vintage]
        fitted = copy.deepcopy(model).fit(y, X, **(fit_kwargs or {}))
        if "seed" in ci_kwargs:
            options = {**ci_kwargs, "seed": vintage_seed}
        else:
            options = ci_kwargs
        table = fitted.coefficients(**options)
        table.insert(0, "vintage_date", vintage)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)
