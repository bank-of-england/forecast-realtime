"""Floating-bar plots of quantile regression coefficients."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._quantile_kernel import QUANTILE_TOLERANCE

if TYPE_CHECKING:
    from matplotlib.figure import Figure

HIGHLIGHT_COLOUR = "tab:red"
NEUTRAL_COLOUR = "tab:gray"
ESTIMATE_COLOUR = "black"
ZERO_LINE_COLOUR = "black"
_REQUIRED = ("horizon", "quantile", "term", "estimate", "lower", "upper")
_MAX_DEFAULT_HORIZONS = 3


def _select_vintage(coefs: pd.DataFrame, vintage: Any) -> tuple[pd.DataFrame, Any]:
    if "vintage_date" not in coefs.columns:
        if vintage is not None:
            raise ValueError("vintage given but coefs has no vintage_date column.")
        return coefs, None
    dates = pd.to_datetime(coefs["vintage_date"])
    chosen = dates.max() if vintage is None else pd.Timestamp(vintage)
    if not (dates == chosen).any():
        choices = ", ".join(str(d.date()) for d in sorted(dates.unique()))
        raise ValueError(f"Unknown vintage {chosen.date()}; available: {choices}.")
    return coefs[dates == chosen], chosen


def _select_terms(coefs: pd.DataFrame, terms: Sequence[str] | None) -> list[str]:
    available = list(dict.fromkeys(coefs["term"]))
    if terms is None:
        return available
    unknown = [t for t in terms if t not in available]
    if unknown:
        raise ValueError(f"Unknown term(s) {unknown}; available: {available}.")
    return list(dict.fromkeys(terms))


def _select_horizons(coefs: pd.DataFrame, horizons: Sequence[int] | None) -> list[int]:
    available = sorted(int(h) for h in coefs["horizon"].unique())
    if horizons is None:
        if len(available) <= _MAX_DEFAULT_HORIZONS:
            return available
        positions = np.rint(np.linspace(0, len(available) - 1, _MAX_DEFAULT_HORIZONS))
        return [available[i] for i in np.unique(positions.astype(int))]
    unknown = [h for h in horizons if h not in available]
    if unknown:
        raise ValueError(f"Unknown horizon(s) {unknown}; available: {available}.")
    return sorted(set(horizons))


def _select_quantiles(
    coefs: pd.DataFrame, quantiles: Sequence[float] | None
) -> np.ndarray:
    available = np.unique(coefs["quantile"].to_numpy(float))
    if quantiles is None:
        return available
    chosen = []
    for q in quantiles:
        matches = available[np.abs(available - q) <= QUANTILE_TOLERANCE]
        if not matches.size:
            raise ValueError(f"Unknown quantile {q}; available: {available.tolist()}.")
        chosen.append(matches[0])
    return np.unique(chosen)


def _draw_panel(ax: Any, panel: pd.DataFrame, width: float) -> None:
    ax.axhline(0.0, color=ZERO_LINE_COLOUR, linewidth=0.8)
    lower = panel["lower"].to_numpy(float)
    upper = panel["upper"].to_numpy(float)
    finite = np.isfinite(lower) & np.isfinite(upper)
    if finite.any():
        excludes_zero = (lower[finite] > 0) | (upper[finite] < 0)
        ax.bar(
            panel["quantile"].to_numpy(float)[finite],
            height=upper[finite] - lower[finite],
            bottom=lower[finite],
            width=width,
            color=np.where(excludes_zero, HIGHLIGHT_COLOUR, NEUTRAL_COLOUR),
        )
    ax.plot(
        panel["quantile"],
        panel["estimate"],
        marker="o",
        linestyle="none",
        color=ESTIMATE_COLOUR,
        zorder=3,
    )


def plot_coefficients(
    coefs: pd.DataFrame,
    vintage: Any = None,
    terms: Sequence[str] | None = None,
    horizons: Sequence[int] | None = None,
    quantiles: Sequence[float] | None = None,
) -> tuple["Figure", np.ndarray]:
    """Plot coefficient estimates and intervals across quantile levels.

    Each panel shows one term at one horizon: a dot at the estimate for each
    level τ and a floating bar spanning its interval. Bars whose interval
    excludes zero are drawn in ``HIGHLIGHT_COLOUR``, others in
    ``NEUTRAL_COLOUR``; levels with NaN bounds get a dot only. Every panel has
    a horizontal line at zero.

    Parameters
    ----------
    coefs : pd.DataFrame
        Table from ``coefficients()`` or ``coefficients_by_vintage()``.
    vintage : Any
        Vintage to plot, for tables with a ``vintage_date`` column. Default
        None plots the latest vintage.
    terms : Sequence[str] | None
        Terms to plot, one row each. Default None plots all terms in order of
        first appearance.
    horizons : Sequence[int] | None
        Horizons to plot, one column each, ascending. Default None plots all
        horizons if there are at most three, else three evenly spaced ones
        including the first and last.
    quantiles : Sequence[float] | None
        Quantile levels to plot. Default None plots all.

    Returns
    -------
    tuple[Figure, np.ndarray]
        The figure and a 2-D array of axes of shape ``(len(terms),
        len(horizons))``.

    Raises
    ------
    ValueError
        If required columns are missing, or a requested vintage, term, horizon
        or quantile is not in the table.
    """
    import matplotlib.pyplot as plt

    missing = [c for c in _REQUIRED if c not in coefs.columns]
    if missing:
        raise ValueError(f"coefs is missing column(s): {missing}.")
    coefs, chosen_vintage = _select_vintage(coefs, vintage)
    term_list = _select_terms(coefs, terms)
    horizon_list = _select_horizons(coefs, horizons)
    levels = _select_quantiles(coefs, quantiles)
    width = 0.6 * np.diff(levels).min() if levels.size > 1 else 0.02

    in_levels = np.isin(coefs["quantile"].to_numpy(float), levels)
    fig, axes = plt.subplots(
        len(term_list),
        len(horizon_list),
        sharex=True,
        sharey="row",
        squeeze=False,
        figsize=(3.5 * len(horizon_list), 2.5 * len(term_list)),
    )
    for i, term in enumerate(term_list):
        for j, h in enumerate(horizon_list):
            ax = axes[i, j]
            mask = in_levels & (coefs["term"] == term) & (coefs["horizon"] == h)
            _draw_panel(ax, coefs[mask], width)
            ax.set_title(f"{term}, h={h}")
            if i == len(term_list) - 1:
                ax.set_xlabel("τ")

    title = "Quantile regression coefficients"
    if chosen_vintage is not None:
        title += f", vintage {chosen_vintage.date()}"
    fig.suptitle(title)
    fig.tight_layout()
    return fig, axes
