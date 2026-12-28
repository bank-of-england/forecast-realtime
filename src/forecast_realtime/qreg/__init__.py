"""Linear quantile regression: tick loss, LP, rearrangement, estimators, bootstrap."""

from ._estimators import (
    FrequentistQuantileEstimator,
    QuantileEstimator,
    QuantileFit,
    resolve_estimator,
)
from ._inference import (
    bootstrap_coefficients,
    moving_block_indices,
    pairs_indices,
    summarise_intervals,
    wild_bootstrap_responses,
)
from ._kernel import (
    DEFAULT_QUANTILES,
    QUANTILE_TOLERANCE,
    apply_crossing_policy,
    fit_linear_quantile,
    rearrange_quantiles,
    tick_loss,
    validate_quantiles,
)
from ._plotting import plot_coefficients
from ._vintages import coefficients_by_vintage

__all__ = [
    "DEFAULT_QUANTILES",
    "FrequentistQuantileEstimator",
    "QUANTILE_TOLERANCE",
    "QuantileEstimator",
    "QuantileFit",
    "apply_crossing_policy",
    "bootstrap_coefficients",
    "coefficients_by_vintage",
    "fit_linear_quantile",
    "moving_block_indices",
    "pairs_indices",
    "plot_coefficients",
    "rearrange_quantiles",
    "resolve_estimator",
    "summarise_intervals",
    "tick_loss",
    "validate_quantiles",
    "wild_bootstrap_responses",
]
