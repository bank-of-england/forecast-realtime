"""Random-walk benchmark model."""

import numpy as np
import pandas as pd

from forecast_realtime.forecast_model import ForecastModel


class ForecastRandomWalk(ForecastModel):
    """Random-walk benchmark that carries each target's latest value forward.

    Each target is forecast independently. Regressors (``X``) are ignored.
    ``data_transformation`` can be used to apply the model to levels,
    differences, or growth rates; the realtime framework back-transforms
    forecasts when required.

    Parameters
    ----------
    label : str | None
        Name used to identify the model's forecasts. Defaults to the class name.
    formula : str | None
        Optional formula selecting the target variables, e.g. ``"a + b ~ ."``.
    data_transformation : dict[str, str] | None
        Optional model-owned raw-input transformation configuration.
    """

    _needs_ragged_edge_imputation = False

    def __init__(
        self,
        label: str | None = None,
        formula: str | None = None,
        data_transformation: dict[str, str] | None = None,
    ):
        super().__init__(
            label=label,
            formula=formula,
            data_transformation=data_transformation,
        )
        self.last_values_: dict[str, float] = {}

    def _fit(self, y: pd.DataFrame, X: pd.DataFrame | None = None, **kwargs):
        """Store the most recent observed value for each target."""
        self.last_values_ = {}
        for column in y.columns:
            observed = y[column].dropna()
            if observed.empty:
                raise ValueError(f"No observations available for {column!r}.")
            self.last_values_[column] = observed.iloc[-1]
        return self

    def _forecast(
        self,
        steps: int = 1,
        X: pd.DataFrame | None = None,
        y: pd.DataFrame | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Repeat each target's latest observed value for every forecast step."""
        values = np.asarray(list(self.last_values_.values()), dtype=float)
        return np.tile(values, (steps, 1))
