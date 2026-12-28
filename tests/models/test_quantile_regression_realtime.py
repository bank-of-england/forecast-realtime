"""Real-time and forecast_evaluation integration tests for quantile regression."""

import warnings

import forecast_evaluation as fe
import numpy as np
import pandas as pd
import pytest

import forecast_realtime as rt

GRID = (0.1, 0.5, 0.9)
STEPS = 2
LABEL = "qreg"
VINTAGES = pd.to_datetime(["2021-06-30", "2021-07-31", "2021-08-31"])
METADATA = [
    "date",
    "vintage_date",
    "forecast_horizon",
    "variable",
    "metric",
    "source",
    "frequency",
]
QUANTILE_COLUMNS = {*METADATA, "quantile", "value"}


def _outturns():
    """Monthly noisy trend; each later vintage revises every value by 0.2."""
    dates = pd.date_range("2018-01-31", periods=48, freq="ME")
    noise = np.random.default_rng(0).normal(0.0, 0.5, len(dates))
    values = 100.0 + 0.75 * np.arange(len(dates)) + noise
    frames = []
    for number, vintage in enumerate(VINTAGES):
        available = dates <= vintage
        frames.append(
            pd.DataFrame(
                {
                    "date": dates[available],
                    "variable": "target",
                    "vintage_date": vintage,
                    "frequency": "M",
                    "value": values[available] + 0.2 * number,
                    "metric": "levels",
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _data():
    return fe.ForecastData(
        outturns_data=_outturns(),
        metric="levels",
        compute_levels=False,
        data_check=False,
    )


def _run(data, **overrides):
    """Run an intercept-only quantile regression and assert no model failed."""
    options = {
        "y_variables": ["target"],
        "data_transformation": {"target": "levels"},
        "steps": STEPS,
        "first_forecast_horizon": 1,
        "first_vintage": "2021-06-30",
        "last_vintage": "2021-08-31",
    }
    options.update(overrides)
    model = rt.models.ForecastQuantileRegression(quantiles=GRID, steps=STEPS, label=LABEL)
    runner = rt.RealTimeModel(data=data, models=model)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        runner.forecast(**options)
    # Guards multi-model setups, where failures become warnings.
    assert not [str(w.message) for w in caught if "failed" in str(w.message)]
    return runner


def _sorted(frame, columns):
    return (
        frame.loc[:, columns]
        .sort_values(["vintage_date", "date", "variable"])
        .reset_index(drop=True)
    )


def test_realtime_runs_over_vintages():
    quantiles = _run(_data(), quantiles=list(GRID)).quantiles

    assert quantiles is not None
    assert not quantiles.empty
    assert set(quantiles.columns) == QUANTILE_COLUMNS
    assert set(quantiles["source"]) == {LABEL}
    assert pd.DatetimeIndex(sorted(quantiles["vintage_date"].unique())).equals(VINTAGES)
    for vintage, block in quantiles.groupby("vintage_date"):
        expected_dates = pd.date_range(vintage, periods=STEPS + 1, freq="ME")[1:]
        assert pd.DatetimeIndex(sorted(block["date"].unique())).equals(expected_dates)
        assert len(block) == STEPS * len(GRID)
    wide = quantiles.pivot_table(
        index=["vintage_date", "date"], columns="quantile", values="value"
    )
    assert list(wide.columns) == list(GRID)
    assert (np.diff(wide.to_numpy(), axis=1) >= 0).all()


@pytest.mark.parametrize("transformation", ["logs", "diff", "pop"])
def test_realtime_native_metric_preserved(transformation):
    data = _data()
    runner = _run(
        data,
        data_transformation={"target": transformation},
        reconstruct_levels=True,
        quantiles=list(GRID),
    )

    assert data.forecasts.empty
    assert runner.native_forecasts is None
    assert runner.quantiles is not None
    assert set(runner.quantiles["metric"]) == {transformation}
    assert np.isfinite(runner.quantiles["value"]).all()


def test_realtime_median_matches_point_forecast():
    point_data = _data()
    _run(point_data)
    density = _run(_data(), quantiles=list(GRID)).quantiles

    point = point_data.forecasts.query(f"source == '{LABEL}' and metric == 'levels'")
    median = density.query("quantile == 0.5")
    expected = _sorted(point, METADATA + ["value"])
    actual = _sorted(median, METADATA + ["value"])
    assert len(actual) == len(VINTAGES) * STEPS
    pd.testing.assert_frame_equal(actual[METADATA], expected[METADATA], check_dtype=False)
    np.testing.assert_allclose(actual["value"], expected["value"])


def test_quantiles_ingest_into_density_forecast_data_without_rearrangement():
    quantiles = _run(_data(), quantiles=list(GRID)).quantiles

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        density = fe.DensityForecastData(
            outturns_data=_outturns(), forecasts_data=quantiles
        )

    assert not [w for w in caught if "Rearranged" in str(w.message)]
    stored = density.density_forecasts
    assert len(stored) == len(quantiles)
    assert set(stored["source"]) == {LABEL}
    keys = ["vintage_date", "date", "quantile"]
    np.testing.assert_allclose(
        stored.sort_values(keys)["value"], quantiles.sort_values(keys)["value"]
    )
