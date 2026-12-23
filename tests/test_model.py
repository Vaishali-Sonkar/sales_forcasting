"""Regression checks against original notebook exports."""

import numpy as np
import pandas as pd
import pytest

from salesiq.core import features, forecast, growth, metrics, validate
from salesiq.data import bundle, metadata, orders, table


def test_source_alignment():
    b = bundle()
    s = table("historical_sales").Sales
    assert len(s) == 1458 and len(b["features"]) == 33
    assert b["validated_horizon"] == 30
    np.testing.assert_allclose(
        orders().Sales.groupby(level=0).sum().reindex(s.index, fill_value=0), s
    )
    np.testing.assert_allclose(table("test_predictions").Actual, s.tail(90))


@pytest.mark.parametrize(
    "issue", ["gap", "duplicate", "nan", "inf", "text", "negative"]
)
def test_invalid_history(issue):
    s = table("historical_sales").Sales.copy()
    if issue == "gap":
        s = s.drop(s.index[12])
    elif issue == "duplicate":
        s = pd.concat([s, s.tail(1)])
    elif issue == "text":
        s = s.astype(str)
    else:
        s.iloc[1] = {"inf": np.inf, "nan": np.nan, "negative": -1}[issue]
    with pytest.raises(ValueError):
        validate(s)


@pytest.mark.parametrize("length", [900, 1458])
def test_features(length):
    b = bundle()
    s = b["history"].iloc[:length]
    date = s.index[-1] + pd.Timedelta(days=1)
    x = features(s, b["features"])
    assert x.index[0] == date
    assert list(x) == b["models"]["xgboost"].get_booster().feature_names
    for k in (1, 2, 3, 7, 14, 21, 28, 30):
        assert x[f"lag_{k}"].iat[0] == s.iloc[-k]
    for w in (7, 14, 30, 90):
        a = s.to_numpy()[-w:]
        np.testing.assert_allclose(
            x.filter(regex=f"^rolling_.*_{w}$").values[0],
            [a.mean(), a.std(ddof=1), np.median(a), a.max(), a.min()],
        )
    angles = 2 * np.pi * np.array([date.weekday() / 7, (date.month - 1) / 12])
    np.testing.assert_allclose(
        x.values[0, -5:],
        [
            np.sin(angles[0]),
            np.cos(angles[0]),
            np.sin(angles[1]),
            np.cos(angles[1]),
            length,
        ],
        atol=1e-12,
    )


@pytest.mark.parametrize("days", [7, 30, 45, 60])
def test_recursive_replay(days):
    b = bundle()
    original = b["history"].copy()
    expected = table("future_forecast").iloc[:days]
    f = forecast(b, days)
    assert len(f) == days and f.index.equals(expected.index)
    assert f.index[0] == original.index[-1] + pd.Timedelta(days=1)
    assert (f >= 0).all() and np.isfinite(f).all()
    np.testing.assert_allclose(f, expected["Forecasted Sales"], rtol=0, atol=0.001)
    np.testing.assert_allclose(f.cumsum(), expected["Cumulative Sales"])
    pd.testing.assert_series_equal(original, b["history"])


@pytest.mark.parametrize("days", [6, 61, 30.5])
def test_horizon_guard(days):
    with pytest.raises(ValueError):
        forecast(bundle(), days)


def test_recursive_input():
    b = bundle()
    calls = []
    model = b["models"]["xgboost"]

    class Recorder:
        def predict(self, x):
            calls.append(x)
            return model.predict(x)

    f = forecast({**b, "models": {"xgboost": Recorder()}}, 7)
    np.testing.assert_allclose([x.lag_1.iat[0] for x in calls[1:]], f.iloc[:-1])
    assert calls[-1].time_idx.iat[0] == len(b["history"]) + 6


def test_metrics():
    for key, value in metrics(table("test_predictions")).items():
        assert value == pytest.approx(metadata()["test_metrics"][key])
    annual = table("historical_sales").Sales.resample("YE").sum()
    assert growth(annual) == pytest.approx(annual.pct_change().iloc[-1] * 100)
    assert np.isnan(growth(annual.head(1)))
