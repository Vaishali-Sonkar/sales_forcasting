"""Pure daily inference and reporting calculations."""

import numpy as np
import pandas as pd


def validate(s: pd.Series) -> None:
    """Require chronological, uninterrupted, finite daily revenue."""
    if (
        len(s) < 90
        or not isinstance(s.index, pd.DatetimeIndex)
        or not s.index.equals(pd.date_range(s.index[0], periods=len(s)))
        or not pd.api.types.is_numeric_dtype(s)
        or not np.isfinite(s).all()
        or (s < 0).any()
    ):
        raise ValueError("Invalid daily history")


def features(s: pd.Series, columns: list[str]) -> pd.DataFrame:
    """Notebook cell 135 after calendar ablation. History ends at t-1."""
    date = s.index[-1] + pd.Timedelta(days=1)
    row = {f"lag_{k}": s.iloc[-k] for k in (1, 2, 3, 7, 14, 21, 28, 30)}
    for width in (7, 14, 30, 90):
        for stat in ("mean", "std", "median", "max", "min"):
            row[f"rolling_{stat}_{width}"] = getattr(s.tail(width), stat)()
    for name, phase in (
        ("dow", 2 * np.pi * date.dayofweek / 7),
        ("month", 2 * np.pi * (date.month - 1) / 12),
    ):
        row[name + "_sin"] = np.sin(phase)
        row[name + "_cos"] = np.cos(phase)
    row["time_idx"] = len(s)
    if set(row) != set(columns) or len(columns) != len(row):
        raise ValueError("Feature schema mismatch")
    return pd.DataFrame([row], index=[date])[columns]


def forecast(bundle: dict, days: int) -> pd.Series:
    """Feed only prior observations and clipped predictions into each step."""
    if type(days) is not int or not 7 <= days <= 60:
        raise ValueError("Expected 7–60 days")
    s = bundle["history"].astype(float).copy()
    validate(s)
    for _ in range(days):
        x = features(s, bundle["features"])
        value = float(bundle["models"]["xgboost"].predict(x)[0])
        if not np.isfinite(value):
            raise ValueError("Invalid prediction")
        s.loc[x.index[0]] = max(value, 0.0)
    return s.tail(days).rename("Forecast").rename_axis("Date")


def growth(s: pd.Series) -> float:
    """Latest percentage change, undefined with no prior revenue."""
    return 100 * (s.iloc[-1] / s.iloc[-2] - 1) if len(s) > 1 and s.iloc[-2] else np.nan


def metrics(d: pd.DataFrame) -> dict[str, float]:
    """Notebook signed errors are prediction minus actual."""
    e = d.Predicted - d.Actual
    total = d.Actual.sum()
    return {
        "MAE": e.abs().mean(),
        "RMSE": np.sqrt((e**2).mean()),
        "WAPE (%)": 100 * e.abs().sum() / d.Actual.abs().sum()
        if d.Actual.abs().sum()
        else np.nan,
        "Bias": e.mean(),
        "Bias (%)": 100 * e.sum() / total if total else np.nan,
    }
