"""Local trusted exports and read-only notebook output adapters."""

import hashlib
import json
from io import BytesIO, StringIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from .core import forecast, validate

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
DIGEST = "a046f62104b6a18e0a3be061e982b03d6a9ba223e9b85d0ab0581321a1e491cc"


@st.cache_data
def metadata() -> dict:
    return json.loads((ART / "metadata.json").read_text())


@st.cache_data
def table(name: str) -> pd.DataFrame:
    """Check keys and required numeric columns before charting."""
    fields = {
        "historical_sales": ["Sales"],
        "test_predictions": ["Actual", "Predicted"],
        "future_forecast": ["Forecasted Sales", "Cumulative Sales", "Weekly Average"],
    }
    key = "Date" if name in fields else "Model"
    cols = fields.get(name, ["MAE", "RMSE", "WAPE (%)", "Bias", "Bias (%)"])
    d = pd.read_csv(ART / f"{name}.csv").set_index(key, verify_integrity=True)[cols]
    if d.empty or d.index.hasnans or not np.isfinite(d.values).all():
        raise ValueError(name)
    if key == "Date":
        d.index = pd.to_datetime(d.index, format="%Y-%m-%d")
        if not d.index.equals(pd.date_range(d.index[0], periods=len(d))):
            raise ValueError(name)
    if name == "historical_sales":
        validate(d.Sales)
    return d


@st.cache_resource
def bundle() -> dict:
    """Deserialize only the exact supplied bytes and verify cross-file alignment."""
    raw = (ART / "forecast_model.joblib").read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected model")
    b = joblib.load(BytesIO(raw))
    m = metadata()
    s = table("historical_sales").Sales
    if (
        b["model_name"] != m["selected_model"]
        or b["validated_horizon"] != m["validated_horizon"]
        or b["features"] != b["models"]["xgboost"].get_booster().feature_names
        or len(b["features"]) != m["feature_count"]
        or len(s) != m["training_observations"]
        or s.index[-1] != pd.Timestamp(m["last_training_date"])
        or not s.index.equals(b["history"].index)
        or not np.allclose(s, b["history"])
    ):
        raise ValueError("Inconsistent exports")
    return b


@st.cache_data
def predict(days: int) -> pd.Series:
    return forecast(bundle(), days)


@st.cache_data
def orders() -> pd.DataFrame:
    """Read only fields required for historical analysis."""
    cols = [
        "Order Date",
        "Sales",
        "Category",
        "Sub-Category",
        "Region",
        "Segment",
        "Product Name",
        "Profit",
        "Discount",
    ]
    d = pd.read_csv(ROOT / "Superstore.csv", encoding="latin1", usecols=cols)
    d["Order Date"] = pd.to_datetime(d["Order Date"], format="%d-%m-%Y")
    if (
        d.isna().any().any()
        or not np.isfinite(d[["Sales", "Profit", "Discount"]].values).all()
    ):
        raise ValueError("Invalid transactions")
    return d.set_index("Order Date").sort_index()


@st.cache_data
def experiments() -> dict[str, pd.DataFrame]:
    """Read saved HTML tables only. Never run notebook cells."""
    cells = json.loads((ROOT / "sales_forecast.ipynb").read_text())["cells"]
    results = {}
    for i, label in [
        (171, "Objectives"),
        (172, "Fold RMSE"),
        (179, "Tuning · top 10"),
        (187, "Ablation"),
        (202, "Blends · top 10"),
    ]:
        html = next(
            o["data"]["text/html"]
            for o in cells[i]["outputs"]
            if "text/html" in o.get("data", {})
        )
        results[label] = pd.read_html(StringIO("".join(html)), index_col=0)[0]
    return results
