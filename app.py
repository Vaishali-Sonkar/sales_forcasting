"""SalesIQ Streamlit entry point."""

import logging

import streamlit as st

from salesiq.data import table
from salesiq.history import analytics
from salesiq.performance import performance
from salesiq.views import forecasting, insights, overview

st.set_page_config(
    page_title="SalesIQ — Sales Intelligence & Forecasting", layout="wide"
)
st.markdown(
    """<style>
[data-testid="stMetric"] {background:#11213a;border-radius:14px}
[data-testid="stMetricValue"] {font-size:1.65rem;font-weight:600}
[data-testid="stSidebar"] {border-right:1px solid #243854}
.block-container {padding-top:3.8rem;max-width:1550px}
</style>""",
    unsafe_allow_html=True,
)
pages = {
    "Executive overview": overview,
    "Sales forecasting": forecasting,
    "Historical analytics": analytics,
    "Model performance": performance,
    "Business insights": insights,
}
with st.sidebar:
    st.title("Sales:blue[IQ]")
    st.caption("Sales Intelligence & Forecasting")
    st.divider()
    page = st.radio("Workspace", list(pages))
    st.divider()
    st.caption("SUPERSTORE   /   USD")
    st.write("Aggregate daily sales")
    st.caption("XGBoost · Pseudo-Huber")
st.title(page)
try:
    history = table("historical_sales").Sales
    st.caption(
        f"Observed {history.index[0]:%d %b %Y} – {history.index[-1]:%d %b %Y}   ·   USD   ·   Forecast origin is the end of this historical dataset"
    )
    pages[page](history)
except Exception:
    logging.getLogger(__name__).exception("Unable to render %s", page)
    st.error(
        "This section could not load. Check the local exports, model checksum and XGBoost runtime, then restart SalesIQ."
    )
