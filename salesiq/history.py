"""Historical exploration scoped to transaction filters."""

import pandas as pd
import plotly.express as px
import streamlit as st

from .data import orders
from .ui import AMBER, BLUE, FREQ, cards, chart, series, usd


def analytics(s: pd.Series) -> None:
    st.caption(
        "Filters affect historical analysis only. All forecasts cover the entire business."
    )
    dates = st.date_input(
        "Order dates",
        (s.index.min(), s.index.max()),
        min_value=s.index.min(),
        max_value=s.index.max(),
    )
    if len(dates) != 2:
        return
    s = s.loc[dates[0] : dates[1]]
    try:
        d = orders().loc[dates[0] : dates[1]]
    except (OSError, ValueError, KeyError):
        d = None
        st.warning("Transaction detail unavailable. Showing aggregate history.")
    if d is not None:
        with st.expander("Business filters", expanded=True):
            for col, k in zip(
                st.columns(2) * 2, ["Region", "Segment", "Category", "Sub-Category"]
            ):
                selected = col.multiselect(k, sorted(d[k].unique()))
                if selected:
                    d = d[d[k].isin(selected)]
        if d.empty:
            st.info("No orders in this selection.")
            return
        s = d.Sales.groupby(level=0).sum().reindex(s.index, fill_value=0)
    q1, q3 = s.quantile([0.25, 0.75])
    cutoff = q3 + 1.5 * (q3 - q1)
    peaks = s[s > cutoff].sort_values(ascending=False)
    cards(
        ("Sales", usd(s.sum())),
        ("Daily average", usd(s.mean())),
        ("Zero-sales days", int(s.eq(0).sum())),
        ("High outliers", len(peaks)),
    )
    trend, season, events, business = st.tabs(
        ["Revenue", "Seasonality", "Extreme days", "Business mix"]
    )
    with trend:
        rule = FREQ[st.radio("Interval", list(FREQ), horizontal=True, index=2)]
        totals = s.resample(rule).sum()
        series(totals.to_frame("Revenue"), "Revenue by period", True)
        series(
            pd.DataFrame(
                {
                    "Daily": s,
                    "7-day mean": s.rolling(7).mean(),
                    "30-day mean": s.rolling(30).mean(),
                }
            ),
            "Trailing averages",
        )
        st.caption(
            "Growth compares consecutive displayed periods. Edge periods may be incomplete. Growth from zero is undefined."
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Revenue": totals,
                    "Growth (%)": totals.pct_change().replace(
                        [float("inf"), -float("inf")], float("nan")
                    )
                    * 100,
                }
            ).round(2)
        )
    with season:
        for label, key, fmt in [
            ("weekday", s.index.dayofweek, "%a"),
            ("month", s.index.month, "%b"),
        ]:
            means = s.groupby(key).mean()
            means.index = [s.index[key == i][0].strftime(fmt) for i in means.index]
            series(means.to_frame("Average"), "Mean daily sales by " + label, True)
        mat = s.groupby([s.index.year, s.index.month]).sum().unstack()
        mat.index = mat.index.astype(str)
        chart(
            px.imshow(
                mat,
                color_continuous_scale="Blues",
                aspect="auto",
                labels={"color": "USD", "x": "Month", "y": "Year"},
            ),
            "Revenue by year and month",
        )
    with events:
        chart(
            px.histogram(x=s, nbins=50, color_discrete_sequence=[BLUE]),
            "Daily revenue ($) · day count",
        )
        st.caption(f"Events above Q3 + 1.5 × IQR ({usd(cutoff)}) are retained.")
        st.dataframe(peaks.to_frame("Revenue"))
        with st.expander("Zero-sales dates"):
            st.dataframe(s[s == 0].to_frame())
    with business:
        if d is None:
            return
        cards(
            ("Profit", usd(d.Profit.sum())),
            ("Profit margin", f"{d.Profit.sum() / d.Sales.sum():.1%}"),
        )
        dim = st.selectbox(
            "Breakdown",
            ["Category", "Sub-Category", "Region", "Segment", "Product Name"],
        )
        mix = (
            d.groupby(dim)[["Sales", "Profit"]]
            .sum()
            .sort_values("Sales", ascending=False)
        )
        mix["Margin (%)"] = 100 * mix.Profit / mix.Sales
        st.dataframe(mix.round(2))
        st.markdown("**Top 10 products by revenue**")
        st.dataframe(
            d.groupby("Product Name")[["Sales", "Profit"]]
            .sum()
            .nlargest(10, "Sales")
            .round(2)
        )
        fig = px.scatter(
            d,
            x="Discount",
            y="Profit",
            opacity=0.5,
            color_discrete_sequence=[AMBER],
            hover_data=["Category", "Sales"],
        )
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(tickprefix="$")
        chart(fig, "Discount vs profit · one point per order line")
