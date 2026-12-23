"""Executive, forecasting and planning views."""

from calendar import day_name

import pandas as pd
import streamlit as st

from .core import growth
from .data import predict, table
from .ui import FREQ, GREEN, cards, horizon, preview, series, usd


def overview(s: pd.Series) -> None:
    annual, monthly = s.resample("YE").sum(), s.resample("ME").sum()
    best = monthly.idxmax()
    cards(
        ("Historical revenue", usd(s.sum())),
        ("Daily average", usd(s.mean())),
        (f"{annual.index[-1]:%Y} vs prior year", f"{growth(annual):+.1f}%"),
        (f"{monthly.index[-1]:%b} vs prior month", f"{growth(monthly):+.1f}%"),
    )
    series(monthly.to_frame("Revenue"), "Monthly revenue · all observations")
    left, right = st.columns(2)
    with left:
        series(
            annual.rename(index=lambda x: str(x.year)).to_frame("Revenue"),
            "Annual totals",
            True,
        )
    with right:
        comp = monthly.groupby(monthly.index.year).tail(12)
        d = comp.to_frame("Sales").assign(
            Year=comp.index.strftime("%Y"), Month=comp.index.month
        )
        series(
            d.pivot(index="Month", columns="Year", values="Sales"),
            "Monthly comparison · January to December",
            colors=("#7087A9", "#BCA9FF", "#7ED4FF", "#498DFF"),
        )
    st.info(
        f"Revenue peaked in {best:%B %Y} at {usd(monthly.max())}, {monthly.max() / monthly.mean():.1f}× the monthly average. {s.idxmax():%d %b %Y} was the strongest day at {usd(s.max())}. The first January starts on {s.index[0]:%d %b}."
    )
    f = predict(60)
    cards(
        ("Next 30 days", usd(f.head(30).sum())),
        ("Next 60 days · exploratory", usd(f.sum())),
        ("Best month", f"{best:%b %Y}"),
    )
    st.warning(
        "Only the 30-day horizon was independently evaluated. The 60-day total includes the first 30 days."
    )
    preview(s.tail(90), f)


def forecasting(s: pd.Series) -> None:
    days = horizon()
    f = predict(days)
    cards(
        ("Projected revenue", usd(f.sum())),
        ("Daily average", usd(f.mean())),
        (f"Peak · {f.idxmax():%d %b}", usd(f.max())),
        (f"Low · {f.idxmin():%d %b}", usd(f.min())),
    )
    rule = FREQ[st.radio("Reporting interval", list(FREQ)[:3], horizontal=True)]
    preview(s.tail(180), f, rule)
    d = f.resample(rule).agg(["sum", "mean", "size"])
    d.columns = ["Forecast", "Daily average", "Days"]
    d.index = d.index.where(d.index <= f.index[-1], f.index[-1])
    if rule == "D":
        d = d[["Forecast"]]
    else:
        st.caption("The table and CSV use the last included date for each period.")
    d["Cumulative"] = d.Forecast.cumsum()
    series(d[["Cumulative"]], "Cumulative forecast", colors=(GREEN,))
    st.dataframe(
        d.round(2), column_config={"Date": st.column_config.DateColumn("Period end")}
    )
    st.download_button(
        "Download forecast CSV",
        d.to_csv().encode(),
        f"salesiq-{days}d-{rule}.csv",
        "text/csv",
        type="primary",
    )


def insights(s: pd.Series) -> None:
    days = horizon()
    f = predict(days)
    avg = s.groupby(s.index.dayofweek).mean()
    ref = s.tail(days).sum()
    cards(
        ("Expected revenue", usd(f.sum())),
        ("Prior equal window", usd(ref)),
        ("Change", f"{f.sum() / ref - 1:+.1%}"),
    )
    st.subheader("Revenue planning")
    st.write(
        f"From {f.index[0]:%d %b} through {f.index[-1]:%d %b %Y}, budget against {usd(f.mean())} per day. The highest projection is {usd(f.max())} on {f.idxmax():%A %d %b} and the lowest is {usd(f.min())} on {f.idxmin():%A %d %b}. Review scheduled promotions before assigning peak-day coverage."
    )
    series(f.to_frame(), "Daily plan", colors=(GREEN,))
    st.subheader("Operating rhythm")
    st.write(
        f"Historically, {day_name[avg.idxmax()]} leads at {usd(avg.max())} per day versus {usd(avg.min())} on {day_name[avg.idxmin()]}. Check traffic and order volume on these weekdays before changing staffing."
    )
    st.write(
        f"Latest annual growth was {growth(s.resample('YE').sum()):+.1f}% and latest monthly growth was {growth(s.resample('ME').sum()):+.1f}%. Compare the plan with the same season last year, when revenue was {usd(s.reindex(f.index - pd.DateOffset(years=1)).sum())}."
    )
    r = table("test_results").loc["XGBoost Ablation"]
    st.warning(
        f"Test WAPE was {r['WAPE (%)']:.1f}% and signed bias was {r['Bias (%)']:+.1f}%. The model underestimated total revenue. Reconcile actuals weekly and refresh the plan as observations arrive. Aggregate dollars cannot establish SKU demand."
    )
