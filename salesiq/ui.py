"""Shared presentation for revenue and evaluation pages."""

import pandas as pd
import plotly.express as px
import streamlit as st

BLUE, GREEN, RED, AMBER = "#599FFF", "#34D5A0", "#FF7184", "#FFB955"
FREQ = {"Daily": "D", "Weekly": "W-SUN", "Monthly": "ME", "Yearly": "YE"}


def usd(x: float) -> str:
    return f"${x:,.0f}"


def cards(*items: tuple) -> None:
    with st.container(horizontal=True, horizontal_alignment="distribute"):
        for label, value in items:
            with st.container(width=215):
                st.metric(label, value, border=True)


def chart(fig, title: str, height: int = 320) -> None:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        fig.update_layout(
            height=height,
            margin={"t": 12, "b": 8, "l": 6, "r": 8},
            legend={
                "orientation": "h",
                "y": 1.02,
                "yanchor": "bottom",
                "title_text": "",
            },
            xaxis_title=None,
            yaxis_title=None,
            separators=".,",
        )
        st.plotly_chart(fig, config={"displaylogo": False, "scrollZoom": False})


def series(
    d: pd.DataFrame, title: str, bar: bool = False, colors: tuple = (BLUE, GREEN, AMBER)
) -> None:
    fig = (px.bar if bar else px.line)(
        d, x=d.index, y=list(d.columns), color_discrete_sequence=list(colors)
    )
    if bar:
        fig.update_layout(barmode="group")
    else:
        fig.update_traces(
            line_width=2, mode="lines+markers" if len(d) < 40 else "lines"
        )
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    fig.update_traces(hovertemplate="%{y:$,.2f}<extra>%{fullData.name}</extra>")
    fig.update_layout(hovermode="x unified")
    chart(fig, title)


def preview(s: pd.Series, f: pd.Series, rule: str = "D") -> None:
    d = pd.concat(
        [s.rename("Historical").resample(rule).sum(), f.resample(rule).sum()], axis=1
    )
    series(d, "Historical and forecast revenue", rule != "D")
    if rule != "D":
        st.caption(
            "Period-end labels. Boundary periods include only available days. Split bars separate observed and forecast amounts."
        )


def horizon() -> int:
    days = st.slider("Forecast horizon in days", 7, 60, 30)
    if days > 30:
        st.warning(
            "Days 31–60 are exploratory. Only the 30-day horizon was independently evaluated."
        )
    else:
        st.caption("Independent evaluation used 30-day forecast windows.")
    return days
