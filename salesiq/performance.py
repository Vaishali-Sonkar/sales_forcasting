"""Independent evaluation, validation experiments and model inspection."""

import pandas as pd
import plotly.express as px
import streamlit as st

from .core import metrics
from .data import bundle, experiments, metadata, table
from .ui import AMBER, BLUE, RED, cards, chart, series, usd


def performance(_: pd.Series) -> None:
    v, t = table("validation_results"), table("test_results")
    name = metadata()["selected_model"]
    r = t.loc[name]
    cards(
        ("Validation RMSE", usd(v.loc[name, "RMSE"])),
        ("Test RMSE", usd(r.RMSE)),
        ("Test MAE", usd(r.MAE)),
        ("Test WAPE", f"{r['WAPE (%)']:.2f}%"),
        ("Test bias", f"{r['Bias (%)']:+.2f}%"),
    )
    st.info(
        f"SARIMA had slightly lower independent test RMSE ({usd(t.loc['SARIMA', 'RMSE'])}). XGBoost won on validation RMSE and had lower absolute test bias than SARIMA ({t.loc['SARIMA', 'Bias (%)']:+.2f}%). Selection was fixed before testing."
    )
    st.write(
        "The first 1,278 days formed the initial training window. Validation and test each span 90 days. Each fold forecasts 30 days recursively before adding those actuals to the expanding training window and refitting. The deployment model uses all observed days."
    )
    a, b, c, e = st.tabs(
        ["Independent test", "Validation", "Optimization", "Selected features"]
    )
    for tab, d in [(a, t), (b, v)]:
        with tab:
            st.markdown(
                f"**{100 * (1 - d.loc[name, 'RMSE'] / d.loc['Weekday Average', 'RMSE']):.2f}% lower RMSE than Weekday Average**"
            )
            st.dataframe(d.round(2))
            st.caption(
                "MAE, RMSE and mean signed error (Bias) are in USD. Negative bias means underforecasting."
            )
    with a:
        p = table("test_predictions")
        series(p, "Independent test · actual vs predicted", colors=(BLUE, AMBER))
        err = p.Predicted - p.Actual
        cards(
            ("Underforecast days", int((err < 0).sum())),
            ("Overforecast days", int((err > 0).sum())),
            ("Net error", usd(err.sum())),
        )
        fig = px.histogram(
            x=err,
            color=err.map(lambda x: "Under" if x < 0 else "Over" if x else "Exact"),
            color_discrete_map={"Under": RED, "Over": AMBER},
            nbins=30,
        )
        fig.add_vline(x=0)
        chart(fig, "Signed error ($) · day count")
        st.markdown("**Test windows**")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Start": p.index[i].date(), **metrics(p.iloc[i : i + 30])}
                    for i in range(0, len(p), 30)
                ]
            ).round(2),
            hide_index=True,
        )
    with b:
        series(
            v.loc[[name, "Direct XGBoost"], ["RMSE", "MAE"]],
            "Recursive vs direct · validation",
            True,
            (BLUE, AMBER),
        )
        st.write(
            "Recursive prediction feeds each estimate into the next day. The direct model uses forecast horizon as an input and predicts each lead from the same origin."
        )
    with c:
        st.write(
            "Initial L2 → Pseudo-Huber loss → hyperparameter tuning → removal of raw calendar features. The winning blend put all weight on XGBoost."
        )
        try:
            tables = experiments()
            losses = tables["Objectives"].set_index("Model")
            path = pd.DataFrame(
                {
                    "RMSE": [
                        losses.loc["XGBoost L2", "RMSE"],
                        losses.loc["XGBoost Pseudo-Huber", "RMSE"],
                        v.loc["XGBoost Full", "RMSE"],
                        v.loc[name, "RMSE"],
                    ]
                },
                index=["Initial L2", "Pseudo-Huber", "Tuned", "Ablated"],
            )
            series(path, "Validation RMSE by development stage")
            for title, d in tables.items():
                st.markdown(f"**{title}**")
                if title == "Fold RMSE":
                    d.columns = ["Fold 1", "Fold 2", "Fold 3"]
                st.dataframe(d, hide_index=title != "Fold RMSE")
            st.caption(
                "Rounded validation tables from saved notebook outputs. Tuning and blend tables contain only the ten displayed candidates each."
            )
        except (OSError, ValueError, KeyError, IndexError, StopIteration):
            st.warning("Notebook experiment tables unavailable.")
    with e:
        model = bundle()["models"]["xgboost"]
        cols = bundle()["features"]
        st.write(
            f"{len(cols)} of 42 inputs retained ({1 - len(cols) / 42:.2%} reduction). Importance shows relative tree gain, not causal effects."
        )
        imp = pd.Series(model.feature_importances_, index=cols).sort_values()
        fig = px.bar(
            x=imp.values, y=imp.index, orientation="h", color_discrete_sequence=[BLUE]
        )
        fig.update_xaxes(tickformat=".0%")
        chart(fig, "Normalized gain", 850)
        st.dataframe(
            pd.DataFrame({"Training order": range(1, len(cols) + 1), "Input": cols}),
            hide_index=True,
        )
        st.json(
            {
                k: v
                for k, v in model.get_params().items()
                if v is not None and k != "missing"
            }
        )
    st.warning(
        "Large sales spikes are difficult to anticipate. Recursive errors can accumulate. Only 30-day windows were independently evaluated. No uncertainty intervals were estimated."
    )
