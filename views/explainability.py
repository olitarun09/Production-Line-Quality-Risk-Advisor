"""Module 7 - Explainability: permutation and impurity importance, global and local SHAP values."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import ui

from src.data import SENSORS, TYPE
from src.explain import ShapExplainer, impurity_table, permutation_table
from src.ranking import rank_by_risk
from src.state import get_dataset, get_result

result = get_result()
key = get_dataset()["hash"]
ui.header("Explainability", f"Which measurements drive the {result.best}'s risk scores overall, and why one observation got its score.", kicker="Model reasoning")


@st.cache_data(show_spinner="Computing permutation importance…")
def _perm(_result, key, model):
    return permutation_table(_result, model)


@st.cache_resource(show_spinner="Preparing the SHAP explainer…")
def _explainer(_result, key, model):
    return ShapExplainer(_result, model)


@st.cache_data(show_spinner="Computing SHAP values for the test set…")
def _global_shap(_ex, key, model, n=500):
    X = result.notes["X_test"].sample(min(n, result.n_test), random_state=1)
    values, _ = _ex.explain(X)
    return values.abs().mean().sort_values(ascending=False)


a, b = st.columns(2)
with a:
    perm = _perm(result, key, result.best)
    fig = px.bar(perm.iloc[::-1], x="Importance", y="Feature", orientation="h", error_x="Std",
                 title=f"Permutation importance ({result.best})", color_discrete_sequence=[ui.ACCENT])
    fig.update_layout(height=380, xaxis_title="drop in average precision when shuffled")
    st.plotly_chart(fig, width="stretch")
with b:
    imp = impurity_table(result)
    if imp is not None:
        fig = px.bar(imp.iloc[::-1], x="Importance", y="Feature", orientation="h", title="Impurity importance (Random Forest)",
                     color_discrete_sequence=[ui.NEUTRALS[0]])
        fig.update_layout(height=380, xaxis_title="share of Gini impurity reduction")
        st.plotly_chart(fig, width="stretch")

ex = _explainer(result, key, result.best)
g = _global_shap(ex, key, result.best)
fig = px.bar(g.iloc[::-1].reset_index(), x=0, y="index", orientation="h", title="Global SHAP importance: mean |SHAP value| on 500 test observations",
             color_discrete_sequence=[ui.NEUTRALS[0]])
fig.update_layout(height=360, xaxis_title="mean |change in predicted failure probability|", yaxis_title="")
st.plotly_chart(fig, width="stretch")

st.subheader("Local explanation for one observation")
test = result.test
best_scores = result.scores[result.best]
ids = list(test["id"].iloc[rank_by_risk(best_scores)])
default = st.session_state.get("top_ids", ids)[0]
pid = st.selectbox("Product ID (test set, highest risk first)", ids, index=ids.index(default) if default in ids else 0)
idx = int(np.flatnonzero(test["id"].to_numpy() == pid)[0])
X_one = result.notes["X_test"].iloc[[idx]]
values, base = ex.explain(X_one)
phi = values.iloc[0].sort_values(key=np.abs, ascending=False)
pred = float(base[0] + phi.sum())
c1, c2, c3 = st.columns(3)
c1.metric("Baseline (expected value)", f"{base[0]:.1%}")
c2.metric("This observation", f"{pred:.1%}")
c3.metric("Actual outcome", "Failure" if test.loc[idx, "Machine failure"] == 1 else "No failure")
st.caption(" · ".join(f"{c}: {test.loc[idx, c]}" for c in [TYPE] + SENSORS))
fig = go.Figure(go.Waterfall(orientation="h", y=list(phi.index)[::-1], x=list(phi.values)[::-1], base=base[0],
                             measure=["relative"] * len(phi), decreasing=dict(marker_color=ui.LOW),
                             increasing=dict(marker_color=ui.HIGH), text=[f"{v:+.1%}" for v in phi.values[::-1]]))
fig.update_layout(title=f"SHAP waterfall for {pid}: from baseline {base[0]:.1%} to {pred:.1%}", height=420,
                  xaxis_title="predicted failure probability", xaxis_tickformat=".0%")
st.plotly_chart(fig, width="stretch")
st.caption(f"{ex.kind}. Red raises the risk, green lowers it; the contributions add up exactly to the prediction minus "
           "the baseline. The one-hot product-type columns are shown together as one feature.")
