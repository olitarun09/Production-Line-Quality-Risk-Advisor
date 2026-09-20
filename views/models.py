"""Module 4 - Model Training and Comparison: metrics, comparison chart, PR curves, confusion matrices."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import ui

from src.state import get_result

ui.header("Model Training & Comparison", kicker="Model layer")
if st.button("Retrain all models", help="Clears the saved models and trains again (about 1 to 2 minutes)."):
    get_result(retrain=True)
    st.rerun()
result = get_result()
m = result.metrics

st.caption(f"Five classifiers trained on {result.n_train:,} observations with stratified 5-fold cross-validation and "
           f"tested once on {result.n_test:,} held-out observations. The model is selected by cross-validated average "
           "precision, so the test set is never used for selection.")
st.markdown(ui.rows([("Selected model", result.best),
                     ("Cross-validated average precision", f"{m.loc[result.best, 'CV AP']:.3f} ± {m.loc[result.best, 'CV AP sd']:.3f}"),
                     ("Test average precision / ROC AUC", f"{m.loc[result.best, 'AP']:.3f} / {m.loc[result.best, 'ROC AUC']:.3f}")]),
            unsafe_allow_html=True)

show = m.drop(columns=["Notes"]).copy()
st.dataframe(show.style.format({c: "{:.3f}" for c in show.columns if c not in ("Fit seconds",)} | {"Fit seconds": "{:.2f}",
             "Accuracy": "{:.1%}", "P@25": "{:.0%}"}).highlight_max(subset=["CV AP", "AP", "F1"], color="#1d3a42"),
             width="stretch")
st.caption("Test metrics use a 0.5 threshold. A model that always predicts \"no failure\" would reach "
           f"{1 - result.prevalence:.1%} accuracy and find nothing, so precision, recall, F1 and average precision matter more.")
with st.expander("Model settings"):
    st.dataframe(m[["Notes"]], width="stretch")

a, b = st.columns(2)
with a:
    long = m[["AP", "F1", "Recall"]].reset_index().melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig = px.bar(long, y="Model", x="Score", color="Metric", barmode="group", orientation="h",
                 title="Model comparison (test set)", color_discrete_sequence=[ui.ACCENT, ui.NEUTRALS[0], ui.NEUTRALS[2]])
    fig.update_layout(height=400, xaxis_range=[0, 1], yaxis_title="", yaxis_autorange="reversed")
    st.plotly_chart(fig, width="stretch")
with b:
    fig = go.Figure()
    for name, (rec, prec) in result.pr_curves.items():
        lead = name == result.best
        fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=f"{name} (AP {m.loc[name, 'AP']:.2f})",
                                 line=dict(width=3 if lead else 1.25, shape="hv",
                                           color=ui.ACCENT if lead else ui.NEUTRALS[list(result.pr_curves).index(name) % 4])))
    fig.add_hline(y=result.prevalence, line_dash="dot", line_color=ui.MUTED, annotation_text="no-skill baseline")
    fig.update_layout(title="Precision-recall curves (test set)", xaxis_title="Recall", yaxis_title="Precision",
                      height=400, yaxis_range=[0, 1.02])
    st.plotly_chart(fig, width="stretch")

st.subheader("Confusion matrices (test set, threshold 0.5)")
cols = st.columns(len(result.confusions))
for col, (name, cm) in zip(cols, result.confusions.items()):
    col.markdown(ui.confusion(cm, name), unsafe_allow_html=True)
st.caption("Correct predictions are neutral; false alarms and missed failures are shown in red.")
