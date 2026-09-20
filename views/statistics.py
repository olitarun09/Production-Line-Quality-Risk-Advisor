"""Module 3 - Statistical Analysis: distributions, box plots, correlation, outliers and hypothesis tests."""
import plotly.express as px
import streamlit as st

from src import ui

from src.data import NUMERIC_FEATURES, TARGET, add_features
from src.state import get_dataset
from src.stats_analysis import chi_square_type, correlation, type_failure_table, welch_tests, wilson_interval

COLORS = ui.OUTCOME_COLORS
df = add_features(get_dataset()["df"])
df["Outcome"] = df[TARGET].map({0: "No failure", 1: "Failure"})

ui.header("Statistical Analysis", "How the measurements differ between failures and normal operation, and which ones move together.", kicker="Interactive analytics")

n, k = len(df), int(df[TARGET].sum())
lo, hi = wilson_interval(k, n)
a, b = st.columns(2)
with a:
    counts = df["Outcome"].value_counts().reindex(["No failure", "Failure"]).reset_index()
    fig = px.bar(counts, x="Outcome", y="count", color="Outcome", color_discrete_map=COLORS, text="count",
                 title="Machine-failure distribution")
    fig.update_layout(showlegend=False, height=330)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Only {k / n:.2%} of observations failed (95% CI {lo:.2%} to {hi:.2%}), so accuracy alone is misleading.")
with b:
    tab = type_failure_table(df)
    chi = chi_square_type(df)
    long = tab.rename(columns={0: "No failure", 1: "Failure"}).reset_index().melt(id_vars="Type", var_name="Outcome",
                                                                                     value_name="Count")
    fig = px.bar(long, x="Type", y="Count", color="Outcome", color_discrete_map=COLORS, barmode="stack",
                 title="Product type and failure")
    fig.update_layout(height=330)
    st.plotly_chart(fig, width="stretch")
    rates = (tab[1] / tab.sum(axis=1)).map("{:.2%}".format)
    st.caption(f"Failure rate L {rates['L']}, M {rates['M']}, H {rates['H']}. Chi-square test of independence: "
               f"χ² = {chi['chi2']:.2f}, df = {chi['dof']}, p = {chi['p']:.4f}.")

st.subheader("Distributions by outcome")
c1, c2 = st.columns([1, 3])
feature = c1.selectbox("Variable", NUMERIC_FEATURES, index=NUMERIC_FEATURES.index("Torque [Nm]"))
log_y = c1.checkbox("Logarithmic count axis", value=True)
fig = px.histogram(df, x=feature, color="Outcome", color_discrete_map=COLORS, nbins=40, barmode="overlay",
                   opacity=0.75, log_y=log_y)
fig.update_layout(height=340, margin=dict(t=20))
c2.plotly_chart(fig, width="stretch")

st.subheader("Box plots")
long = df.melt(id_vars="Outcome", value_vars=NUMERIC_FEATURES[:5], var_name="Variable", value_name="Value")
fig = px.box(long, x="Outcome", y="Value", color="Outcome", color_discrete_map=COLORS, facet_col="Variable",
             facet_col_spacing=0.04)
fig.update_yaxes(matches=None, showticklabels=True)
fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
fig.update_layout(height=380, showlegend=False, margin=dict(t=40))
st.plotly_chart(fig, width="stretch")
st.caption("Box = Q1 to Q3, line = median, whiskers = 1.5 × IQR, points = outliers.")

st.subheader("Correlation and covariance")
kind = st.radio("Matrix", ["Correlation (Pearson r)", "Covariance"], horizontal=True)
m = correlation(df, "corr" if kind.startswith("Corr") else "cov")
fig = px.imshow(m, text_auto=".2f" if kind.startswith("Corr") else ".2g", color_continuous_scale=[[0, ui.ACCENT], [0.5, ui.RAISED], [1, ui.HIGH]],
                zmin=-1 if kind.startswith("Corr") else None, zmax=1 if kind.startswith("Corr") else None, aspect="auto")
fig.update_layout(height=520, margin=dict(t=20))
st.plotly_chart(fig, width="stretch")

st.subheader("Do failures differ? Welch two-sample t-tests")
t = welch_tests(df)
st.dataframe(t.style.format({"Mean (no failure)": "{:,.2f}", "Mean (failure)": "{:,.2f}", "Std (no failure)": "{:,.2f}",
                             "Std (failure)": "{:,.2f}", "t": "{:.2f}", "p-value": "{:.2e}"}),
             hide_index=True, width="stretch")
st.caption("H₀: the mean is the same for failures and non-failures. Welch's test does not assume equal variances, "
           "which suits the very unequal group sizes.")
