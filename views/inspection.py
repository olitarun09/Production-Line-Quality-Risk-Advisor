"""Module 6 - Inspection Prioritization: capacity K, ranked observations, top-K and Precision@K."""
import plotly.graph_objects as go
import streamlit as st

from src import ui

from src.data import SENSORS, TARGET, TYPE
from src.ranking import precision_at_k, precision_at_k_curve, rank_by_risk, risk_band
from src.state import get_result

result = get_result()
n = result.n_test
ui.header("Inspection Prioritization", kicker="Inspection queue", lead=(f"If your team can inspect only K observations, inspect these. The {n:,} held-out test observations are ranked "
           "from highest to lowest predicted risk; their real outcomes are known, so Precision@K shows how good the choice was."))

c1, c2 = st.columns(2)
# The widget owns its own session key; "k" keeps the last value for the Reports page after the widget is gone.
if "k_input" not in st.session_state:
    st.session_state.k_input = min(st.session_state.get("k", 25), n)
k = c1.number_input("Inspection capacity K", min_value=1, max_value=n, step=1, key="k_input",
                    help=f"A whole number from 1 to {n:,}. Precision@K = actual failures among the top K ÷ K.")
st.session_state.k = int(k)
model = c2.selectbox("Ranking model", list(result.pipelines), index=list(result.pipelines).index(result.best),
                     format_func=lambda m: f"{m} (selected)" if m == result.best else m)

y = result.notes["y_test"]
scores = result.scores[model]
at = precision_at_k(y, scores, k)
total = int(y.sum())
m1, m2, m3, m4 = st.columns(4)
m1.metric(f"Precision@{at['k']}", f"{at['precision']:.0%}", help=f"{at['hits']} of {at['k']} selected were real failures")
m2.metric(f"Recall@{at['k']}", f"{at['recall']:.0%}", help=f"of all {total} test failures")
m3.metric("Lift over random", f"{at['precision'] / y.mean():.1f}×", help=f"random inspection hits {y.mean():.1%}")
order = rank_by_risk(scores)
m4.metric(f"Lowest score in top {at['k']}", f"{scores[order[at['k'] - 1]]:.1%}")

left, right = st.columns([3, 2])
with left:
    st.subheader(f"Top {at['k']} observations to inspect")
    top = result.test.iloc[order[:at["k"]]][["id", TYPE] + SENSORS + [TARGET]].copy()
    top.insert(0, "Rank", range(1, len(top) + 1))
    top["Predicted risk"] = [f"{s:.1%}" for s in scores[order[:at["k"]]]]
    top["Band"] = [risk_band(s) for s in scores[order[:at["k"]]]]
    top[TARGET] = top[TARGET].map({1: "Failure", 0: "No failure"})
    top = top.rename(columns={"id": "Product ID", TARGET: "Actual"})
    st.dataframe(top, hide_index=True, width="stretch", height=420)
    st.session_state.top_ids = list(top["Product ID"])
with right:
    curve = precision_at_k_curve(y, scores, 200)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(range(1, len(curve) + 1)), y=curve, name=f"{model} Precision@K", line=dict(color=ui.ACCENT, width=3)))
    fig.add_hline(y=y.mean(), line_dash="dot", line_color=ui.MUTED, annotation_text="random inspection")
    fig.add_vline(x=at["k"], line_dash="dot", line_color=ui.TEXT_2)
    fig.update_layout(title="Precision@K for K = 1 to 200", xaxis_title="K (observations inspected)", yaxis_title="Precision@K",
                      yaxis_range=[0, 1.05], height=420, showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"The test set holds {total} failures, so Precision@K must fall once K passes {total}.")
