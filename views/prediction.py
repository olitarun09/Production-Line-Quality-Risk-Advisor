"""Module 5 - Risk Prediction. The mid-semester interactive demo, now driven by the trained model:
change the line conditions with sliders and watch the risk, the queue position and the decision change."""
import numpy as np
import pandas as pd
import streamlit as st

from src import ui
from src.data import SENSORS, TYPE, add_features, load_dataset, model_inputs
from src.explain import ShapExplainer
from src.models import predict_proba
from src.ranking import RISK_BANDS, rank_by_risk, risk_band
from src.state import get_dataset, get_result

result = get_result()
best = result.pipelines[result.best]
test_scores = result.scores[result.best]
n_test = result.n_test

# Sliders cover the operating range observed in the AI4I data, so every input is a plausible reading.
RANGES = {"Air temperature [K]": (295.0, 305.0, 0.1), "Process temperature [K]": (305.0, 314.0, 0.1),
          "Rotational speed [rpm]": (1150, 2900, 10), "Torque [Nm]": (3.0, 77.0, 0.5), "Tool wear [min]": (0, 255, 1)}
PRESETS = {
    "lower": {"Type": "M", "Air temperature [K]": 298.5, "Process temperature [K]": 309.0, "Rotational speed [rpm]": 1550,
              "Torque [Nm]": 38.0, "Tool wear [min]": 40},
    "higher": {"Type": "L", "Air temperature [K]": 300.1, "Process temperature [K]": 310.1, "Rotational speed [rpm]": 1380,
               "Torque [Nm]": 58.0, "Tool wear [min]": 210},
}


def load(preset):
    for key, value in PRESETS[preset].items():
        st.session_state[f"sim_{key}"] = value


if "sim_Type" not in st.session_state:
    load("higher")

ui.header("Risk Prediction", f"Change the line conditions and watch the decision change. Scores come from the selected "
          f"{result.best}, the same model that ranks the inspection queue.", kicker="Risk simulator")

left, right = st.columns([5, 7], gap="large")
with left:
    with st.container(border=True):
        st.markdown("**Operating conditions**")
        typ = st.segmented_control("Product type", ["L", "M", "H"], key="sim_Type", width="stretch",
                                   help="L = low, M = medium, H = high quality variant")
        inputs = {TYPE: typ or "L"}
        for col in SENSORS:
            lo, hi, step = RANGES[col]
            inputs[col] = st.slider(col, min_value=lo, max_value=hi, step=step, key=f"sim_{col}")
        if "sim_k" not in st.session_state:
            st.session_state.sim_k = min(st.session_state.get("k", 25), 200)
        k = st.slider("Inspection capacity K", 1, 200, key="sim_k")
        st.session_state.k = k
        p1, p2 = st.columns(2)
        p1.button("Lower-risk state", on_click=load, args=("lower",), width="stretch")
        p2.button("Higher-risk state", on_click=load, args=("higher",), width="stretch")

row = pd.DataFrame([inputs])
p = float(predict_proba(best, row)[0])
band = risk_band(p)
rank = int((test_scores > p).sum()) + 1
inside = rank <= k


@st.cache_resource(show_spinner=False)
def _explainer(_result, key):
    return ShapExplainer(_result)


values, _ = _explainer(result, get_dataset()["hash"]).explain(model_inputs(row))
phi = values.iloc[0].sort_values(ascending=False)
factor = phi.index[0] if phi.iloc[0] > 0 else "none (all factors lower the risk)"

with right:
    with st.container(border=True):
        st.markdown("**Quality engineer decision view**")
        text = next(t for name, _, t in RISK_BANDS if name == band)
        st.markdown(ui.gauge(p, f"{band} risk", text, size=168), unsafe_allow_html=True)
        decision = (f"Inspect: this observation would rank #{rank:,} of {n_test:,} in the current queue, inside K = {k}"
                    if inside else f"No inspection needed now: it would rank #{rank:,} of {n_test:,}, outside K = {k}")
        st.markdown(f'<p class="qa-lead" style="margin:16px 0 4px;font-size:15px;color:{ui.TEXT}">{decision}</p>',
                    unsafe_allow_html=True)
        eng = add_features(row).iloc[0]
        st.markdown(ui.rows([("Top contributing factor (SHAP)", factor),
                             ("Temperature difference", f"{eng['Temp difference [K]']:.1f} K"),
                             ("Power (torque × angular speed)", f"{eng['Power [W]']:,.0f} W"),
                             ("Tool wear × torque", f"{eng['Wear x torque [min*Nm]']:,.0f} min·Nm")]), unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("**All five models**")
        probs = {name: float(predict_proba(pp, row)[0]) for name, pp in result.pipelines.items()}
        st.markdown(ui.rows([(f"{name}{' (selected)' if name == result.best else ''}", f"{v:.1%}") for name, v in probs.items()]),
                    unsafe_allow_html=True)
        st.caption("Bands: High ≥ 50%, Medium ≥ 15%, Low < 15%. The base failure rate is 3.4%.")

st.divider()
st.subheader("Batch scoring")
st.caption("Upload new observations with Type and the five measurements; Machine failure is not needed. Every row is validated.")
file = st.file_uploader("CSV of new observations", type=["csv"], key="batch_upload")
if file is not None:
    res = load_dataset(file, require_target=False, max_rows=20_000)
    if not res.ok:
        for e in res.errors:
            st.error(e)
    else:
        if res.report["invalid"]:
            st.warning(f"{res.report['invalid']} invalid row(s) were skipped: " + "; ".join(res.report["invalid_samples"][:3]))
        scores = predict_proba(best, res.df)
        order = rank_by_risk(scores)
        out = res.df.iloc[order][["id", TYPE] + SENSORS].rename(columns={"id": "Product ID"}).copy()
        out.insert(0, "Rank", range(1, len(out) + 1))
        out["Failure probability"] = [f"{s:.1%}" for s in scores[order]]
        out["Risk band"] = [risk_band(s) for s in scores[order]]
        st.dataframe(out, hide_index=True, width="stretch", height=300)
        st.download_button("Download scores (CSV)", out.to_csv(index=False), file_name=f"risk-scores-{file.name}", mime="text/csv")
