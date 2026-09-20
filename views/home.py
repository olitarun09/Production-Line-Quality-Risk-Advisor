"""Module 1 - Overview. Carries forward the mid-semester landing page: hero with the inspection command center,
the problem, the four jobs, the architecture and the decision-layer comparison - now driven by the real model."""
import streamlit as st

from src import ui
from src.data import TARGET, TYPES
from src.explain import ShapExplainer
from src.ranking import precision_at_k, rank_by_risk
from src.state import get_dataset, get_result
from src.stats_analysis import wilson_interval

ds = get_dataset()
df = ds["df"]
result = get_result()
y = result.notes["y_test"]
scores = result.scores[result.best]
k = st.session_state.get("k", 25)
at = precision_at_k(y, scores, k)
top = int(rank_by_risk(scores)[0])


@st.cache_resource(show_spinner=False)
def _top_factor(_result, key, idx):
    values, _ = ShapExplainer(_result).explain(_result.notes["X_test"].iloc[[idx]])
    return values.iloc[0].idxmax()


factor = _top_factor(result, ds["hash"], top)

# ---- hero: headline on the left, the command center on the right ----
left, right = st.columns([11, 9], gap="large", vertical_alignment="top")
with left:
    st.markdown('<p class="qa-kicker" style="margin-top:24px">Industrial decision support</p>'
                '<div class="qa-hero">Don’t inspect everything.<br>Inspect smarter</div>', unsafe_allow_html=True)
    st.markdown('<p class="qa-lead">Production Line Quality Risk Advisor turns production conditions into risk, explanation '
                "and inspection priority, so a quality team with room for K inspections looks at the right observations first.</p>",
                unsafe_allow_html=True)
    b1, b2, _ = st.columns([1.3, 1.3, 0.4])
    if b1.button("Prioritize inspections", type="primary", width="stretch"):
        st.switch_page("views/inspection.py")
    if b2.button("Try the risk simulator", width="stretch"):
        st.switch_page("views/prediction.py")
    st.markdown(ui.stats([(f"{len(df):,}", "production observations"),
                          (f"{at['precision']:.0%}", f"Precision@{at['k']} on test data"),
                          (f"{len(result.pipelines)}", "models compared")]), unsafe_allow_html=True)
with right:
    with st.container(border=True):
        st.markdown("**Inspection command center**")
        st.caption(f"{result.best} on {result.n_test:,} held-out observations")
        st.markdown(ui.gauge(float(scores[top]), "Highest-risk observation",
                             f"{result.test.loc[top, 'id']} · type {result.test.loc[top, 'Type']} · "
                             f"actual outcome: {'failure' if y[top] else 'no failure'}", size=148), unsafe_allow_html=True)
        st.markdown(ui.rows([("Top contributing factor (SHAP)", factor),
                             ("Inspection capacity", f"K = {at['k']}"),
                             (f"Real failures in the top {at['k']}", f"{at['hits']} of {at['k']}"),
                             ("Random inspection would find", f"{at['k'] * y.mean():.1f}")]), unsafe_allow_html=True)
        st.markdown(f'<p class="qa-lead" style="margin:16px 0 0;font-size:14px">Recommendation: inspect the {at["k"]} '
                    "highest-risk observations first.</p>", unsafe_allow_html=True)

st.divider()

# ---- the problem ----
st.markdown('<p class="qa-kicker">The problem</p>', unsafe_allow_html=True)
st.subheader("A production line generates more observations than a quality team can inspect")
fails = int(df[TARGET].sum())
lo, hi = wilson_interval(fails, len(df))
c = st.columns(3)
c[0].markdown(ui.card("Too many observations", "Product type, air and process temperature, speed, torque and tool wear form a "
                      f"six-dimensional operating picture for every one of the {len(df):,} observations.", "tall"), unsafe_allow_html=True)
c[1].markdown(ui.card("Limited inspection capacity", "A quality engineer cannot treat every observation as equally urgent when "
                      "only K of them can be investigated in a shift.", "tall"), unsafe_allow_html=True)
c[2].markdown(ui.card("Failures are rare", f"Only {fails / len(df):.2%} of observations failed (95% CI {lo:.2%} to {hi:.2%}), so "
                      "a failure / no-failure label alone does not say what to inspect first.", "tall"), unsafe_allow_html=True)

# ---- the solution ----
st.markdown('<p class="qa-kicker" style="margin-top:40px">The solution</p>', unsafe_allow_html=True)
st.subheader("One workflow, four jobs")
jobs = [("Assess", "Risk assessment", "Score each observation with the selected model.", "views/prediction.py"),
        ("Prioritize", "Inspection queue", "Use K to focus limited capacity on the highest-risk observations.", "views/inspection.py"),
        ("Explain", "Model reasoning", "Show contributing factors with permutation importance and SHAP.", "views/explainability.py"),
        ("Explore", "Interactive analytics", "Connect risk with operating conditions and failure patterns.", "views/statistics.py")]
cols = st.columns(4)
for col, (verb, title, text, page) in zip(cols, jobs):
    with col:
        st.markdown(ui.card(title, f'<span class="qa-num" style="color:{ui.MUTED}">{verb}</span><br>{text}', "mid"),
                    unsafe_allow_html=True)
        st.page_link(page, label="Open", icon=":material/arrow_forward:")

# ---- architecture ----
st.markdown('<p class="qa-kicker" style="margin-top:40px">Architecture</p>', unsafe_allow_html=True)
a, b = st.columns([3, 2], gap="large")
with a:
    st.subheader("From raw observations to an inspection decision")
    steps = [("Production data", f"AI4I 2020 · {len(df):,} observations · types {' / '.join(TYPES)}"),
             ("Preprocess and statistics", "Validation, missing values, outliers, distributions, correlation, hypothesis tests"),
             ("Feature preparation", "Three engineered features; failure-mode columns excluded to prevent leakage"),
             ("Model layer", "Logistic regression, decision tree, random forest, AdaBoost, SVM"),
             ("Evaluate and prioritize", "5-fold cross-validation, Precision@K, confusion matrix, precision-recall"),
             ("Dashboard and decision", "Risk, explanation, inspection queue and reports")]
    st.markdown("".join(f'<div class="qa-step"><span class="n">{i:02d}</span><div><b>{t}</b><span>{d}</span></div></div>'
                        for i, (t, d) in enumerate(steps, 1)), unsafe_allow_html=True)
with b:
    st.subheader("Where it runs")
    st.markdown(ui.rows([("Training", "offline, cached with joblib"), ("Scoring", "in the dashboard"),
                         ("Decision", "the quality engineer"), ("Split", f"{result.n_train:,} train / {result.n_test:,} test"),
                         ("Selection", "cross-validated average precision")]), unsafe_allow_html=True)
    st.caption("The AI4I 2020 data is synthetic and meant for research and teaching. A high score is a reason to inspect, "
               "not proof of a failure.")

# ---- the decision layer ----
st.markdown('<p class="qa-kicker" style="margin-top:40px">Why it is different</p>', unsafe_allow_html=True)
st.subheader("The difference is the decision layer")
pairs = [("Predict failure or no failure", "Assess risk and build an inspection queue"),
         ("Optimize generic model accuracy", "Evaluate with Precision@K when K is limited"),
         ("The model is the endpoint", "The model feeds a quality-engineering workflow"),
         ("Prediction without context", "Risk, contributing factors and operating-condition patterns")]
st.markdown('<table class="qa-table"><tr><th>Prediction-only mindset</th><th>PLQRA decision-support mindset</th></tr>'
            + "".join(f"<tr><td>{p}</td><td>{q}</td></tr>" for p, q in pairs) + "</table>", unsafe_allow_html=True)
