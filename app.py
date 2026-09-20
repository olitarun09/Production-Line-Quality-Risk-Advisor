"""Production Line Quality Risk Advisor - Streamlit entry point.

Run with:  streamlit run app.py
"""
import streamlit as st

from src import ui

st.set_page_config(page_title="PLQRA - Production Line Quality Risk Advisor", page_icon=":material/donut_large:",
                   layout="wide")
ui.setup()

PAGES = [
    st.Page("views/home.py", title="Overview", icon=":material/home:", default=True),
    st.Page("views/dataset.py", title="Dataset Explorer", icon=":material/table_view:"),
    st.Page("views/statistics.py", title="Statistical Analysis", icon=":material/query_stats:"),
    st.Page("views/models.py", title="Model Training & Comparison", icon=":material/model_training:"),
    st.Page("views/prediction.py", title="Risk Prediction", icon=":material/speed:"),
    st.Page("views/inspection.py", title="Inspection Prioritization", icon=":material/fact_check:"),
    st.Page("views/explainability.py", title="Explainability", icon=":material/account_tree:"),
    st.Page("views/reports.py", title="Reports", icon=":material/download:"),
]

page = st.navigation(PAGES)
with st.sidebar:
    st.markdown("**PLQRA**  \nProduction Line Quality Risk Advisor")
    st.caption("Decision support, not machine control. Final inspection decisions stay with the quality engineer.")
page.run()
