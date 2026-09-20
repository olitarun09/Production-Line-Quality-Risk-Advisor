"""Module 8 - Reports: model results and inspection-priority results as downloads (FR-15)."""
import datetime as dt
import json

import pandas as pd
import streamlit as st

from src import ui

from src.data import SENSORS, TARGET, TYPE
from src.explain import permutation_table
from src.ranking import precision_at_k, rank_by_risk, risk_band
from src.state import get_dataset, get_result

ds = get_dataset()
result = get_result()
k = st.session_state.get("k", 25)
stamp = dt.date.today().isoformat()
scores = result.scores[result.best]
order = rank_by_risk(scores)
at = precision_at_k(result.notes["y_test"], scores, k)

ui.header("Reports", "Download the results as CSV files, or the run summary as JSON.", kicker="Evidence")


def ranking(rows):
    out = result.test.iloc[rows][["id", TYPE] + SENSORS + [TARGET]].rename(columns={"id": "Product ID", TARGET: "Actual failure"})
    out.insert(0, "Rank", range(1, len(out) + 1))
    out["Failure probability"] = scores[rows].round(4)
    out["Risk band"] = [risk_band(s) for s in scores[rows]]
    return out


summary = {
    "dataset": ds["source"], "rows": int(len(ds["df"])), "failure_rate": round(result.prevalence, 4),
    "split": {"train": result.n_train, "test": result.n_test, "folds": 5},
    "excluded_columns": ds["report"]["leakage_excluded"], "selected_model": result.best,
    "test_metrics": {k_: round(float(v), 4) for k_, v in result.metrics.loc[result.best].drop("Notes").items()},
    "inspection": {"K": at["k"], "hits": at["hits"], "precision_at_k": round(at["precision"], 4)},
}
files = [
    ("Model comparison", "Cross-validated and test-set metrics for all five models.", f"model-comparison-{stamp}.csv",
     lambda: result.metrics.round(4).to_csv()),
    (f"Inspection list (top {at['k']})", "The K highest-risk test observations from the Inspection page.",
     f"inspection-top-{at['k']}-{stamp}.csv", lambda: ranking(order[:at["k"]]).to_csv(index=False)),
    ("Full risk ranking", f"All {result.n_test:,} test observations ranked by predicted risk.", f"risk-ranking-all-{stamp}.csv",
     lambda: ranking(order).to_csv(index=False)),
    ("Feature importance", "Permutation importance of the selected model.", f"feature-importance-{stamp}.csv",
     lambda: permutation_table(result).round(5).to_csv(index=False)),
    ("Run summary", "Dataset, split, selected model, test metrics and Precision@K.", f"summary-{stamp}.json",
     lambda: json.dumps(summary, indent=2)),
]
cols = st.columns(len(files))
for col, (title, text, name, make) in zip(cols, files):
    with col.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(text)
        st.download_button("Download", make(), file_name=name, key=name, width="stretch",
                           mime="application/json" if name.endswith(".json") else "text/csv")

st.subheader("Summary")
best = result.metrics.loc[result.best]
st.table(pd.DataFrame({"Item": ["Dataset", "Split", "Excluded columns", "Selected model", "Test performance", "Inspection", "Note"],
    "Value": [f"{ds['source']} · {len(ds['df']):,} rows · failure rate {result.prevalence:.2%}",
              f"Stratified 80/20: {result.n_train:,} training, {result.n_test:,} test · 5-fold cross-validation",
              f"{', '.join(ds['report']['leakage_excluded']) or 'none'} (target leakage) and identifiers",
              f"{result.best}: CV average precision {best['CV AP']:.3f} ± {best['CV AP sd']:.3f}",
              f"AP {best['AP']:.3f}, ROC AUC {best['ROC AUC']:.3f}, precision {best['Precision']:.3f}, recall {best['Recall']:.3f}, F1 {best['F1']:.3f}",
              f"K = {at['k']}: {at['hits']} real failures in the top {at['k']} (Precision@K {at['precision']:.0%}) vs random {result.prevalence:.1%}",
              "Synthetic dataset; decision support only. Final inspection decisions remain with the quality engineer."]}).set_index("Item"))
