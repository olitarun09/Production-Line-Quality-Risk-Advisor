"""Module 2 - Dataset Explorer: records, column information, summary statistics, missing values, duplicates."""
import streamlit as st

from src import ui

from src.data import ENGINEERED, ID_COLUMNS, LEAKAGE_COLUMNS, SENSORS, TARGET, TYPE, load_dataset
from src.state import get_dataset, set_dataset
from src.stats_analysis import summary_table

ds = get_dataset()
df, report = ds["df"], ds["report"]
ui.header("Dataset Explorer", f"{ds['source']}. Check data quality before trusting any model built on it.", kicker="Production data")

c = st.columns(5)
c[0].metric("Rows in file", f"{report['rows']:,}")
c[1].metric("Valid rows used", f"{report['valid']:,}")
c[2].metric("Invalid rows rejected", f"{report['invalid']:,}")
c[3].metric("Missing values (imputed)", f"{sum(report['missing'].values()):,}")
c[4].metric("Duplicate records", f"{report['duplicates']:,}")

left, right = st.columns([3, 2])
with left:
    st.subheader("Columns")

    def role(col):
        if col in ID_COLUMNS:
            return "Identifier", "Not used by the model"
        if col == TARGET:
            return "Target", "What the model predicts (0 or 1)"
        if col in LEAKAGE_COLUMNS:
            return "Excluded", "Failure-mode flag: reveals the outcome (target leakage)"
        if col == TYPE:
            return "Feature", "Categorical L / M / H, one-hot encoded"
        return "Feature", "Numeric: median imputation, standard scaling"

    st.dataframe([{"Column": c_, "Role": role(c_)[0], "Handling": role(c_)[1]} for c_ in report["columns"]],
                 hide_index=True, width="stretch")
    st.caption("Engineered features added for the models: " + ", ".join(ENGINEERED) + ".")
with right:
    st.subheader("Use your own labelled data")
    st.write("Upload a CSV with the AI4I column names (Type, the five measurements and Machine failure). Invalid rows "
             "are rejected with a reason, missing values are imputed inside the model pipeline, and all models are retrained.")
    file = st.file_uploader("Labelled CSV file", type=["csv"], key="train_upload")
    if file is not None and st.session_state.get("loaded_upload") != file.file_id:
        res = load_dataset(file)
        if res.ok:
            set_dataset(res.df, res.report, f"Uploaded file: {file.name}")
            st.session_state.loaded_upload = file.file_id
            st.success(f"Loaded {res.report['valid']:,} valid rows. The models will retrain on the next page that needs them.")
            st.rerun()
        else:
            for e in res.errors:
                st.error(e)
    if report["invalid_samples"]:
        st.warning("Rejected rows (first few):\n\n" + "\n".join(f"- {s}" for s in report["invalid_samples"]))
    if ds["source"].startswith("Uploaded") and st.button("Back to the AI4I 2020 dataset"):
        st.session_state.pop("dataset", None)
        st.session_state.pop("loaded_upload", None)
        st.rerun()

st.subheader("Summary statistics")
st.dataframe(summary_table(df).drop(columns=["ci_low", "ci_high"]).style.format("{:,.2f}"), width="stretch")
st.caption("Missing values per column: " + ", ".join(f"{k}: {v}" for k, v in report["missing"].items()))

st.subheader("Records")
f1, f2, f3 = st.columns(3)
type_f = f1.multiselect("Type", ["L", "M", "H"], default=["L", "M", "H"])
fail_f = f2.selectbox("Machine failure", ["All", "Failures only", "No failure"])
query = f3.text_input("Product ID contains", placeholder="e.g. L47181")
view = df[df[TYPE].isin(type_f)]
if fail_f != "All":
    view = view[view[TARGET] == (1 if fail_f == "Failures only" else 0)]
if query.strip():
    view = view[view["id"].str.contains(query.strip(), case=False, regex=False)]
st.caption(f"{len(view):,} records")
st.dataframe(view[["id", TYPE] + SENSORS + [TARGET]].rename(columns={"id": "Product ID"}), hide_index=True,
             width="stretch", height=360)
