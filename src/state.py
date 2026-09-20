"""Shared dashboard state: the active dataset and the trained models (cached in memory and on disk)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from .data import DATA_PATH, load_dataset
from .models import train_all

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_SOURCE = "AI4I 2020 Predictive Maintenance Dataset (UCI)"


def _hash(df: pd.DataFrame) -> str:
    return hashlib.sha1(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:12]


@st.cache_data(show_spinner="Loading the AI4I 2020 dataset…")
def _default_dataset():
    res = load_dataset(DATA_PATH)
    return res.df, res.report


def get_dataset() -> dict:
    """The uploaded labelled dataset if there is one, otherwise AI4I 2020."""
    if "dataset" not in st.session_state:
        df, report = _default_dataset()
        st.session_state.dataset = {"df": df, "report": report, "source": DEFAULT_SOURCE, "hash": _hash(df)}
    return st.session_state.dataset


def set_dataset(df: pd.DataFrame, report: dict, source: str) -> None:
    st.session_state.dataset = {"df": df, "report": report, "source": source, "hash": _hash(df)}
    st.session_state.pop("selected_id", None)


@st.cache_resource
def _store() -> dict:
    return {}


def get_result(retrain: bool = False):
    """Trained models for the active dataset: memory cache, then disk cache, otherwise train now."""
    ds = get_dataset()
    key = ds["hash"]
    store = _store()
    path = MODEL_DIR / f"{key}.joblib"
    if retrain:
        store.pop(key, None)
        path.unlink(missing_ok=True)
    if key in store:
        return store[key]
    if path.exists():
        result = joblib.load(path)
    else:
        with st.status("Training five models with 5-fold cross-validation…", expanded=True) as status:
            bar = st.progress(0.0)

            def progress(name, i, n):
                status.update(label=f"Training {name} ({i + 1} of {n})…")
                bar.progress(i / n)

            result = train_all(ds["df"], progress=progress)
            bar.progress(1.0)
            status.update(label=f"Training complete in {result.seconds:.0f} s", state="complete", expanded=False)
        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(result, path)
    store[key] = result
    return result
