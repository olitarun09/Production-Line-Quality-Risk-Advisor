"""Data layer: loading, validation, feature engineering and leakage-safe preprocessing (PRD 8.3, FR-01 to FR-03)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "ai4i2020.csv"
RANDOM_STATE = 42

ID_COLUMNS = ["UDI", "Product ID"]
TYPE = "Type"
TARGET = "Machine failure"
# Failure-mode flags describe the outcome itself, so they are never model inputs (target leakage, PRD 8.2).
LEAKAGE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
SENSORS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
# Plausible physical ranges; values outside them are rejected as invalid rows.
LIMITS = {
    "Air temperature [K]": (250, 350),
    "Process temperature [K]": (250, 360),
    "Rotational speed [rpm]": (0, 5000),
    "Torque [Nm]": (0, 150),
    "Tool wear [min]": (0, 400),
}
TYPES = ["L", "M", "H"]
# Engineered features follow the physics of the documented failure modes (heat dissipation, power, overstrain).
ENGINEERED = ["Temp difference [K]", "Power [W]", "Wear x torque [min*Nm]"]
NUMERIC_FEATURES = SENSORS + ENGINEERED
MODEL_FEATURES = [TYPE] + NUMERIC_FEATURES


@dataclass
class LoadResult:
    ok: bool
    df: pd.DataFrame | None = None
    errors: list[str] = field(default_factory=list)
    report: dict = field(default_factory=dict)


def load_dataset(source=DATA_PATH, require_target: bool = True, max_rows: int = 50_000) -> LoadResult:
    """Read a CSV file or buffer, validate every row and return clean data plus a quality report."""
    try:
        raw = pd.read_csv(source)
    except Exception as exc:  # unreadable or not CSV
        return LoadResult(False, errors=[f"The file could not be read as CSV ({exc.__class__.__name__})."])
    raw.columns = [str(c).strip().lstrip("﻿") for c in raw.columns]
    if raw.empty:
        return LoadResult(False, errors=["The file has a header but no data rows."])
    needed = [TYPE] + SENSORS + ([TARGET] if require_target else [])
    missing_cols = [c for c in needed if c not in raw.columns]
    if missing_cols:
        return LoadResult(False, errors=[f"Missing required column(s): {', '.join(missing_cols)}."])
    if len(raw) > max_rows:
        return LoadResult(False, errors=[f"The file has {len(raw):,} rows; the limit is {max_rows:,}."])

    df = raw.copy()
    id_col = next((c for c in ["Product ID", "UDI"] if c in df.columns), None)
    df["id"] = df[id_col].astype(str) if id_col else [f"row-{i + 1}" for i in range(len(df))]
    df[TYPE] = df[TYPE].astype("string").str.strip().str.upper()
    problems: list[str] = []
    bad = pd.Series(False, index=df.index)

    type_bad = df[TYPE].notna() & ~df[TYPE].isin(TYPES)
    for i in df.index[type_bad][:5]:
        problems.append(f"Row {i + 2}: Type \"{df.at[i, TYPE]}\" is not L, M or H.")
    bad |= type_bad
    for col in SENSORS:
        values = pd.to_numeric(df[col], errors="coerce")
        not_number = df[col].notna() & values.isna()
        lo, hi = LIMITS[col]
        out_of_range = values.notna() & ((values < lo) | (values > hi))
        for i in df.index[not_number][:3]:
            problems.append(f"Row {i + 2}: {col} \"{df.at[i, col]}\" is not a number.")
        for i in df.index[out_of_range][:3]:
            problems.append(f"Row {i + 2}: {col} {values[i]} is outside {lo}-{hi}.")
        bad |= not_number | out_of_range
        df[col] = values
    if TARGET in df.columns:
        target = pd.to_numeric(df[TARGET], errors="coerce")
        target_bad = target.notna() & ~target.isin([0, 1])
        bad |= target_bad
        if require_target:
            bad |= target.isna()
        df[TARGET] = target

    missing = {c: int(df.loc[~bad, c].isna().sum()) for c in [TYPE] + SENSORS}
    clean = df.loc[~bad].reset_index(drop=True)
    if clean.empty:
        return LoadResult(False, errors=["No valid rows were found."] + problems[:5])
    if TARGET in clean.columns and clean[TARGET].notna().all():
        clean[TARGET] = clean[TARGET].astype(int)
    key_cols = [TYPE] + SENSORS + ([TARGET] if TARGET in clean.columns else [])
    report = {
        "rows": int(len(raw)),
        "valid": int(len(clean)),
        "invalid": int(bad.sum()),
        "invalid_samples": problems[:5],
        "missing": missing,
        "duplicates": int(clean.duplicated(subset=key_cols).sum()),
        "has_target": TARGET in clean.columns,
        "leakage_excluded": [c for c in LEAKAGE_COLUMNS if c in raw.columns],
        "columns": list(raw.columns),
    }
    return LoadResult(True, df=clean, report=report)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds the engineered features; used identically for training and scoring."""
    out = df.copy()
    out["Temp difference [K]"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out["Power [W]"] = out["Torque [Nm]"] * out["Rotational speed [rpm]"] * 2 * np.pi / 60
    out["Wear x torque [min*Nm]"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    return out


def model_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Only the allowed predictors, never identifiers, the target or failure-mode flags."""
    return add_features(df)[MODEL_FEATURES]


def make_preprocessor() -> ColumnTransformer:
    """Imputation, scaling and one-hot encoding. Inside a Pipeline it is fitted on training folds only."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(categories=[TYPES], handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", numeric, NUMERIC_FEATURES), ("cat", categorical, [TYPE])])


def split(df: pd.DataFrame, test_size: float = 0.2, seed: int = RANDOM_STATE):
    """Stratified train/test split, so both parts keep the same failure rate."""
    return train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=seed)
