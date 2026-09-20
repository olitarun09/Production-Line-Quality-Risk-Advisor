"""Analytics layer: descriptive statistics and hypothesis tests (PRD section 13)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .data import NUMERIC_FEATURES, TARGET, TYPE, TYPES, add_features


def describe(values: pd.Series) -> dict:
    """Central tendency, spread, quartiles, IQR outliers and a 95% confidence interval for the mean."""
    v = pd.Series(values).dropna().astype(float)
    q1, q3 = v.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    sem = stats.sem(v)
    ci = stats.t.interval(0.95, len(v) - 1, loc=v.mean(), scale=sem)
    return {
        "count": int(v.size), "mean": v.mean(), "median": v.median(), "mode": v.mode().iloc[0],
        "variance": v.var(), "std": v.std(), "min": v.min(), "q1": q1, "q3": q3, "max": v.max(),
        "iqr": iqr, "outliers": int(((v < lo) | (v > hi)).sum()), "skewness": stats.skew(v),
        "ci_low": ci[0], "ci_high": ci[1],
    }


def summary_table(df: pd.DataFrame, columns=None) -> pd.DataFrame:
    cols = columns or NUMERIC_FEATURES
    data = add_features(df)
    return pd.DataFrame({c: describe(data[c]) for c in cols}).T


def correlation(df: pd.DataFrame, kind: str = "corr") -> pd.DataFrame:
    data = add_features(df)[NUMERIC_FEATURES + [TARGET]]
    return data.corr() if kind == "corr" else data.cov()


def welch_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Welch's two-sample t-test per variable: do failures differ from normal operation?"""
    data = add_features(df)
    rows = []
    for col in NUMERIC_FEATURES:
        fail = data.loc[data[TARGET] == 1, col]
        ok = data.loc[data[TARGET] == 0, col]
        t, p = stats.ttest_ind(fail, ok, equal_var=False)
        rows.append({"Variable": col, "Mean (no failure)": ok.mean(), "Mean (failure)": fail.mean(),
                     "Std (no failure)": ok.std(), "Std (failure)": fail.std(), "t": t, "p-value": p,
                     "Significant at 0.05": bool(p < 0.05)})
    return pd.DataFrame(rows)


def type_failure_table(df: pd.DataFrame) -> pd.DataFrame:
    return pd.crosstab(df[TYPE], df[TARGET]).reindex(TYPES).fillna(0).astype(int)


def chi_square_type(df: pd.DataFrame) -> dict:
    """Chi-square test of independence between product type and machine failure."""
    chi2, p, dof, _ = stats.chi2_contingency(type_failure_table(df), correction=False)
    return {"chi2": chi2, "p": p, "dof": dof}


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% confidence interval for a proportion such as the failure rate."""
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half
