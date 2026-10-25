"""Unit and integration tests for the data, statistics, model, ranking and explanation layers (PRD 19.1, 19.2, 19.4)."""
import io

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.data import (LEAKAGE_COLUMNS, MODEL_FEATURES, TARGET, add_features, load_dataset, make_preprocessor,
                      model_inputs, split)
from src.explain import ShapExplainer, impurity_table, permutation_table
from src.models import CANDIDATES, make_pipeline, predict_proba, train_all
from src.ranking import precision_at_k, precision_at_k_curve, rank_by_risk, risk_band
from src.stats_analysis import chi_square_type, describe, welch_tests, wilson_interval

HEAD = "UDI,Product ID,Type,Air temperature [K],Process temperature [K],Rotational speed [rpm],Torque [Nm],Tool wear [min],Machine failure,TWF,HDF,PWF,OSF,RNF"


def csv(*rows):
    return io.StringIO("\n".join([HEAD, *rows]))


@pytest.fixture(scope="module")
def full():
    return load_dataset().df


@pytest.fixture(scope="module")
def small_result(full):
    # A stratified 3,000-row sample and three fast models keep the integration test quick.
    sample = split(full, test_size=0.3, seed=0)[1]
    fast = {k: CANDIDATES[k] for k in ["Logistic Regression", "Decision Tree", "Random Forest"]}
    return train_all(sample, candidates=fast, folds=3)


def test_load_ai4i_and_exclude_leakage(full):
    res = load_dataset()
    assert res.ok and res.report["valid"] == 10_000 and int(full[TARGET].sum()) == 339
    assert res.report["leakage_excluded"] == LEAKAGE_COLUMNS
    X = model_inputs(full.head())
    assert list(X.columns) == MODEL_FEATURES and not set(LEAKAGE_COLUMNS) & set(X.columns)


def test_invalid_files_and_rows_are_reported():
    assert "Missing required column" in load_dataset(io.StringIO("a,b\n1,2")).errors[0]
    assert "no data rows" in load_dataset(io.StringIO(HEAD)).errors[0]
    res = load_dataset(csv("1,A,Q,300,310,1500,40,10,0,0,0,0,0,0", "2,B,L,300,310,abc,40,10,0,0,0,0,0,0",
                           "3,C,L,300,310,1500,40,10,0,0,0,0,0,0"))
    assert res.report["valid"] == 1 and res.report["invalid"] == 2
    assert 'Type "Q"' in res.report["invalid_samples"][0] and "not a number" in res.report["invalid_samples"][1]


def test_missing_values_are_imputed_inside_the_pipeline_and_duplicates_counted():
    res = load_dataset(csv("1,A,L,300,310,1500,40,10,0,0,0,0,0,0", "2,B,M,302,,1600,50,20,0,0,0,0,0,0",
                           "3,C,L,304,314,1500,40,10,1,0,0,0,0,0", "4,D,L,300,310,1500,40,10,0,0,0,0,0,0"))
    assert res.report["missing"]["Process temperature [K]"] == 1 and res.report["duplicates"] == 1
    prep = make_preprocessor().fit(model_inputs(res.df))
    assert not np.isnan(prep.transform(model_inputs(res.df))).any()


def test_feature_engineering():
    row = pd.DataFrame([{"Type": "M", "Air temperature [K]": 300, "Process temperature [K]": 310.5,
                         "Rotational speed [rpm]": 1500, "Torque [Nm]": 40, "Tool wear [min]": 100}])
    f = add_features(row).iloc[0]
    assert f["Temp difference [K]"] == pytest.approx(10.5)
    assert f["Power [W]"] == pytest.approx(40 * 1500 * 2 * np.pi / 60)
    assert f["Wear x torque [min*Nm]"] == 4000


def test_split_is_stratified_and_scaler_uses_training_rows_only(full):
    train, test = split(full)
    assert len(test) == 2000 and abs(train[TARGET].mean() - test[TARGET].mean()) < 0.001
    prep = make_preprocessor().fit(model_inputs(train))
    scaler = prep.named_transformers_["num"].named_steps["scale"]
    assert scaler.mean_[0] == pytest.approx(train["Air temperature [K]"].mean())


def test_descriptive_statistics_and_tests(full):
    s = describe(pd.Series([1, 2, 2, 3, 4, 100]))
    assert s["median"] == 2.5 and s["mode"] == 2 and s["outliers"] == 1 and s["q3"] == pytest.approx(3.75)
    lo, hi = wilson_interval(339, 10_000)
    assert lo < 0.0339 < hi and hi - lo < 0.01
    chi = chi_square_type(full)
    assert chi["dof"] == 2 and chi["p"] < 0.01
    t = welch_tests(full).set_index("Variable")
    fail, ok = full.loc[full[TARGET] == 1, "Torque [Nm]"], full.loc[full[TARGET] == 0, "Torque [Nm]"]
    assert t.loc["Torque [Nm]", "t"] == pytest.approx(stats.ttest_ind(fail, ok, equal_var=False).statistic)


def test_precision_at_k_prd_example_and_stable_ranking():
    y = np.array([1] * 18 + [0] * 7 + [0] * 75)
    scores = np.r_[np.linspace(0.99, 0.9, 25), np.full(75, 0.1)]
    r = precision_at_k(y, scores, 25)
    assert r["hits"] == 18 and r["precision"] == pytest.approx(0.72)  # PRD 12.3: 18 / 25 = 72%
    assert list(rank_by_risk([0.2, 0.9, 0.2, 0.5])) == [1, 3, 0, 2]  # ties keep their order
    assert precision_at_k(y, scores, 0)["k"] == 1 and precision_at_k(y, scores, 10**6)["k"] == 100
    assert precision_at_k_curve(y, scores, 25)[-1] == pytest.approx(0.72)
    assert [risk_band(p) for p in (0.6, 0.2, 0.01)] == ["High", "Medium", "Low"]


def test_every_candidate_model_trains_and_predicts_probabilities(full):
    sample = full.sample(1500, random_state=1)
    for name, (est, _) in CANDIDATES.items():
        pipe = make_pipeline(est).fit(model_inputs(sample), sample[TARGET])
        p = predict_proba(pipe, sample.head(20))
        assert p.shape == (20,) and ((p >= 0) & (p <= 1)).all(), name


def test_training_selects_by_cross_validated_ap(small_result):
    m = small_result.metrics
    assert small_result.best == m["CV AP"].idxmax()
    assert {"CV AP", "AP", "ROC AUC", "P@25", "Brier"} <= set(m.columns)
    assert small_result.metrics.loc[small_result.best, "ROC AUC"] > 0.8  # far above chance (0.5) even on 3,000 rows


def test_explanations(small_result):
    perm = permutation_table(small_result, repeats=2)
    assert len(perm) == len(MODEL_FEATURES)
    imp = impurity_table(small_result)
    assert imp["Importance"].sum() == pytest.approx(1.0) and "Product type" in set(imp["Feature"])
    ex = ShapExplainer(small_result)
    X = small_result.notes["X_test"].head(5)
    values, base = ex.explain(X)
    p = small_result.pipelines[small_result.best].predict_proba(X)[:, 1]
    assert np.allclose(values.sum(axis=1).to_numpy() + base, p, atol=1e-6)  # SHAP additivity
