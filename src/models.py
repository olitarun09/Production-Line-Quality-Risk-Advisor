"""Machine-learning layer: five candidate models, cross-validation, test evaluation and selection (PRD 11)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .data import RANDOM_STATE, TARGET, make_preprocessor, model_inputs, split
from .ranking import precision_at_k

CANDIDATES = {
    "Logistic Regression": (LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE),
                            "Baseline linear model, balanced class weights, L2 regularisation"),
    "Decision Tree": (DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, random_state=RANDOM_STATE),
                      "CART, Gini impurity, depth 8"),
    "Random Forest": (RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=1),
                      "300 bootstrapped trees, sqrt(d) features per split"),
    "AdaBoost": (AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2), n_estimators=200, learning_rate=0.5,
                                    random_state=RANDOM_STATE), "200 rounds of depth-2 trees (SAMME)"),
    "Support Vector Machine": (SVC(kernel="rbf", C=10, gamma="scale", probability=True, class_weight="balanced",
                                   random_state=RANDOM_STATE), "RBF kernel, C = 10, balanced, Platt-scaled probabilities"),
}
FOLDS = 5


def make_pipeline(estimator) -> Pipeline:
    """Preprocessing and model in one Pipeline, so scaling is learned from training rows only."""
    return Pipeline([("prep", make_preprocessor()), ("model", clone(estimator))])


@dataclass
class TrainingResult:
    pipelines: dict
    metrics: pd.DataFrame
    cv: dict
    test: pd.DataFrame
    scores: dict
    pr_curves: dict
    confusions: dict
    best: str
    n_train: int
    n_test: int
    prevalence: float
    seconds: float
    notes: dict = field(default_factory=dict)


def train_all(df: pd.DataFrame, candidates: dict | None = None, folds: int = FOLDS, progress=None) -> TrainingResult:
    """Cross-validate every candidate on the training set, fit it, evaluate once on the held-out test set,
    and select the model with the best cross-validated average precision (the test set is never used to select).
    progress(name, index, total) is called before each model, so the dashboard can show where training is."""
    start = time.perf_counter()
    candidates = candidates or CANDIDATES
    train, test = split(df)
    X_train, y_train = model_inputs(train), train[TARGET].to_numpy()
    X_test, y_test = model_inputs(test), test[TARGET].to_numpy()
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)

    pipelines, rows, cv_results, scores, pr_curves, confusions = {}, [], {}, {}, {}, {}
    for i, (name, (estimator, note)) in enumerate(candidates.items()):
        if progress:
            progress(name, i, len(candidates))
        res = cross_validate(make_pipeline(estimator), X_train, y_train, cv=cv, n_jobs=-1,
                             scoring={"ap": "average_precision", "f1": "f1", "auc": "roc_auc"})
        t0 = time.perf_counter()
        pipe = make_pipeline(estimator).fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        p = pipe.predict_proba(X_test)[:, 1]
        pred = (p >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        prec, rec, _ = precision_recall_curve(y_test, p)
        pipelines[name], scores[name], cv_results[name] = pipe, p, res
        pr_curves[name] = (rec, prec)
        confusions[name] = np.array([[tn, fp], [fn, tp]])
        rows.append({
            "Model": name, "Notes": note,
            "CV AP": res["test_ap"].mean(), "CV AP sd": res["test_ap"].std(), "CV F1": res["test_f1"].mean(),
            "CV ROC AUC": res["test_auc"].mean(),
            "Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred), "AP": average_precision_score(y_test, p),
            "ROC AUC": roc_auc_score(y_test, p), "Brier": brier_score_loss(y_test, p),
            "P@25": precision_at_k(y_test, p, 25)["precision"], "Fit seconds": fit_s,
        })
    metrics = pd.DataFrame(rows).set_index("Model")
    best = metrics["CV AP"].idxmax()
    test_view = test.reset_index(drop=True)
    return TrainingResult(pipelines, metrics, cv_results, test_view, scores, pr_curves, confusions, best,
                          len(train), len(test), float(df[TARGET].mean()), time.perf_counter() - start,
                          notes={"X_test": X_test.reset_index(drop=True), "y_test": y_test,
                                 "X_train": X_train.reset_index(drop=True)})


def predict_proba(pipeline: Pipeline, df: pd.DataFrame) -> np.ndarray:
    """Failure probability for new observations (same feature engineering and preprocessing as in training)."""
    return pipeline.predict_proba(model_inputs(df))[:, 1]
