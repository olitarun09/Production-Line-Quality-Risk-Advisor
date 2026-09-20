"""Explainability: permutation importance, impurity importance and SHAP values (PRD module 7, FR-13, FR-14)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from .data import MODEL_FEATURES, RANDOM_STATE, TYPE
from .models import TrainingResult

TREE_MODELS = {"Random Forest", "Decision Tree"}


def group_name(transformed: str) -> str:
    """Maps a transformed column (num__Torque [Nm], cat__Type_L) back to the original feature."""
    name = transformed.split("__", 1)[1]
    return "Product type" if name.startswith(f"{TYPE}_") else name


def permutation_table(result: TrainingResult, model: str | None = None, repeats: int = 5) -> pd.DataFrame:
    """Drop in average precision when one input feature is shuffled on the test set."""
    model = model or result.best
    imp = permutation_importance(result.pipelines[model], result.notes["X_test"], result.notes["y_test"],
                                 scoring="average_precision", n_repeats=repeats, random_state=RANDOM_STATE, n_jobs=-1)
    names = ["Product type" if c == TYPE else c for c in MODEL_FEATURES]
    return (pd.DataFrame({"Feature": names, "Importance": imp.importances_mean, "Std": imp.importances_std})
            .sort_values("Importance", ascending=False).reset_index(drop=True))


def impurity_table(result: TrainingResult, model: str = "Random Forest") -> pd.DataFrame | None:
    pipe = result.pipelines.get(model)
    if pipe is None or not hasattr(pipe.named_steps["model"], "feature_importances_"):
        return None
    names = [group_name(n) for n in pipe.named_steps["prep"].get_feature_names_out()]
    s = pd.Series(pipe.named_steps["model"].feature_importances_, index=names).groupby(level=0).sum()
    return s.sort_values(ascending=False).rename_axis("Feature").reset_index(name="Importance")


class ShapExplainer:
    """SHAP values for the selected model. Tree models use the exact TreeExplainer; other models use the
    model-agnostic permutation explainer with a training-data background."""

    def __init__(self, result: TrainingResult, model: str | None = None, background: int = 100):
        self.model_name = model or result.best
        self.pipe = result.pipelines[self.model_name]
        self.prep = self.pipe.named_steps["prep"]
        self.names = [group_name(n) for n in self.prep.get_feature_names_out()]
        X_bg = self.prep.transform(result.notes["X_train"].sample(background, random_state=RANDOM_STATE))
        if self.model_name in TREE_MODELS:
            self.explainer = shap.TreeExplainer(self.pipe.named_steps["model"])
            self.kind = "TreeExplainer (exact)"
        else:
            f = lambda X: self.pipe.named_steps["model"].predict_proba(X)[:, 1]  # noqa: E731
            self.explainer = shap.explainers.Permutation(f, shap.maskers.Independent(X_bg))
            self.kind = "Permutation explainer"

    def explain(self, X_raw: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Returns one row of SHAP values per observation (grouped by original feature) and the base values."""
        Xt = self.prep.transform(X_raw)
        if self.kind.startswith("Tree"):
            sv = self.explainer.shap_values(Xt)
            values = sv[:, :, 1] if np.ndim(sv) == 3 else (sv[1] if isinstance(sv, list) else sv)
            ev = self.explainer.expected_value
            base = np.full(len(Xt), ev[1] if np.ndim(ev) else ev)
        else:
            exp = self.explainer(Xt)
            values, base = exp.values, np.asarray(exp.base_values)
        frame = pd.DataFrame(values, columns=self.names).T.groupby(level=0).sum().T
        return frame, base
