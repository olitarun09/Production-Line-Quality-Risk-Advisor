# Production Line Quality Risk Advisor (Python + Streamlit)

A machine-learning decision-support dashboard that scores production observations for machine-failure risk,
ranks them, and lists the top K to inspect, with Precision@K, statistical analysis and SHAP explanations.
Built on the AI4I 2020 Predictive Maintenance Dataset (UCI Machine Learning Repository).

Tarun Oli (Roll No. 22515500092, Section NE), GLA University.

## Run

```
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
streamlit run app.py              # http://localhost:8501
pytest                            # unit, integration and page tests
```

The first launch trains the five models with 5-fold cross-validation (about 1.5 minutes) and saves them in
`models/`; later launches load them in a few seconds. "Retrain all models" on the Model Training page starts over.

## Front page

`landing/index.html` is a static front page (HTML + Tailwind CSS) that introduces the project and links into the
dashboard. Its "Open the advisor" button goes to `http://localhost:8501`, and each page card opens that page directly.
A status dot shows whether the dashboard is running. Serve it next to the dashboard:

```
python -m http.server 8502 --directory landing   # http://localhost:8502
```

Opening `landing/index.html` directly from disk also works. To point the buttons at another address, add
`?app=<url>` to the page URL, for example `index.html?app=https://plqra.example.org`.

## Pages (PRD section 15)

1. Home / Overview  2. Dataset Explorer  3. Statistical Analysis  4. Model Training & Comparison
5. Risk Prediction  6. Inspection Prioritization  7. Explainability  8. Reports

## Code

- `src/data.py` - CSV loading and validation, engineered features, leakage-safe preprocessing (ColumnTransformer), stratified split.
  The failure-mode columns TWF, HDF, PWF, OSF and RNF are never used as inputs (target leakage).
- `src/stats_analysis.py` - descriptive statistics, IQR outliers, correlation/covariance, Welch t-tests, chi-square, confidence intervals (SciPy).
- `src/models.py` - Logistic Regression, Decision Tree, Random Forest, AdaBoost and RBF SVM pipelines (scikit-learn),
  stratified 5-fold cross-validation, test metrics, selection by cross-validated average precision.
- `src/ranking.py` - stable risk ranking, top-K, Precision@K, risk bands.
- `src/explain.py` - permutation importance, impurity importance and SHAP (TreeExplainer).
- `src/state.py` - shared dataset and model cache for the pages; `views/` - the eight Streamlit pages.

The dataset is synthetic: results are decision support only, and final inspection decisions stay with the quality engineer.
