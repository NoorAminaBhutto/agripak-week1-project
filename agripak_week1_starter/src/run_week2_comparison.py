"""Week 2: fair model comparison with stratified 5-fold cross-validation.

Run from repository root:
    python src/run_week2_comparison.py
"""
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
TEST_PATH = ROOT / "data" / "processed" / "test.csv"
RESULTS_DIR = ROOT / "results"
TARGET = "low_yield_risk"
RANDOM_STATE = 42
N_SPLITS = 5

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric_cols),
        ("categorical", categorical_pipe, categorical_cols),
    ])

def main():
    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError(
            "Week 1 split files are required. Keep data/processed/train.csv "
            "and test.csv from Week 1; do not create a new split."
        )

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    if TARGET not in train or TARGET not in test:
        raise ValueError(f"Both split files must contain target '{TARGET}'.")

    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Train and test feature columns do not match.")

    # Positive class 1 means the field is at low-yield risk.
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, min_samples_leaf=2),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1,
            min_samples_leaf=1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3, random_state=RANDOM_STATE
        ),
        "Support Vector Machine (LinearSVC)": LinearSVC(
            random_state=RANDOM_STATE, max_iter=10000
        ),
    }

    rows = []
    fitted_models = {}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for name, classifier in classifiers.items():
        print(f"Evaluating {name} with stratified {N_SPLITS}-fold CV...", flush=True)
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("classifier", classifier),
        ])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv_result = cross_validate(
                pipeline, X_train, y_train, cv=cv, scoring=scoring,
                return_train_score=False, n_jobs=1, error_score="raise"
            )

        # Fit on all training rows and evaluate exactly once on the untouched Week 1 test set.
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        test_scores = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, pos_label=1, zero_division=0),
            "recall": recall_score(y_test, predictions, pos_label=1, zero_division=0),
            "f1": f1_score(y_test, predictions, pos_label=1, zero_division=0),
        }

        row = {"model": name}
        for metric in scoring:
            values = cv_result[f"test_{metric}"]
            row[f"cv_{metric}_mean"] = float(np.mean(values))
            row[f"cv_{metric}_std"] = float(np.std(values, ddof=1))
            row[f"test_{metric}"] = float(test_scores[metric])
        rows.append(row)
        fitted_models[name] = pipeline
        print(
            f"  CV F1={row['cv_f1_mean']:.4f} ± {row['cv_f1_std']:.4f}; "
            f"test F1={row['test_f1']:.4f}",
            flush=True
        )

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    # For this use case, missing a genuinely low-yield field (false negative) may
    # be more costly than investigating a false alarm. Recall is therefore the
    # primary selection metric; F1 is used as a balance/check against poor precision.
    # Choose the highest mean CV recall, then highest mean CV F1 as tie-breaker.
    ranked = results.sort_values(
        ["cv_recall_mean", "cv_f1_mean", "cv_accuracy_mean"],
        ascending=False
    )
    selected = ranked.iloc[0]
    selected_name = selected["model"]
    model = fitted_models[selected_name]

    import joblib
    (ROOT / "models").mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ROOT / "models" / "selected_model.pkl")

    summary = {
        "selected_model": selected_name,
        "selection_rule": "Highest mean 5-fold CV recall; CV F1 and accuracy are tie-breakers.",
        "primary_metric": "recall",
        "reason": (
            "Recall for class 1 (low-yield risk) is prioritized because a false negative "
            "could leave a genuinely at-risk field unidentified. Precision and F1 are "
            "also reviewed to understand false alarms and the overall balance."
        ),
        "positive_class": 1,
        "cv_folds": N_SPLITS,
        "cv_random_state": RANDOM_STATE,
        "sklearn_version": sklearn.__version__,
        "selected_scores": {
            col: float(selected[col]) for col in results.columns if col != "model"
        },
    }
    with open(RESULTS_DIR / "selection_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nMODEL COMPARISON")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSelected model: {selected_name}")
    print("Saved results/model_comparison.csv and results/selection_summary.json")

if __name__ == "__main__":
    main()
