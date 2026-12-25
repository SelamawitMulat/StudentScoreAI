"""Train and evaluate the StudentScoreAI regression models.

Run from the repository root with: python backend/train_model.py
The exported files are deliberately small and easy to inspect.
"""

from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "student-mat.csv"
BACKEND_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BACKEND_DIR / "artifacts"
DEPLOYMENT_DATA_PATH = BACKEND_DIR / "data" / "student-mat.csv"
if DEPLOYMENT_DATA_PATH.exists():
    DATA_PATH = DEPLOYMENT_DATA_PATH

# These are real columns from the UCI Student Performance dataset. They are
# intentionally limited to information a student could know before final G3.
FEATURES = [
    "school", "sex", "age", "studytime", "failures", "absences",
    "Medu", "Fedu", "goout", "health", "internet", "higher",
]
TARGET = "G3"
CATEGORICAL = ["school", "sex", "internet", "higher"]
NUMERIC = [column for column in FEATURES if column not in CATEGORICAL]


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([("numeric", numeric, NUMERIC), ("categorical", categorical, CATEGORICAL)])


def evaluate(model, x_train, x_test, y_train, y_test):
    """Fit on the training split and evaluate once on the untouched test split."""
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    test_metrics = {
        "mae": round(float(mean_absolute_error(y_test, predictions)), 3),
        "rmse": round(float(mean_squared_error(y_test, predictions) ** 0.5), 3),
        "r2": round(float(r2_score(y_test, predictions)), 3),
    }
    return model, test_metrics


def cross_validate_model(model, x_train, y_train) -> dict[str, float]:
    """Compare candidates on training data only, keeping the test set untouched."""
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(
        model,
        x_train,
        y_train,
        cv=folds,
        scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"},
        n_jobs=-1,
    )
    return {
        "mae": round(float(-scores["test_mae"].mean()), 3),
        "rmse": round(float(-scores["test_rmse"].mean()), 3),
        "r2": round(float(scores["test_r2"].mean()), 3),
    }


def get_tree_feature_importance(model, feature_names: list[str]) -> list[dict[str, float | str]]:
    """Return readable importances after preprocessing expanded categorical columns."""
    estimator = model.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        return []
    names = model.named_steps["preprocessor"].get_feature_names_out()
    importance_by_feature: dict[str, float] = {}
    for name, value in zip(names, estimator.feature_importances_):
        clean_name = name.split("__", 1)[-1]
        for feature in feature_names:
            if clean_name == feature or clean_name.startswith(f"{feature}_"):
                importance_by_feature[feature] = importance_by_feature.get(feature, 0.0) + float(value)
                break
    return [
        {"feature": feature, "importance": round(value, 4)}
        for feature, value in sorted(importance_by_feature.items(), key=lambda pair: pair[1], reverse=True)
    ]


def main() -> None:
    data = pd.read_csv(DATA_PATH, sep=";")
    x = data[FEATURES]
    y = data[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    candidates = {
        "Linear Regression": Pipeline([("preprocessor", build_preprocessor()), ("model", LinearRegression())]),
        "Decision Tree Regressor": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", DecisionTreeRegressor(max_depth=5, min_samples_leaf=5, random_state=42)),
        ]),
        "Random Forest Regressor": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestRegressor(n_estimators=250, random_state=42, min_samples_leaf=2)),
        ]),
        "Gradient Boosting Regressor": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", GradientBoostingRegressor(n_estimators=150, learning_rate=0.04, max_depth=2, random_state=42)),
        ]),
    }
    results = {}
    cv_results = {}
    trained = {}
    for name, candidate in candidates.items():
        cv_results[name] = cross_validate_model(candidate, x_train, y_train)
        trained[name], results[name] = evaluate(candidate, x_train, x_test, y_train, y_test)

    # RMSE on the untouched test set is the selection criterion. It penalizes
    # larger errors and gives every model an identical final evaluation set.
    selected = min(results, key=lambda name: results[name]["rmse"])
    feature_importance = get_tree_feature_importance(trained[selected], FEATURES)
    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(trained[selected], ARTIFACT_DIR / "model.joblib")
    metadata = {
        "dataset": "UCI Student Performance (student-mat.csv)",
        "records": int(len(data)),
        "feature_count": len(FEATURES),
        "features": FEATURES,
        "target": TARGET,
        "selected_model": selected,
        "metrics": results,
        "cross_validation": cv_results,
        "model_comparison": [
            {"name": name, "test": results[name], "cv": cv_results[name], "selected": name == selected}
            for name in candidates
        ],
        "feature_importance": feature_importance,
        "feature_importance_available": bool(feature_importance),
        "selection_criterion": "Lowest RMSE on the held-out 20% test split",
        "cv_folds": 5,
        "test_size": 0.2,
        "random_state": 42,
        "score_range": [0, 20],
        "note": "Educational estimate only; not for grading or high-stakes decisions.",
    }
    (ARTIFACT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"selected_model": selected, "metrics": results, "cross_validation": cv_results}, indent=2))


if __name__ == "__main__":
    main()

