"""Train and evaluate the StudentScoreAI regression models.

Run from the repository root with: python backend/train_model.py
The exported files are deliberately small and easy to inspect.
"""

from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "student-mat.csv"
ARTIFACT_DIR = ROOT / "backend" / "artifacts"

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
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    return model, {
        "mae": round(float(mean_absolute_error(y_test, predictions)), 3),
        "rmse": round(float(mean_squared_error(y_test, predictions) ** 0.5), 3),
        "r2": round(float(r2_score(y_test, predictions)), 3),
    }


def main() -> None:
    data = pd.read_csv(DATA_PATH, sep=";")
    x = data[FEATURES]
    y = data[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    candidates = {
        "Linear Regression": Pipeline([("preprocessor", build_preprocessor()), ("model", LinearRegression())]),
        "Random Forest Regressor": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestRegressor(n_estimators=250, random_state=42, min_samples_leaf=2)),
        ]),
    }
    results = {}
    trained = {}
    for name, candidate in candidates.items():
        trained[name], results[name] = evaluate(candidate, x_train, x_test, y_train, y_test)

    selected = min(results, key=lambda name: results[name]["rmse"])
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
        "test_size": 0.2,
        "random_state": 42,
        "score_range": [0, 20],
        "note": "Educational estimate only; not for grading or high-stakes decisions.",
    }
    (ARTIFACT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"selected_model": selected, "metrics": results}, indent=2))


if __name__ == "__main__":
    main()

