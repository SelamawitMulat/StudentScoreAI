# StudentScoreAI

StudentScoreAI is a beginner-friendly machine learning web application that explores student academic-performance data and estimates a final mathematics score. It is an educational demonstration, not a grading system or a tool for consequential decisions.

## Features

- Dashboard with dataset statistics, score distribution, and model comparison
- Prediction form using real UCI Student Performance columns
- Model comparison between Linear Regression, Decision Tree, Random Forest, and Gradient Boosting
- Five-fold cross-validation on the training split plus held-out test metrics
- Explainability page with aggregated tree feature importance and a causation warning
- Reproducible training script with a held-out test set and saved model artifact
- Explore-data page and a clean React/Vite interface

## Run locally

### 1. Train the model

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
python backend\train_model.py
```

### 2. Start the API

```powershell
python backend\app.py
```

### 3. Start the frontend in another terminal

```powershell
cd frontend
npm install
npm run dev
```

Open the Vite URL shown in the terminal. The frontend expects Flask at `http://localhost:5000/api`; set `VITE_API_URL` if the API uses another address.

## Dataset and model

The included `data/student-mat.csv` is from the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance). The training script uses a fixed random seed, an 80/20 train/test split, and five-fold cross-validation on the training split. It compares Linear Regression, Decision Tree Regressor, Random Forest Regressor, and Gradient Boosting Regressor using MAE, RMSE, and R². The selected model is the one with the lowest RMSE on the untouched test split, and all evaluation results are saved in `backend/artifacts/metadata.json`.

The explainability view reports feature importance only for the selected tree-based model. Feature importance shows model associations, not proof of causation or a guaranteed effect on an individual student.

## Important note

Predictions are estimates for learning and demonstration only. They should not be used to grade students, allocate opportunities, or make high-stakes educational decisions.
