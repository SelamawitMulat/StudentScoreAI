# StudentScoreAI

StudentScoreAI is a beginner-friendly machine learning web application that explores student academic-performance data and estimates a final mathematics score. It is an educational demonstration, not a grading system or a tool for consequential decisions.

## Features

- Dashboard with dataset statistics, score distribution, and model comparison
- Prediction form using real UCI Student Performance columns
- Baseline comparison between Linear Regression and Random Forest Regressor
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

The included `data/student-mat.csv` is from the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance). The training script uses a fixed random seed and an 80/20 train/test split. It compares Linear Regression and Random Forest Regressor using MAE, RMSE, and R², then saves the lower-RMSE model in `backend/artifacts/`.

## Important note

Predictions are estimates for learning and demonstration only. They should not be used to grade students, allocate opportunities, or make high-stakes educational decisions.
