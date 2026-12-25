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

Open the Vite URL shown in the terminal. The frontend expects Flask at `http://localhost:5000/api` by default. Set `VITE_API_BASE_URL` if the API uses another address, for example `https://your-api.onrender.com/api`.

## Deploy online

### Deploy the Flask API to Render

Create a new **Web Service** from the GitHub repository with these settings:

- **Root Directory:** `backend`
- **Runtime:** Python
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `gunicorn app:app`

Add this Render environment variable:

```text
CORS_ORIGINS=https://your-frontend.vercel.app
```

Replace the value with the final Vercel URL. Multiple origins can be separated with commas. Do not use `*` for production. Render provides `PORT` automatically; Flask also honors it when started directly.

### Deploy the React frontend to Vercel

Import the same GitHub repository as a Vercel project with these settings:

- **Root Directory:** `frontend`
- **Framework Preset:** Vite
- **Build Command:** `npm run build`
- **Output Directory:** `dist`

Add this Vercel environment variable for Production (and Preview if desired):

```text
VITE_API_BASE_URL=https://your-api.onrender.com/api
```

Redeploy after changing the variable because Vite embeds environment values during the build. The local fallback remains `http://localhost:5000/api` when the variable is not set.

## Dataset and model

The included `data/student-mat.csv` is from the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance). The training script uses a fixed random seed, an 80/20 train/test split, and five-fold cross-validation on the training split. It compares Linear Regression, Decision Tree Regressor, Random Forest Regressor, and Gradient Boosting Regressor using MAE, RMSE, and R². The selected model is the one with the lowest RMSE on the untouched test split, and all evaluation results are saved in `backend/artifacts/metadata.json`.

The explainability view reports feature importance only for the selected tree-based model. Feature importance shows model associations, not proof of causation or a guaranteed effect on an individual student.

## Important note

Predictions are estimates for learning and demonstration only. They should not be used to grade students, allocate opportunities, or make high-stakes educational decisions.
