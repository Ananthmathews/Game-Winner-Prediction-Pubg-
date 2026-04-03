# PRCP-1012 — PUBG Game Winner Prediction

## What you get
Single notebook that includes:
- Task 1: EDA (univariate, bivariate, multivariate) + correlation
- Task 2: Preprocessing (null handling, outliers), feature engineering, ML model comparison, and explanation of factors
- Task 3: Challenges + buyer/player recommendations (based on model/EDA)
- Production-style deployment (FastAPI real-time predictions)

## Dataset
1. Download `PRCP-1012-GameWinnerPred.zip`
2. Unzip it
3. Copy the CSV file that contains `winPlacePerc` into:
   - `data/`

This project’s code auto-detects which CSV contains the target column.

## Run locally
1. Create/activate a virtual environment
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Run the notebook:
   - `notebooks/game_winner_capstone.ipynb`

## Production deployment (optional)
After training, the notebook saves:
- `models/best_pipeline.joblib`
- `models/feature_columns.json`

Then run:
```bash
uvicorn app:app --reload --port 8000
```

Test:
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"rows\":[{\"kills\":10,\"damageDealt\":3000,\"matchDuration\":900,...}]}"
```
Replace `...` with required fields from the dataset.

