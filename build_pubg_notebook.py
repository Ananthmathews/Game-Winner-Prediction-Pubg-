import json
from pathlib import Path


def mcell(text_lines):
    """Create a markdown cell."""
    return {"cell_type": "markdown", "metadata": {}, "source": text_lines}


def ccell(code):
    """Create a code cell."""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()],
    }


def build():
    project_root = Path(r"d:\capstone_projects\PRCP-1012-GameWinnerPred")
    nb_path = project_root / r"notebooks\game_winner_capstone.ipynb"

    cells = []

    cells.append(
        mcell(
            [
                "# PRCP-1012 — PUBG Game Winner Prediction",
                "",
                "**Target:** `winPlacePerc` (win probability).",
                "",
                "## Tasks",
                "1. EDA (univariate, bivariate, multivariate) + correlation",
                "2. Preprocessing + feature engineering + model comparison + interpretation",
                "3. Challenges faced (your findings) + recommendations",
                "4. Production-style deployment (FastAPI real-time predictions)",
                "",
                "### Dataset placement",
                "Download and unzip `WinnerPred.zip`, then copy the CSV file that contains `winPlacePerc` into:",
                "`../data/` (inside `d:\\capstone_projects\\PRCP-1012-GameWinnerPred\\data`) ",
                "",
                "The notebook auto-detects which CSV has the target column.",
            ]
        )
    )

    cells.append(
        ccell(
            """
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

ROOT = Path("..").resolve()           # notebooks/ -> project root
DATA_DIR = ROOT / "data"
TARGET = "winPlacePerc"

print("DATA_DIR:", DATA_DIR.resolve())

csv_paths = list(DATA_DIR.glob("*.csv"))
if not csv_paths:
    raise FileNotFoundError(f"No CSV files found in {DATA_DIR.resolve()}")

df = None
chosen_path = None
for p in csv_paths:
    tmp = pd.read_csv(p)
    if TARGET in tmp.columns:
        df = tmp.copy()
        chosen_path = p
        break

if df is None:
    raise ValueError(
        f"Could not find a CSV containing column '{TARGET}'. "
        f"CSV files found: {[p.name for p in csv_paths]}"
    )

print("Loaded CSV:", chosen_path.name)
print("Shape:", df.shape)
display(df.head())
"""
        )
    )

    cells.append(
        ccell(
            """
print("Columns:", df.columns.tolist())
print("\\nMissing values (top 20):")
missing = df.isna().mean().sort_values(ascending=False)
display(missing.head(20).to_frame("missing_ratio"))

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print("\\nNumeric columns count:", len(numeric_cols))

print("\\nTarget stats:")
display(df[TARGET].describe())
"""
        )
    )

    cells.append(
        ccell(
            """
plt.figure(figsize=(9,4))
sns.histplot(df[TARGET], bins=40, kde=True)
plt.title("Distribution of winPlacePerc")
plt.tight_layout()
plt.show()

# Univariate for a few important numeric features (if present)
key_features = [
    "kills","damageDealt","DBNOs","headshotKills","heals",
    "matchDuration","walkDistance","rideDistance",
    "weaponsAcquired","winPoints","rankPoints","teamKills",
]
key_features = [c for c in key_features if c in df.columns]

for c in key_features[:8]:
    plt.figure(figsize=(7,4))
    sns.histplot(df[c], bins=40, kde=True)
    plt.title(f"Distribution of {c}")
    plt.tight_layout()
    plt.show()
"""
        )
    )

    cells.append(
        ccell(
            """
# Bivariate: numeric vs target scatter (sample for speed)
sample_df = df.sample(min(len(df), 5000), random_state=RANDOM_STATE)

numeric_cols = sample_df.select_dtypes(include=[np.number]).columns.tolist()
candidates = [c for c in numeric_cols if c != TARGET]

top_corr = df[numeric_cols].corr(numeric_only=True)[TARGET].abs().sort_values(ascending=False)
top_feats = [c for c in top_corr.head(6).index.tolist() if c != TARGET]

for c in top_feats:
    plt.figure(figsize=(7,4))
    sns.scatterplot(x=sample_df[c], y=sample_df[TARGET], alpha=0.25, s=12)
    plt.title(f"{c} vs winPlacePerc")
    plt.tight_layout()
    plt.show()

# Bivariate: categorical boxplot example (if matchType exists)
if "matchType" in df.columns:
    plt.figure(figsize=(12,5))
    sns.boxplot(x="matchType", y=TARGET, data=sample_df)
    plt.xticks(rotation=45, ha="right")
    plt.title("winPlacePerc by matchType")
    plt.tight_layout()
    plt.show()
"""
        )
    )

    cells.append(
        ccell(
            """
# Correlation heatmap (top correlated numeric features)
corr = df[numeric_cols].corr(numeric_only=True)
top_n = 20
top_feats = corr[TARGET].abs().sort_values(ascending=False).head(top_n).index.tolist()

plt.figure(figsize=(12, 10))
sns.heatmap(df[top_feats].corr(), cmap="vlag", center=0, annot=False)
plt.title("Correlation heatmap (top numeric features)")
plt.tight_layout()
plt.show()
"""
        )
    )

    # Feature engineering + preprocessing
    cells.append(
        mcell(
            [
                "## Task 2 — Preprocessing + Feature Engineering",
                "",
                "We use a **Pipeline** so the same preprocessing happens in training and in production.",
                "- Null handling: `SimpleImputer`",
                "- Outliers: quantile clipping (reduce extreme influence)",
                "- Scaling: `RobustScaler` for numeric stability",
                "- Encoding: `OneHotEncoder` for categoricals",
                "- Feature engineering: rate/efficiency features from gameplay stats",
            ]
        )
    )

    cells.append(
        ccell(
            """
class OutlierClipper(BaseEstimator, TransformerMixin):
    def __init__(self, lower_q=0.01, upper_q=0.99):
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(X, self.lower_q, axis=0)
        self.upper_ = np.nanquantile(X, self.upper_q, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_, self.upper_)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        def safe_div(a, b):
            return a / np.maximum(b, 1e-9)

        # Common engineered features (only if columns exist)
        if "matchDuration" in X.columns:
            X["matchDuration_min"] = safe_div(pd.to_numeric(X["matchDuration"], errors="coerce"), 60.0)

        if "kills" in X.columns and "matchDuration_min" in X.columns:
            X["kills_per_min"] = safe_div(pd.to_numeric(X["kills"], errors="coerce"), X["matchDuration_min"])

        if "headshotKills" in X.columns and "kills" in X.columns:
            X["headshot_rate"] = safe_div(pd.to_numeric(X["headshotKills"], errors="coerce"), pd.to_numeric(X["kills"], errors="coerce"))

        if "damageDealt" in X.columns and "kills" in X.columns:
            X["damage_per_kill"] = safe_div(pd.to_numeric(X["damageDealt"], errors="coerce"), pd.to_numeric(X["kills"], errors="coerce"))

        if "heals" in X.columns and "matchDuration_min" in X.columns:
            X["heals_per_min"] = safe_div(pd.to_numeric(X["heals"], errors="coerce"), X["matchDuration_min"])

        return X
"""
        )
    )

    cells.append(
        ccell(
            """
X = df.drop(columns=[TARGET])
y = df[TARGET].astype(float).values

X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

# Determine numeric/categorical columns using engineered features on training set
fe = FeatureEngineer()
X_train_fe = fe.transform(X_train)

numeric_cols = X_train_fe.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = [c for c in X_train_fe.columns if c not in numeric_cols]

print("Numeric cols:", len(numeric_cols))
print("Categorical cols:", len(categorical_cols))
"""
        )
    )

    cells.append(
        ccell(
            """
numeric_pipe = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("clip", OutlierClipper(0.01, 0.99)),
    ("scaler", RobustScaler()),
])

categorical_pipe = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocess = ColumnTransformer(
    transformers=[
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols),
    ],
    remainder="drop",
)
"""
        )
    )

    # Model comparison
    cells.append(
        mcell(
            [
                "## Model Comparison Report (Task 2)",
                "",
                "Run these models and compare performance. The best model is chosen for interpretation + production.",
                "",
                "Suggested algorithm reasons (write/edit in notebook after results):",
                "- `Ridge`: stable baseline for linear relationships",
                "- `RandomForestRegressor`: captures non-linear interactions",
                "- `GradientBoostingRegressor`: often improves accuracy with boosting",
            ]
        )
    )

    cells.append(
        ccell(
            """
def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

models = {
    "ridge": Ridge(alpha=5.0, random_state=RANDOM_STATE),
    "rf": RandomForestRegressor(n_estimators=400, random_state=RANDOM_STATE, n_jobs=-1),
    "gbr": GradientBoostingRegressor(random_state=RANDOM_STATE),
}

results = []
trained = {}

for name, model in models.items():
    pipe = Pipeline([
        ("feat", FeatureEngineer()),
        ("prep", preprocess),
        ("model", model),
    ])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_valid)

    trained[name] = pipe
    results.append({
        "model": name,
        "RMSE": rmse(y_valid, pred),
        "MAE": float(mean_absolute_error(y_valid, pred)),
        "R2": float(r2_score(y_valid, pred)),
    })

report_df = pd.DataFrame(results).sort_values("RMSE")
display(report_df)
print("Best model:", report_df.iloc[0]["model"])
"""
        )
    )

    # Interpretation
    cells.append(
        mcell(
            [
                "## Model Interpretation (important factors)",
                "",
                "Permutation importance gives the most important input columns (kills, damage, distance, etc.) by measuring how much the prediction score changes when each feature is randomly permuted.",
            ]
        )
    )

    cells.append(
        ccell(
            """
best_name = report_df.iloc[0]["model"]
best_pipe = trained[best_name]

perm = permutation_importance(
    best_pipe,
    X_valid,
    y_valid,
    n_repeats=10,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

imp_df = pd.DataFrame({
    "feature": X_valid.columns,
    "importance_mean": perm.importances_mean,
    "importance_std": perm.importances_std,
}).sort_values("importance_mean", ascending=False)

display(imp_df.head(20))
"""
        )
    )

    cells.append(
        mcell(
            [
                "## Task 3 — Challenges faced + Recommendations",
                "",
                "Edit this section with your real observations after running the notebook.",
                "",
                "Examples you can write:",
                "- Missing values: handled with `SimpleImputer`",
                "- Outliers: clipped with quantile clipping to stabilize training",
                "- High correlations among combat stats: tree models can capture non-linear interactions better than plain linear regression",
                "- Encoding: `OneHotEncoder(handle_unknown='ignore')` prevents failures when unseen categories appear",
                "",
                "Then write 5–8 recommendations (e.g., focus on improving kills_per_min, damage_per_kill efficiency, survival via heals_per_min, etc.) based on EDA + permutation importance.",
            ]
        )
    )

    cells.append(
        ccell(
            """
# Save production artifacts
import joblib
import json

models_dir = ROOT / "models"
models_dir.mkdir(parents=True, exist_ok=True)

best_model_path = models_dir / "best_pipeline.joblib"
feature_cols_path = models_dir / "feature_columns.json"

# Save raw input columns order for the API
raw_feature_columns = X_train.columns.tolist()

joblib.dump(best_pipe, best_model_path)
feature_cols_path.write_text(json.dumps(raw_feature_columns, indent=2), encoding="utf-8")

print("Saved model:", best_model_path.resolve())
print("Saved feature columns:", feature_cols_path.resolve())
"""
        )
    )

    cells.append(
        mcell(
            [
                "## Production deployment (FastAPI)",
                "",
                "After the notebook saves `models/best_pipeline.joblib` and `models/feature_columns.json`, run:",
                "",
                "```bash",
                "uvicorn app:app --reload --port 8000",
                "```",
                "",
                "Test with:",
                "```bash",
                "curl -X POST http://127.0.0.1:8000/predict -H \"Content-Type: application/json\" -d '{\"rows\":[{\"kills\":10,\"damageDealt\":3000,\"matchDuration\":900,\"matchType\":\"solo-fpp\"}]} '",
                "```",
                "",
                "Replace JSON fields with keys that exist in your dataset.",
            ]
        )
    )

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.x"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    nb_path.parent.mkdir(parents=True, exist_ok=True)
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Wrote:", nb_path)


if __name__ == "__main__":
    build()

