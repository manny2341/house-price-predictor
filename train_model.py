"""
Project 3: House Price Predictor
Trains a Random Forest Regressor on the California Housing dataset.
Run this file ONCE before starting the web app.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from joblib import dump

# ── 1. Load data ──────────────────────────────────────────────────────────────
print("Loading California Housing dataset...")
housing = fetch_california_housing()

df = pd.DataFrame(housing["data"], columns=housing["feature_names"])
df["target"] = housing["target"]

print(f"Data loaded: {df.shape[0]} houses, {df.shape[1]} columns")
print(f"Missing values: {df.isna().sum().sum()}")

# ── 2. Split into X and y ─────────────────────────────────────────────────────
X = df.drop("target", axis=1)
y = df["target"]  # Price in $100,000s (e.g. 2.5 = $250,000)

# ── 3. Train / test split ─────────────────────────────────────────────────────
np.random.seed(42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

# ── 4. Train the model ────────────────────────────────────────────────────────
print("\nTraining Random Forest model...")
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# ── 5. Evaluate ───────────────────────────────────────────────────────────────
y_preds = model.predict(X_test)
mae = mean_absolute_error(y_test, y_preds)
r2  = r2_score(y_test, y_preds)

print(f"R² Score             : {r2:.4f}")
print(f"Mean Absolute Error  : ${mae * 100_000:,.0f}")

# ── 6. Save ───────────────────────────────────────────────────────────────────
dump(model, "model.joblib")
print("\nModel saved as model.joblib")
print("Done! You can now run app.py")
