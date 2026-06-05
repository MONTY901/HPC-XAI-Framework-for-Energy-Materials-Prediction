import pandas as pd
import numpy as np
import json
import time

from xgboost import XGBRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import make_scorer, r2_score, mean_absolute_error, mean_squared_error

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("lithium_battery_materials.csv")

features = [
    'n_elements',
    'contains_transition_metal',
    'formation_energy_per_atom',
    'energy_per_atom',
    'density',
    'volume'
]

X = df[features]
y = df['band_gap']

print("\n==============================")
print(" CROSS VALIDATION START ")
print("==============================\n")

# -----------------------------
# Model (HPC optimized)
# -----------------------------
model = XGBRegressor(
    n_estimators=800,
    max_depth=9,
    learning_rate=0.03,
    subsample=0.85,
    colsample_bytree=0.85,
    tree_method="hist",
    n_jobs=-1,
    random_state=42
)

# -----------------------------
# K-Fold setup
# -----------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# -----------------------------
# Scoring metrics
# -----------------------------
r2_scores = cross_val_score(model, X, y, cv=kf, scoring='r2')

mae_scores = -cross_val_score(
    model, X, y, cv=kf,
    scoring='neg_mean_absolute_error'
)

rmse_scores = np.sqrt(
    -cross_val_score(
        model, X, y, cv=kf,
        scoring='neg_mean_squared_error'
    )
)

# -----------------------------
# Results summary
# -----------------------------
results = {
    "r2_mean": float(np.mean(r2_scores)),
    "r2_std": float(np.std(r2_scores)),
    "mae_mean": float(np.mean(mae_scores)),
    "mae_std": float(np.std(mae_scores)),
    "rmse_mean": float(np.mean(rmse_scores)),
    "rmse_std": float(np.std(rmse_scores)),
    "fold_r2": r2_scores.tolist(),
    "fold_mae": mae_scores.tolist(),
    "fold_rmse": rmse_scores.tolist(),
}

# -----------------------------
# Print results
# -----------------------------
print("===== CROSS VALIDATION RESULTS =====")
print(f"R2   : {np.mean(r2_scores):.4f} ± {np.std(r2_scores):.4f}")
print(f"MAE  : {np.mean(mae_scores):.4f} ± {np.std(mae_scores):.4f}")
print(f"RMSE : {np.mean(rmse_scores):.4f} ± {np.std(rmse_scores):.4f}")

# -----------------------------
# Save report
# -----------------------------
with open("cv_report.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nSaved: cv_report.json")
