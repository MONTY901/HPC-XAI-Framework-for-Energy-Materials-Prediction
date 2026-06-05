import pandas as pd
import time
import os
import psutil
import json
import numpy as np

from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# =========================================================
# HPC START TIMER
# =========================================================
start_time = time.time()
process = psutil.Process(os.getpid())

print("\n==============================")
print(" HPC LITHIUM BATTERY TRAINING ")
print("==============================\n")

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

print("Dataset loaded successfully")
print(f"Shape: {df.shape}")

# -----------------------------
# Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# HPC-Optimized XGBoost Model
# -----------------------------
model = XGBRegressor(
    n_estimators=1000,
    max_depth=9,
    learning_rate=0.03,
    subsample=0.85,
    colsample_bytree=0.85,
    tree_method="hist",   # HPC acceleration
    n_jobs=-1,
    random_state=42
)

# -----------------------------
# Training
# -----------------------------
train_start = time.time()
model.fit(X_train, y_train)
train_end = time.time()

print("Model training completed")

# -----------------------------
# Predictions
# -----------------------------
preds = model.predict(X_test)

# -----------------------------
# Metrics
# -----------------------------
r2 = r2_score(y_test, preds)
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))

# -----------------------------
# System Resource Usage
# -----------------------------
end_time = time.time()
cpu_usage = process.cpu_percent(interval=1)
memory_usage = process.memory_info().rss / (1024 * 1024)  # MB

# =========================================================
# HPC REPORT GENERATION
# =========================================================
report = {
    "project": "Lithium Battery Band Gap Prediction",
    "model": "XGBoostRegressor",
    "dataset_shape": list(df.shape),
    "features_used": features,

    "performance": {
        "r2_score": float(r2),
        "mae": float(mae),
        "rmse": float(rmse)
    },

    "hpc_metrics": {
        "training_time_sec": float(train_end - train_start),
        "total_runtime_sec": float(end_time - start_time),
        "cpu_usage_percent": float(cpu_usage),
        "memory_usage_mb": float(memory_usage)
    }
}

# Save report
with open("hpc_report.json", "w") as f:
    json.dump(report, f, indent=4)

# Save model
model.save_model("xgb_model.json")

# =========================================================
# FINAL OUTPUT
# =========================================================
print("\n==============================")
print(" HPC TRAINING COMPLETED ")
print("==============================")

print(f"R2 Score     : {r2:.4f}")
print(f"MAE          : {mae:.4f}")
print(f"RMSE         : {rmse:.4f}")
print(f"Train Time   : {train_end - train_start:.2f} sec")
print(f"Total Time   : {end_time - start_time:.2f} sec")
print(f"CPU Usage    : {cpu_usage:.2f}%")
print(f"Memory Usage : {memory_usage:.2f} MB")

print("\nSaved:")
print("- hpc_report.json")
print("- xgb_model.json")
