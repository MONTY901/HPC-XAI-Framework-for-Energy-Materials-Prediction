import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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
print(" ERROR ANALYSIS PIPELINE ")
print("==============================\n")

# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("===== TRAIN-TEST SPLIT =====")
print(f"Train samples : {len(X_train)}")
print(f"Test samples  : {len(X_test)}")
print(f"Total samples : {len(X)}")
print(f"Train %       : {len(X_train)/len(X)*100:.2f}%")
print(f"Test %        : {len(X_test)/len(X)*100:.2f}%")

# -----------------------------
# Model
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

model.fit(X_train, y_train)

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

print("\n===== MODEL PERFORMANCE =====")
print(f"R2   : {r2:.4f}")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")

# -----------------------------
# 1. Actual vs Predicted Plot
# -----------------------------
plt.figure(figsize=(6,6))
plt.scatter(y_test, preds, alpha=0.6)

plt.xlabel("Actual Band Gap")
plt.ylabel("Predicted Band Gap")
plt.title("Actual vs Predicted")

plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.grid()
plt.savefig("actual_vs_predicted.png")
plt.show()

# -----------------------------
# 2. Residual Plot
# -----------------------------
residuals = y_test - preds

plt.figure(figsize=(6,4))
plt.scatter(preds, residuals, alpha=0.6)
plt.axhline(0, color='red', linestyle='--')

plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residual Error Analysis")

plt.grid()
plt.savefig("residual_plot.png")
plt.show()

# -----------------------------
# 3. Error Distribution
# -----------------------------
plt.figure(figsize=(6,4))
plt.hist(residuals, bins=30, edgecolor='black')

plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.title("Error Distribution")

plt.grid()
plt.savefig("error_distribution.png")
plt.show()

print("\nAll error analysis plots saved successfully!")
