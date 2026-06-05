import pandas as pd
import shap
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
import joblib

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

# -----------------------------
# Train model
# -----------------------------
model = XGBRegressor()
model.fit(X, y)

# -----------------------------
# SHAP Explainer
# -----------------------------
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

print("SHAP analysis completed")

# -----------------------------
# 1. Summary Plot (Global AI view)
# -----------------------------
shap.summary_plot(shap_values, X, show=False)
plt.savefig("shap_summary.png")
plt.clf()

# -----------------------------
# 2. Feature Importance (bar)
# -----------------------------
shap.summary_plot(shap_values, X, plot_type="bar", show=False)
plt.savefig("shap_feature_importance.png")
plt.clf()

# -----------------------------
# 3. Dependence Plot
# -----------------------------
shap.dependence_plot(
    "formation_energy_per_atom",
    shap_values,
    X,
    show=False
)
plt.savefig("shap_dependence_formation_energy.png")
plt.clf()

# -----------------------------
# 4. Single Prediction Explanation
# -----------------------------
i = 0

shap.plots.waterfall(
    shap.Explanation(
        values=shap_values[i],
        base_values=explainer.expected_value,
        data=X.iloc[i],
        feature_names=X.columns
    ),
    show=False
)
plt.savefig("shap_single_explanation.png")
plt.clf()

print("All SHAP plots saved successfully")
