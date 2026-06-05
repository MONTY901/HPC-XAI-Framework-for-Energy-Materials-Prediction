import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# Load dataset
df = pd.read_csv("lithium_battery_materials.csv")

# Features and target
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

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Feature importance
importance = pd.Series(
    model.feature_importances_,
    index=features
).sort_values(ascending=False)

print("Feature Importance:")
print(importance)

# Plot
plt.figure(figsize=(8,5))
importance.plot(kind="bar")
plt.title("Feature Importance for Band Gap Prediction")
plt.ylabel("Importance Score")
plt.tight_layout()

# Save image
plt.savefig("feature_importance.png", dpi=300)

plt.show()

