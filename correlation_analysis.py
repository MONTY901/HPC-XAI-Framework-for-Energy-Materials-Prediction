import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("lithium_battery_materials.csv")

# Select numeric columns only
numeric_df = df.select_dtypes(include=["number"])

# Correlation matrix
corr_matrix = numeric_df.corr()

print("=" * 60)
print("CORRELATION WITH BAND GAP")
print("=" * 60)

print(
    corr_matrix["band_gap"]
    .sort_values(ascending=False)
)

# Plot heatmap
plt.figure(figsize=(10, 8))

sns.heatmap(
    corr_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Lithium Battery Materials Correlation Matrix")
plt.tight_layout()

# Save image
plt.savefig("correlation_heatmap.png", dpi=300)

# Prevent hanging in WSL
plt.close()

print("\nHeatmap saved as correlation_heatmap.png")
