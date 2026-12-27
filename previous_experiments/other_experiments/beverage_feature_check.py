
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "Consumer_Flavor_Profiles.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

print("Loading dataset...")

# Load dataset
df = pd.read_csv(DATA_PATH)

# Select the unusual feature
feature = "Beverage_Pairing_Pref_2"
values = df[feature]

# Basic statistics
print("\nBEVERAGE FEATURE STATISTICS")
print("Feature:", feature)
print("Total records:", len(values))
print("Minimum:", values.min())
print("Maximum:", values.max())
print("Mean:", round(values.mean(), 3))
print("Median:", round(values.median(), 3))
print("Standard deviation:", round(values.std(), 3))
print("Unique values:", values.nunique())

# Frequency of each value
print("\nVALUE FREQUENCY")
print(values.value_counts().sort_index().to_string())

# Compare with other beverage features
print("\nALL BEVERAGE FEATURE STATISTICS")
beverage_columns = [
    "Beverage_Pairing_Pref_1",
    "Beverage_Pairing_Pref_2",
    "Beverage_Pairing_Pref_3",
    "Beverage_Pairing_Pref_4"
]

print(df[beverage_columns].describe().round(3).to_string())

# Plot distribution
plt.figure(figsize=(9, 5))
plt.hist(values, bins=30, edgecolor="black")
plt.title("Distribution of Beverage_Pairing_Pref_2")
plt.xlabel("Preference Rating")
plt.ylabel("Number of Consumers")
plt.tight_layout()

# Save graph
OUTPUT_DIR.mkdir(exist_ok=True)
plt.savefig(
    OUTPUT_DIR / "beverage_feature_distribution.png",
    dpi=300
)

plt.show()

print("\nBEVERAGE FEATURE CHECK COMPLETED!")
print("Graph saved in outputs folder.")
