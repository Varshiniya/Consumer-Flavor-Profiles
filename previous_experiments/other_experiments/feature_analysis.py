
# ==========================================
# FEATURE CORRELATION ANALYSIS
# ==========================================

import pandas as pd
from pathlib import Path

# Project location
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_DIR / "dataset" / "Consumer_Flavor_Profiles.csv"

# Load dataset
df = pd.read_csv(DATASET_PATH)

# Remove consumer ID
features = df.drop(columns=["Consumer_ID"])

# Calculate feature correlations
correlation_matrix = features.corr()

# Find strongly correlated feature pairs
correlation_pairs = correlation_matrix.unstack()

correlation_pairs = correlation_pairs[
    (correlation_pairs.index.get_level_values(0) <
     correlation_pairs.index.get_level_values(1))
]

high_correlations = correlation_pairs[
    correlation_pairs.abs() >= 0.85
].sort_values(key=abs, ascending=False)

print("\n===================================")
print("FEATURE CORRELATION ANALYSIS")
print("===================================")

print("\nNUMBER OF FEATURES:")
print(features.shape[1])

print("\nHIGHLY CORRELATED FEATURE PAIRS (>= 0.85):")

if high_correlations.empty:
    print("No highly correlated feature pairs found.")
else:
    print(high_correlations.to_string())

# Save correlation matrix
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

correlation_matrix.to_csv(
    OUTPUT_DIR / "feature_correlation_matrix.csv"
)

print("\nCORRELATION MATRIX SAVED SUCCESSFULLY!")
print("\nFEATURE ANALYSIS COMPLETED!")

