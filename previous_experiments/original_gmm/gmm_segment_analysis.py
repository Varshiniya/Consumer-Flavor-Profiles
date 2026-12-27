
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "outputs" / "gmm_segmented_consumers.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

print("Loading segmented consumer data...")

# Load segmented dataset
df = pd.read_csv(DATA_PATH)

# Select preference columns
features = df.drop(columns=["Consumer_ID", "Segment"])

# Calculate average preference for each segment
segment_profiles = df.groupby("Segment")[features.columns].mean()

# Display segment profiles
print("\nGMM CONSUMER SEGMENT PROFILES")
print(segment_profiles.round(3).to_string())

# Save segment profiles
segment_profiles.to_csv(
    OUTPUT_DIR / "gmm_segment_profiles.csv"
)

# Calculate differences between segments
differences = segment_profiles.loc[1] - segment_profiles.loc[0]

difference_df = pd.DataFrame({
    "Feature": differences.index,
    "Segment_0_Average": segment_profiles.loc[0].values,
    "Segment_1_Average": segment_profiles.loc[1].values,
    "Difference": differences.values
})

difference_df["Absolute_Difference"] = difference_df["Difference"].abs()

difference_df = difference_df.sort_values(
    by="Absolute_Difference",
    ascending=False
)

# Save feature differences
difference_df.to_csv(
    OUTPUT_DIR / "gmm_segment_differences.csv",
    index=False
)

print("\nTOP 10 FEATURES THAT DIFFER BETWEEN SEGMENTS")
print(difference_df.head(10).round(3).to_string(index=False))

print("\nSEGMENT ANALYSIS COMPLETED!")
print("Segment profiles saved successfully.")
print("Segment differences saved successfully.")
