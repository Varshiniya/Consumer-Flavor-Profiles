import pandas as pd

print("=" * 50)
print("TUNED GMM SEGMENT DIFFERENCES")
print("=" * 50)

# Load segment profiles
profiles = pd.read_csv(
    "outputs/gmm_tuned_segment_profiles.csv",
    index_col="Segment"
)

# Calculate maximum and minimum average for each feature
max_values = profiles.max()
min_values = profiles.min()

max_segments = profiles.idxmax()
min_segments = profiles.idxmin()

# Calculate differences
differences = pd.DataFrame({
    "Maximum_Average": max_values,
    "Segment_with_Max": max_segments,
    "Minimum_Average": min_values,
    "Segment_with_Min": min_segments,
    "Difference": max_values - min_values
})

# Sort features by difference
differences = differences.sort_values(
    by="Difference",
    ascending=False
)

# Save output
differences.to_csv(
    "outputs/gmm_tuned_segment_differences.csv"
)

print("\nTOP 10 MOST DIFFERENT FEATURES:\n")
print(differences.head(10))

print("\nSegment difference analysis completed!")
print("Output: outputs/gmm_tuned_segment_differences.csv")