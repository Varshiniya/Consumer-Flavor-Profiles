
import pandas as pd

print("=" * 50)
print("TUNED GMM SEGMENT ANALYSIS")
print("=" * 50)

# Load tuned segmented dataset
data = pd.read_csv(
    "outputs/gmm_tuned_segmented_consumers.csv"
)

# Select numerical features
features = data.drop(
    columns=["Consumer_ID", "Segment"]
)

# Calculate average feature values for each segment
segment_profiles = data.groupby("Segment")[features.columns].mean()

# Save segment profiles
segment_profiles.to_csv(
    "outputs/gmm_tuned_segment_profiles.csv"
)

print("\nSEGMENT PROFILES:")
print(segment_profiles)

# Calculate segment sizes
segment_sizes = data["Segment"].value_counts().sort_index()

print("\nSEGMENT DISTRIBUTION:")
print(segment_sizes)

# Save segment sizes
segment_sizes.to_csv(
    "outputs/gmm_tuned_segment_sizes.csv",
    header=["Number_of_Consumers"]
)

print("\nSegment analysis completed successfully!")

print("Created files:")
print("outputs/gmm_tuned_segment_profiles.csv")
print("outputs/gmm_tuned_segment_sizes.csv")
