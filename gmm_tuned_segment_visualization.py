
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 50)
print("TUNED GMM SEGMENT VISUALIZATION")
print("=" * 50)

# Load segment sizes
data = pd.read_csv(
    "outputs/gmm_tuned_segmented_consumers.csv"
)

# Calculate number of consumers in each segment
segment_counts = data["Segment"].value_counts().sort_index()

# Create bar chart
plt.figure(figsize=(10, 6))

segment_counts.plot(kind="bar")

plt.title("Tuned GMM Consumer Segment Distribution")
plt.xlabel("Consumer Segment")
plt.ylabel("Number of Consumers")

plt.xticks(rotation=0)

# Add values on bars
for i, value in enumerate(segment_counts):
    plt.text(i, value, str(value), ha="center", va="bottom")

plt.tight_layout()

# Save graph
plt.savefig(
    "outputs/gmm_tuned_segment_distribution.png",
    dpi=300
)

# Display graph
plt.show()

print("\nGraph created successfully!")
print("Output: outputs/gmm_tuned_segment_distribution.png")
