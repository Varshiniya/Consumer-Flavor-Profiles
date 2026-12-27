
import pandas as pd
from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

# Load existing GMM segment profiles
profiles = pd.read_csv(
    OUTPUT_DIR / "gmm_segment_profiles.csv",
    index_col=0
)

# Generate product opportunities
recommendations = []

for segment, row in profiles.iterrows():

    opportunities = []

    if row["Vegan_Propensity_Score"] >= 0.5:
        opportunities.append("Plant-based food products")

    if row["Calorie_Consciousness_Index"] >= 5:
        opportunities.append("Low-calorie food products")

    if row["Organic_Purchase_Ratio"] >= 0.5:
        opportunities.append("Organic food products")

    if row["Gluten_Free_Preference"] >= 0.15:
        opportunities.append("Gluten-free food products")

    if row["Texture_Crunchy_Affinity"] >= 5:
        opportunities.append("Crunchy-texture food products")

    if row["Texture_Smooth_Affinity"] >= 5:
        opportunities.append("Smooth-texture food products")

    if row["Novel_Flavor_Adoption_Rate"] >= 5:
        opportunities.append("Innovative flavour products")

    recommendations.append({
        "Segment": segment,
        "Consumer_Count": int(
            pd.read_csv(
                OUTPUT_DIR / "gmm_segmented_consumers.csv"
            )["Segment"].value_counts().get(segment, 0)
        ),
        "Potential_Opportunities": ", ".join(opportunities)
    })

# Save recommendation results
result = pd.DataFrame(recommendations)

result.to_csv(
    OUTPUT_DIR / "food_product_recommendations.csv",
    index=False
)

print("\nFOOD PRODUCT OPPORTUNITY RECOMMENDATIONS")
print(result.to_string(index=False))

print("\nFOOD PRODUCT RECOMMENDATIONS COMPLETED!")
