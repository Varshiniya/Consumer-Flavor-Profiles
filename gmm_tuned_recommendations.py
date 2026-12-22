import pandas as pd

print("=" * 50)
print("TUNED GMM FOOD PRODUCT RECOMMENDATIONS")
print("=" * 50)

# Load tuned segment profiles
profiles = pd.read_csv(
    "outputs/gmm_tuned_segment_profiles.csv",
    index_col="Segment"
)

recommendations = []

# Calculate average preference across the five segments
smooth_mean = profiles["Texture_Smooth_Affinity"].mean()
crunchy_mean = profiles["Texture_Crunchy_Affinity"].mean()
vegan_mean = profiles["Vegan_Propensity_Score"].mean()
organic_mean = profiles["Organic_Purchase_Ratio"].mean()
novel_mean = profiles["Novel_Flavor_Adoption_Rate"].mean()

for segment in profiles.index:

    profile = profiles.loc[segment]
    products = []

    # Smooth texture
    if profile["Texture_Smooth_Affinity"] > smooth_mean:
        products.append("Smooth-texture food products")

    # Crunchy texture
    if profile["Texture_Crunchy_Affinity"] > crunchy_mean:
        products.append("Crunchy-texture food products")

    # Vegan preference
    if profile["Vegan_Propensity_Score"] > vegan_mean:
        products.append("Vegan food products")

    # Organic preference
    if profile["Organic_Purchase_Ratio"] > organic_mean:
        products.append("Organic food products")

    # Novel flavor adoption
    if profile["Novel_Flavor_Adoption_Rate"] > novel_mean:
        products.append("Innovative flavor food products")

    # Gluten-free preference
    if profile["Gluten_Free_Preference"] >= 0.5:
        products.append("Gluten-free food products")

    if not products:
        products.append("Balanced flavor food products")

    recommendations.append({
        "Segment": segment,
        "Recommended_Food_Products": ", ".join(products)
    })

# Convert to DataFrame
recommendation_df = pd.DataFrame(recommendations)

# Save output
recommendation_df.to_csv(
    "outputs/gmm_tuned_food_product_recommendations.csv",
    index=False
)

print("\nFOOD PRODUCT RECOMMENDATIONS:\n")
print(recommendation_df.to_string(index=False))

print("\nRecommendations generated successfully!")
print(
    "Output: outputs/gmm_tuned_food_product_recommendations.csv"
)