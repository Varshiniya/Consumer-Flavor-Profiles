
# ==========================================
# CONSUMER FLAVOR PROFILE ANALYSIS
# Step 1: Load and Explore Dataset
# ==========================================

import pandas as pd
from pathlib import Path

# Get the project folder location
PROJECT_DIR = Path(__file__).resolve().parent

# Dataset file location
DATASET_PATH = PROJECT_DIR / "dataset" / "Consumer_Flavor_Profiles.csv"

# Check whether dataset exists
if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at: {DATASET_PATH}"
    )

# Load dataset
df = pd.read_csv(DATASET_PATH)

print("\n===================================")
print("CONSUMER FLAVOR PROFILE ANALYSIS")
print("===================================")

# Display first five records
print("\nFIRST FIVE RECORDS")
print(df.head())

# Dataset dimensions
print("\nDATASET SHAPE")
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

# Column information
print("\nDATASET INFORMATION")
df.info()

# Missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# Column names
print("\nDATASET COLUMN NAMES")
for column in df.columns:
    print(column)

print("\nDATASET EXPLORATION COMPLETED!")


# ==========================================
# STEP 2: DATA PREPROCESSING
# ==========================================

print("\n===================================")
print("DATA PREPROCESSING")
print("===================================")

# Separate Consumer ID from preference data
if "Consumer_ID" in df.columns:
    consumer_ids = df["Consumer_ID"]
    features = df.drop(columns=["Consumer_ID"])
else:
    consumer_ids = None
    features = df.copy()

# Select numerical preference features
features = features.select_dtypes(include=["number"])

# Check the selected features
print("\nNUMBER OF PREFERENCE FEATURES:")
print(features.shape[1])

print("\nSELECTED FEATURES:")
print(features.columns.tolist())

# Check missing values after feature selection
print("\nMISSING VALUES IN FEATURES:")
print(features.isnull().sum().sum())

# Standardize the preference features
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# Display standardized data
print("\nSTANDARDIZED DATA SHAPE:")
print(scaled_features.shape)

print("\nFIRST FIVE STANDARDIZED RECORDS:")
print(scaled_features[:5])

print("\nDATA PREPROCESSING COMPLETED!")
