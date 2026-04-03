import pandas as pd
import numpy as np
import random

# -----------------------------
# Load cleaned dataset
# -----------------------------
df = pd.read_csv("data/dataset_cleaned.csv")

print("Original shape:", df.shape)
print("Columns:", df.columns)

# -----------------------------
# Identify symptom columns
# -----------------------------
symptom_cols = [col for col in df.columns if col.startswith("Symptom_")]

# -----------------------------
# Extract all unique symptoms
# -----------------------------
all_symptoms = set()

for col in symptom_cols:
    all_symptoms.update(df[col].dropna().unique())

# Remove 'nan' string if present
all_symptoms = [sym for sym in all_symptoms if str(sym) != "nan"]

all_symptoms = sorted(all_symptoms)

print("Total unique symptoms:", len(all_symptoms))

# -----------------------------
# One-hot encode symptoms
# -----------------------------
encoded_rows = []

for _, row in df.iterrows():

    # Get symptoms present in that row
    symptoms_present = set(row[symptom_cols].dropna().values)

    # Create binary encoding
    encoded = [1 if symptom in symptoms_present else 0 for symptom in all_symptoms]

    # 🔥 Add Noise (20% chance remove one active symptom)
    if random.random() < 0.1:
        ones = [i for i, val in enumerate(encoded) if val == 1]
        if ones:
            encoded[random.choice(ones)] = 0

    # Append disease label
    encoded.append(row['Disease'])

    # Store row
    encoded_rows.append(encoded)

# -----------------------------
# Create DataFrame
# -----------------------------
encoded_df = pd.DataFrame(
    encoded_rows,
    columns=all_symptoms + ['Disease']
)

print("Encoded dataset shape:", encoded_df.shape)
print(encoded_df.head())

# -----------------------------
# Save encoded dataset
# -----------------------------
encoded_df.to_csv("data/encoded_dataset.csv", index=False)

print("Encoded dataset saved successfully!")