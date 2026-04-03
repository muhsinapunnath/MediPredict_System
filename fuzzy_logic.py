import pandas as pd
import numpy as np

# -----------------------------
# Load encoded dataset
# -----------------------------
encoded_df = pd.read_csv("data/encoded_dataset.csv")


# -----------------------------
# Load symptom severity file
# -----------------------------
severity_df = pd.read_csv("data/Symptom-severity_cleaned.csv")
# Create severity dictionary
# symptom -> severity (1 to 5)
severity_dict = dict(
    zip(severity_df['Symptom'], severity_df['weight'])
)

# -----------------------------
# Apply fuzzy weighting
# -----------------------------
fuzzy_df = encoded_df.copy()

symptom_columns = fuzzy_df.columns[:-1]  # exclude Disease column

for symptom in symptom_columns:
    if symptom in severity_dict:
        # Normalize severity to [0, 1]
        fuzzy_value = severity_dict[symptom] / 5.0
        fuzzy_df[symptom] = fuzzy_df[symptom] * fuzzy_value
    else:
        # If symptom severity not found, keep binary value
        fuzzy_df[symptom] = fuzzy_df[symptom] * 1.0

# -----------------------------
# Save fuzzy dataset
# -----------------------------
fuzzy_df.to_csv("data/fuzzy_dataset.csv", index=False)

print("Fuzzy dataset created successfully!")
print("Fuzzy dataset shape:", fuzzy_df.shape)
print(fuzzy_df.head())
