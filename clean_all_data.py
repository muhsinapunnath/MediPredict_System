import pandas as pd

print("Starting Data Cleaning Process...\n")

# ---------------------------------------
# 1️⃣ CLEAN MAIN DATASET
# ---------------------------------------
df = pd.read_csv("data/dataset.csv")

# Strip and lowercase disease names
df['Disease'] = df['Disease'].str.strip().str.lower()

# Strip and lowercase symptom columns
symptom_cols = [col for col in df.columns if col.startswith("Symptom_")]

for col in symptom_cols:
    df[col] = df[col].astype(str).str.strip().str.lower()

# Remove duplicates
before = df.shape[0]
df = df.drop_duplicates()
after = df.shape[0]

print(f"Main dataset duplicates removed: {before - after}")

df.to_csv("data/dataset_cleaned.csv", index=False)
print("dataset_cleaned.csv saved successfully\n")


# ---------------------------------------
# 2️⃣ CLEAN DESCRIPTION FILE
# ---------------------------------------
desc = pd.read_csv("data/symptom_Description.csv")

desc['Disease'] = desc['Disease'].str.strip().str.lower()
desc['Description'] = desc['Description'].astype(str).str.strip()

desc.to_csv("data/symptom_Description_cleaned.csv", index=False)
print("symptom_Description_cleaned.csv saved successfully\n")


# ---------------------------------------
# 3️⃣ CLEAN PRECAUTION FILE
# ---------------------------------------
prec = pd.read_csv("data/symptom_precaution.csv")

prec['Disease'] = prec['Disease'].str.strip().str.lower()

# Strip all precaution columns
for col in prec.columns[1:]:
    prec[col] = prec[col].astype(str).str.strip()

prec.to_csv("data/symptom_precaution_cleaned.csv", index=False)
print("symptom_precaution_cleaned.csv saved successfully\n")


# ---------------------------------------
# 4️⃣ CLEAN SEVERITY FILE
# ---------------------------------------
severity = pd.read_csv("data/Symptom-severity.csv")

severity['Symptom'] = severity['Symptom'].str.strip().str.lower()

severity.to_csv("data/Symptom-severity_cleaned.csv", index=False)
print("Symptom-severity_cleaned.csv saved successfully\n")


print("✅ DATA CLEANING COMPLETED SUCCESSFULLY!")