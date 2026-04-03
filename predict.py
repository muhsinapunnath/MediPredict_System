import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder

# -----------------------------
# Load trained DNN model
# -----------------------------
model = load_model("models/dnn_disease_model.h5")

# -----------------------------
# Load datasets
# -----------------------------
encoded_df = pd.read_csv("data/encoded_dataset.csv")
severity_df = pd.read_csv("data/Symptom-severity_cleaned.csv")
desc_df = pd.read_csv("data/symptom_Description_cleaned.csv")
prec_df = pd.read_csv("data/symptom_precaution_cleaned.csv")

# -----------------------------
# Prepare helpers
# -----------------------------
symptom_columns = encoded_df.columns[:-1]

# Label encoder
le = LabelEncoder()
le.fit(encoded_df['Disease'])

# Severity dictionary
severity_dict = dict(zip(severity_df['Symptom'], severity_df['weight']))

# -----------------------------
# Prediction function
# -----------------------------
def predict_disease(user_symptoms):

    input_vector = np.zeros(len(symptom_columns))

    for symptom in user_symptoms:
        if symptom in symptom_columns:
            idx = symptom_columns.get_loc(symptom)
            sev = severity_dict.get(symptom, 1)
            input_vector[idx] = sev / 5.0

    input_vector = input_vector.reshape(1, -1)

    prediction = model.predict(input_vector)

    predicted_index = np.argmax(prediction[0])
    confidence = float(prediction[0][predicted_index]) * 100

    disease = le.inverse_transform([predicted_index])[0]

    # -----------------------------
    # SAFE MATCHING
    # -----------------------------
    disease_clean = disease.strip().lower()

    desc_df['Disease'] = desc_df['Disease'].str.strip().str.lower()
    prec_df['Disease'] = prec_df['Disease'].str.strip().str.lower()

    desc_match = desc_df[desc_df['Disease'] == disease_clean]
    prec_match = prec_df[prec_df['Disease'] == disease_clean]

    if not desc_match.empty:
        description = str(desc_match.iloc[0]['Description'])
    else:
        description = "Description not available."

    if not prec_match.empty:
        precautions = list(prec_match.iloc[0][1:])
    else:
        precautions = ["No precautions available."]

    return disease, round(confidence, 2), description, precautions 
