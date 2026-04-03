from flask import Flask, render_template, request, redirect, url_for
from predict import predict_disease
import pandas as pd
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

# --------------------------------
# Create Flask App
# --------------------------------
app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///medipredict.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
class PredictionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    disease = db.Column(db.String(100))
    confidence = db.Column(db.Float)
    symptoms = db.Column(db.Text)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

# --------------------------------
# Load symptom list
# --------------------------------
encoded_df = pd.read_csv("data/encoded_dataset.csv")
symptoms = list(encoded_df.columns[:-1])

# --------------------------------
# Dummy Doctor Data
# --------------------------------
base_doctors = [
    {"name": "Dr. Arun Kumar", "specialization": "General Physician", "phone": "9876543210"},
    {"name": "Dr. Meena Rao", "specialization": "Neurologist", "phone": "9123456780"},
    {"name": "Dr. Ravi Sharma", "specialization": "Cardiologist", "phone": "9988776655"},
    {"name": "Dr. Priya Nair", "specialization": "Dermatologist", "phone": "9090909090"},
    {"name": "Dr. Sanjay Menon", "specialization": "Orthopedic", "phone": "9887766554"},
    {"name": "Dr. Ajay Nair", "specialization": "Gastroenterologist", "phone": "9787878787"}

]

# --------------------------------
# Disease → Specialization Mapping
# --------------------------------
def get_specialization(disease):

    disease = disease.strip().lower()

    neuro_keywords = ["paralysis", "migraine", "vertigo"]
    cardio_keywords = ["heart", "hypertension"]
    gastro_keywords = ["gerd", "ulcer", "gastro"]
    derm_keywords = ["psoriasis", "fungal", "acne", "impetigo"]
    ortho_keywords = ["arthritis", "spondylosis", "osteoporosis"]

    if any(word in disease for word in neuro_keywords):
        return "Neurologist"

    elif any(word in disease for word in cardio_keywords):
        return "Cardiologist"

    elif any(word in disease for word in gastro_keywords):
        return "Gastroenterologist"

    elif any(word in disease for word in derm_keywords):
        return "Dermatologist"

    elif any(word in disease for word in ortho_keywords):
        return "Orthopedic"

    else:
        return "General Physician"

# --------------------------------
# Login Page
# --------------------------------
@app.route('/')
def login_page():
    return render_template("login.html")

@app.route('/login', methods=['POST'])
def login():
    return redirect(url_for('home'))

# --------------------------------
# Home Page
# --------------------------------
@app.route('/home')
def home():
    return render_template("home.html")

# --------------------------------
# Prediction UI
# --------------------------------
@app.route('/predict-ui')
def predict_ui():
    return render_template("predict.html", symptoms=symptoms)

# --------------------------------
# Prediction Logic
# --------------------------------
@app.route('/predict', methods=['POST'])
def predict():

    checkbox_symptoms = request.form.getlist('symptoms_checkbox')
    text_input = request.form.get('symptoms_text', '')

    # Process text symptoms
    text_symptoms = [
        s.strip().lower().replace(' ', '_')
        for s in text_input.split(',')
        if s.strip()
    ]

    selected_symptoms = list(set(checkbox_symptoms + text_symptoms))

    # Minimum symptom validation
    if len(selected_symptoms) < 3:
        return render_template(
            "predict.html",
            symptoms=symptoms,
            error="Please select or enter at least three symptoms."
        )

    # Call prediction function
    disease, confidence, description, precautions = predict_disease(selected_symptoms)

    specialization = get_specialization(disease)

    return render_template(
        "result.html",
        disease=disease,
        confidence=confidence,
        description=description,
        precautions=precautions,
        specialization=specialization
    )

# --------------------------------
# Doctor Page
# --------------------------------
@app.route('/doctor')
def doctor():

    spec = request.args.get("spec")

    if spec:
        doctors = [d for d in base_doctors if d["specialization"] == spec]
        title = f"Nearby {spec}"
    else:
        doctors = base_doctors
        title = "Nearby Doctors"

    return render_template(
        "doctor.html",
        doctors=doctors,
        title=title
    )

# --------------------------------
# Run App
# --------------------------------
if __name__ == '__main__':
    app.run(debug=True)
