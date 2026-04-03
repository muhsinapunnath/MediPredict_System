import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tensorflow.keras.models import load_model

# -----------------------------
# Load fuzzy dataset
# -----------------------------
df = pd.read_csv("data/fuzzy_dataset.csv")

X = df.drop('Disease', axis=1)
y = df['Disease']

# -----------------------------
# Encode true labels
# -----------------------------
le = LabelEncoder()
y_true = le.fit_transform(y)

# -----------------------------
# Load trained DNN model
# -----------------------------
model = load_model("models/dnn_disease_model.h5")

# -----------------------------
# Predict probabilities
# -----------------------------
y_prob = model.predict(X)
y_pred = np.argmax(y_prob, axis=1)

# -----------------------------
# 1️⃣ Accuracy
# -----------------------------
accuracy = accuracy_score(y_true, y_pred)
print("\nDNN Accuracy:")
print(accuracy)

# -----------------------------
# 2️⃣ Precision, Recall, F1-score
# -----------------------------
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=le.classes_))

# -----------------------------
# 3️⃣ Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_true, y_pred)
print("\nConfusion Matrix:")
print(cm)

# -----------------------------
# 4️⃣ Top-3 Accuracy (IMPORTANT)
# -----------------------------
top3_correct = 0

for i in range(len(y_true)):
    top3 = np.argsort(y_prob[i])[-3:]
    if y_true[i] in top3:
        top3_correct += 1

top3_accuracy = top3_correct / len(y_true)

print("\nTop-3 Accuracy:")
print(top3_accuracy)

print("\nEvaluation completed successfully!")
