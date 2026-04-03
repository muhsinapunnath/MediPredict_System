import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# -----------------------------
# Load fuzzy dataset
# -----------------------------
df = pd.read_csv("data/fuzzy_dataset.csv")

# -----------------------------
# Split features and target
# -----------------------------
X = df.drop('Disease', axis=1)
y = df['Disease']

# Encode target labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# -----------------------------
# KNN MODEL
# -----------------------------
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

y_pred_knn = knn.predict(X_test)

knn_acc = accuracy_score(y_test, y_pred_knn)

print("KNN Accuracy:", knn_acc)
print("KNN Classification Report:\n", classification_report(y_test, y_pred_knn))

# -----------------------------
# LOGISTIC REGRESSION MODEL
# -----------------------------
lr = LogisticRegression(max_iter=2000)
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

lr_acc = accuracy_score(y_test, y_pred_lr)

print("\nLogistic Regression Accuracy:", lr_acc)
print("Logistic Regression Classification Report:\n",
      classification_report(y_test, y_pred_lr))
