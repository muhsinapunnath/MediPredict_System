import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping   # ✅ NEW

# -----------------------------
# Load fuzzy dataset
# -----------------------------
df = pd.read_csv("data/fuzzy_dataset.csv")

X = df.drop('Disease', axis=1)
y = df['Disease']

# -----------------------------
# Encode target labels
# -----------------------------
le = LabelEncoder()
y_encoded = le.fit_transform(y)

num_classes = len(np.unique(y_encoded))
y_categorical = to_categorical(y_encoded, num_classes)

# -----------------------------
# Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_categorical, test_size=0.15, random_state=42, stratify=y_encoded
)

# -----------------------------
# Build DNN model (Reduced Complexity)
# -----------------------------
model = Sequential([
    Dense(112, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.25),
    Dense(56, activation='relu'),
    Dropout(0.25),
    Dense(num_classes, activation='softmax')
])

# -----------------------------
# Compile model
# -----------------------------
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# ✅ Early Stopping (NEW)
# -----------------------------
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

# -----------------------------
# Train model
# -----------------------------
history = model.fit(
    X_train, y_train,
    epochs=35,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stop],     # ✅ Added here
    verbose=1
)

# -----------------------------
# Evaluate model
# -----------------------------
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

print("DNN Test Accuracy:", accuracy)

# -----------------------------
# Save model
# -----------------------------
model.save("models/dnn_disease_model.h5")

print("DNN model saved successfully!")
