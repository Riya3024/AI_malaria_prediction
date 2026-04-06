import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# -----------------------------
# Paths
# -----------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
csv_path = os.path.join(PROJECT_ROOT, "datasets", "malaria-symptoms1.csv")

model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(model_dir, exist_ok=True)

model_path = os.path.join(model_dir, "symptom_model.pkl")

print("CSV path:", csv_path)

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv(csv_path)

print("Dataset loaded:", df.shape)

# -----------------------------
# Target column
# -----------------------------
target = "Recommended_Medication"

# -----------------------------
# Convert text columns to numbers
# -----------------------------
label_encoder = LabelEncoder()

for col in df.columns:
    if df[col].dtype == object:
        df[col] = label_encoder.fit_transform(df[col].astype(str))

# -----------------------------
# Features and target
# -----------------------------
X = df.drop(columns=[target])
y = df[target]

# -----------------------------
# Train test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Train model
# -----------------------------
model = RandomForestClassifier(n_estimators=100)

model.fit(X_train, y_train)

# -----------------------------
# Accuracy
# -----------------------------
pred = model.predict(X_test)

acc = accuracy_score(y_test, pred)

print("Model Accuracy:", acc)

# -----------------------------
# Save model
# -----------------------------
joblib.dump(model, model_path)

print("Model saved to:", model_path)

import joblib

# Save model
joblib.dump(model, model_path)

# Save feature list
feature_list = list(X.columns)

joblib.dump(feature_list, os.path.join(model_dir, "symptom_features.pkl"))

print("Model saved:", model_path)
print("Feature list saved:", os.path.join(model_dir, "symptom_features.pkl"))