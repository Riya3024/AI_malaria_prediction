import joblib
import pandas as pd
import os

# -----------------------------
# Load model and features
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "models", "symptom_model.pkl"))
features = joblib.load(os.path.join(BASE_DIR, "models", "symptom_features.pkl"))



def predict(symptom_data):

    row = {}

    for feature in features:
        row[feature] = symptom_data.get(feature, 0)

    input_df = pd.DataFrame([row])
    input_df = input_df[features]

    pred = model.predict(input_df)[0]

    # ✅ FIX HERE
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(input_df)[0][1]   # 👈 FIXED
        prob = round(prob * 100, 2)
    else:
        prob = None

    return {
        "prediction": int(pred),
        "probability": prob
    }