import pandas as pd
from prophet import Prophet
import os
import re

# ---------------------------
# CLEAN FUNCTION
# ---------------------------
def clean_cases(value):
    try:
        # Extract first number only
        numbers = re.findall(r"\d+", str(value))
        return float(numbers[0]) if numbers else 0
    except:
        return 0


# ---------------------------
# FORECAST FUNCTION
# ---------------------------
def forecast_outbreak():

    # Get correct path
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    ROOT_DIR = os.path.dirname(BASE_DIR)

    csv_path = os.path.join(ROOT_DIR, "datasets", "malaria.csv")

    # Load data
    df = pd.read_csv(csv_path)
    df.dropna(inplace=True)

    # Select columns
    df = df[["Year", "No. of cases"]]

    # ✅ CLEAN DATA (VERY IMPORTANT)
    df["No. of cases"] = df["No. of cases"].apply(clean_cases)

    # Rename for Prophet
    df.rename(columns={
        "Year": "ds",
        "No. of cases": "y"
    }, inplace=True)

    # Convert year → datetime
    df["ds"] = pd.to_datetime(df["ds"], format="%Y")

    # Train model
    model = Prophet()
    model.fit(df)

    # Predict next 5 years
    future = model.make_future_dataframe(periods=5, freq="Y")
    forecast = model.predict(future)

    return forecast