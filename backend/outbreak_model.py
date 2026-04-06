import sqlite3
import pandas as pd
import json
from sklearn.cluster import KMeans

def detect_outbreak():
    conn = sqlite3.connect("patients.db")
    df = pd.read_sql("SELECT location, risk, environment FROM patient_analysis", conn)
    conn.close()

    if len(df) < 5:
        return {"message": "Not enough data"}

    # extract temperature from environment json
    def get_temperature(env):
        try:
            data = json.loads(env) if isinstance(env, str) else env
            return float(data.get("temperature", 0))
        except:
            return 0.0

    df["temperature"] = df["environment"].apply(get_temperature)

    # convert risk to numeric
    df["risk_score"] = df["risk"].apply(
        lambda x: 2 if x == "High" else 1 if x == "Medium" else 0
    )

    # remove missing or invalid rows
    df = df.dropna(subset=["location", "temperature", "risk_score"])

    if len(df) < 3:
        return {"message": "Not enough valid outbreak data"}

    X = df[["temperature", "risk_score"]]

    n_clusters = min(3, len(df))
    if n_clusters < 1:
        return {"message": "Not enough data"}

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster"] = model.fit_predict(X)

    cluster_risk = df.groupby("cluster")["risk_score"].mean()

    if cluster_risk.empty:
        return {"message": "No outbreak detected"}

    high_cluster = cluster_risk.idxmax()
    outbreak_locations = df[df["cluster"] == high_cluster]["location"].value_counts()

    if outbreak_locations.empty:
        return {"message": "No outbreak detected"}

    return outbreak_locations.head(3).to_dict()