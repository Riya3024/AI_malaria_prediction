import sqlite3
import pandas as pd
import json
from sklearn.cluster import KMeans

def cluster_patients():
    conn = sqlite3.connect("patients.db")
    df = pd.read_sql(
        "SELECT age, location, risk, environment FROM patient_analysis",
        conn
    )
    conn.close()

    if len(df) < 5:
        return []

    def parse_env(env, key):
        try:
            data = json.loads(env) if isinstance(env, str) else env
            return float(data.get(key, 0))
        except:
            return 0.0

    df["temperature"] = df["environment"].apply(lambda x: parse_env(x, "temperature"))
    df["humidity"] = df["environment"].apply(lambda x: parse_env(x, "humidity"))
    df["mosquito_density"] = df["environment"].apply(lambda x: parse_env(x, "mosquito_density"))

    df["risk_score"] = df["risk"].apply(
        lambda x: 2 if x == "High" else 1 if x == "Medium" else 0
    )

    df = df.dropna(subset=["age", "temperature", "humidity", "mosquito_density", "risk_score"])

    if len(df) < 3:
        return []

    X = df[["age", "temperature", "humidity", "mosquito_density", "risk_score"]]

    n_clusters = min(3, len(df))
    if n_clusters < 1:
        return []

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster"] = model.fit_predict(X)

    # -----------------------------------
    # Add cluster meaning
    # -----------------------------------
    cluster_summary = (
        df.groupby("cluster")[["temperature", "humidity", "mosquito_density", "risk_score"]]
        .mean()
        .reset_index()
    )

    hotspot_cluster = cluster_summary.sort_values(
        ["risk_score", "mosquito_density", "temperature"],
        ascending=False
    ).iloc[0]["cluster"]

    df["cluster_type"] = df["cluster"].apply(
        lambda c: "Hotspot Cluster" if c == hotspot_cluster else "Normal Cluster"
    )

    df["cluster_risk"] = df["cluster"].apply(
        lambda c: "High" if c == hotspot_cluster else "Moderate"
    )

    return df[
        [
            "age",
            "location",
            "temperature",
            "humidity",
            "mosquito_density",
            "risk",
            "cluster",
            "cluster_type",
            "cluster_risk"
        ]
    ].to_dict(orient="records")