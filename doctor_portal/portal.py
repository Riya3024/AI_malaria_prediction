import streamlit as st
import pandas as pd
import sqlite3
import requests

st.set_page_config(page_title="Malaria AI Dashboard",layout="wide")

st.title("🦟 Malaria AI Surveillance System")

menu = st.sidebar.selectbox(
"Menu",
[
"Doctor Portal",
"Add Patient",
"Image Detection",
"AI Chatbot",
"Forecast",
"Outbreak Monitor"
]
)

# database connection
conn = sqlite3.connect("malaria.db")

# -----------------------------
# Doctor Portal
# -----------------------------

if menu == "Doctor Portal":

    st.header("👨‍⚕ Patient Records")

    df = pd.read_sql("SELECT * FROM patients", conn)

    st.dataframe(df)

    st.subheader("High Risk Patients")

    high = df[df["risk"]=="High"]

    st.dataframe(high)

# -----------------------------
# Add Patient
# -----------------------------

if menu == "Add Patient":

    st.header("Add New Patient")

    name = st.text_input("Name")

    age = st.number_input("Age")

    location = st.text_input("Village")

    symptoms = st.text_area("Symptoms")

    if st.button("Submit"):

        data = {
        "name":name,
        "age":age,
        "location":location,
        "symptoms":symptoms
        }

        st.success("Patient added")

# -----------------------------
# Image Detection
# -----------------------------

if menu == "Image Detection":

    st.header("🧫 Malaria Blood Smear Detection")

    img = st.file_uploader("Upload Blood Smear Image")

    if img:

        files={"file":img}

        res = requests.post(
        "http://localhost:8000/detect",
        files=files
        )

        st.write(res.json())

# -----------------------------
# Chatbot
# -----------------------------

if menu == "AI Chatbot":

    st.header("🤖 Symptom Triage Chatbot")

    text = st.text_input("Describe symptoms")

    if st.button("Analyze"):

        res = requests.post(
        "http://localhost:8000/chatbot",
        params={"symptoms":text}
        )

        st.write(res.json())

# -----------------------------
# Forecast
# -----------------------------

if menu == "Forecast":

    st.header("📈 Future Malaria Prediction")

    res = requests.get("http://localhost:8000/prediction")

    data = pd.DataFrame(res.json())

    st.line_chart(data["yhat"])

# -----------------------------
# Outbreak Monitor
# -----------------------------

if menu == "Outbreak Monitor":

    st.header("📍 Outbreak Monitoring")

    df = pd.read_sql("SELECT location,count(*) as cases FROM patients GROUP BY location",conn)

    st.map(df)