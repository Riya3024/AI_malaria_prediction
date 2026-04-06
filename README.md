# 🩺 Malaria Healthcare AI

An AI-powered web application for **malaria risk prediction**, combining **blood smear image analysis**, **symptoms**, and **environmental conditions** to assist early diagnosis and rural healthcare monitoring.

---

## 🚀 Features

* 🧪 **Blood Smear Analysis** (Deep Learning)
* 🤖 **Symptom-Based Risk Prediction**
* 🌦 **Environmental Risk Calculation**
* 📊 **Final Malaria Risk Score**
* 👤 **Patient Profile Management**
* 👨‍⚕️ **Doctor Dashboard**
* 📍 **Outbreak Monitoring by Location**
* 🎤 **Voice Input Support**
* 🔊 **Voice Output (AI Recommendations)**

---

## 🧠 Tech Stack

* **Frontend:** Streamlit
* **Backend:** FastAPI
* **ML Model:** PyTorch
* **Database:** SQLite
* **Visualization:** Plotly

---

## 📂 Project Structure

```
malaria-ai/
│
├── backend/
│   ├── main.py
│   ├── database.db
│   └── reports/
│
├── frontend/
│   └── streamlit_app.py
│
├── datasets/
├── uploads/
├── requirements.txt
└── README.md


## ⚙️ Installation

### 1️⃣ Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/malaria-ai.git
cd malaria-ai


### 2️⃣ Create Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/Mac
.venv\Scripts\activate      # Windows


### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt


## ▶️ Run the Application

### 🔹 Start Backend (FastAPI)

```bash
uvicorn backend.main:app --reload
```

👉 API Docs:
http://127.0.0.1:8000/docs


### 🔹 Start Frontend (Streamlit)

```bash
streamlit run frontend/streamlit_app.py


## 🧪 How It Works

1. Upload **blood smear image**
2. Enter **symptoms**
3. Provide **weather/environment data**
4. AI calculates:

   * Image probability
   * Symptom probability
   * Environmental risk
5. Final malaria risk is generated



## 📊 Output Example

* Malaria Probability: 72%
* Symptom Risk: 65%
* Environmental Risk: 40%
* Final Risk: **Medium**



## 📌 Future Improvements

* 🌍 Real-time weather API integration
* 📱 Mobile app version
* ☁️ Cloud deployment
* 🧬 Improved ML model accuracy
* 🏥 Hospital integration



## ⚠️ Disclaimer

This project is for **educational and research purposes only**.
It is **not a replacement for professional medical diagnosis**.


## 👩‍💻 Author

**Riya Kumari**
AI & Healthcare Enthusiast



