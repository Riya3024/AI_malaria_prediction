from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import sqlite3, json, io, base64, os
import torch
from torchvision import models, transforms
from torch import nn
from PIL import Image
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from risk_model import predict
from clustering import cluster_patients
from outbreak_model import detect_outbreak
from timeseries_model import forecast_outbreak
import cv2


# ---------------------------
# FastAPI app
# ---------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# ---------------------------
# Database
# ---------------------------
conn = sqlite3.connect("patients.db", check_same_thread=False)
cursor = conn.cursor()

# Patient profile table
cursor.execute("""
CREATE TABLE IF NOT EXISTS patient_profile (
    username TEXT PRIMARY KEY,
    age INTEGER,
    gender TEXT,
    location TEXT
)
""")
conn.commit()

# Add missing gender column for old DBs
try:
    cursor.execute("ALTER TABLE patient_profile ADD COLUMN gender TEXT")
    conn.commit()
except:
    pass

# Users table

cursor.execute("""
CREATE TABLE IF NOT EXISTS user_profiles (
    username TEXT PRIMARY KEY,
    age INTEGER,
    gender TEXT,
    location TEXT
)
""")
conn.commit()


cursor.execute("""
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE,
    password TEXT
)
""")

# Patient analysis table
cursor.execute("""
CREATE TABLE IF NOT EXISTS patient_analysis (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT,
    name TEXT,
    age INTEGER,
    gender TEXT,
    location TEXT,
    symptoms TEXT,
    malaria_probability REAL,
    risk TEXT,
    environment TEXT,
    heatmap BLOB
)
""")
conn.commit()

# Add missing gender column for old DBs
try:
    cursor.execute("ALTER TABLE patient_analysis ADD COLUMN gender TEXT")
    conn.commit()
except:
    pass




def parse_symptoms(symptom_text, features):
    symptom_text = symptom_text.lower()

    symptom_dict = {}
    for feature in features:
        symptom_dict[feature] = 1 if feature in symptom_text else 0

    return symptom_dict
# ---------------------------
# CNN Model
# ---------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("malaria_cnn.pth", map_location=device))
model.eval()
model.to(device)

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# ---------------------------
# Grad-CAM
# ---------------------------
def generate_gradcam(img_tensor, model):
    model.eval()

    img_tensor = img_tensor.clone().detach().requires_grad_(True)
    output = model(img_tensor)
    pred_class = output.argmax(dim=1).item()

    loss = output[:, pred_class]
    loss.backward()

    gradients = img_tensor.grad
    if gradients is None:
        raise Exception("Gradients not found")

    heatmap = gradients.mean(dim=1).squeeze().detach().cpu().numpy()
    heatmap = np.maximum(heatmap, 0)

    if heatmap.max() != 0:
        heatmap /= heatmap.max()

    heatmap = cv2.resize(heatmap, (128, 128))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    return Image.fromarray(heatmap)

# ---------------------------
# Signup / Login
# ---------------------------
@app.post("/signup")
def signup(username: str = Form(...), password: str = Form(...)):
    try:
        cursor.execute(
            "INSERT INTO users (username, password) VALUES (?, ?)",
            (username, password)
        )
        conn.commit()
        return {"success": True}
    except:
        return {"success": False, "message": "Username already exists"}

@app.post("/login")
def login(username: str = Form(...), password: str = Form(...)):
    cursor.execute(
        "SELECT * FROM users WHERE username=? AND password=?",
        (username, password)
    )
    user = cursor.fetchone()
    return {"success": bool(user)}

# ---------------------------
# Chatbot
# ---------------------------
# ---------------------------
# Chatbot Symptom Triage
# ---------------------------
@app.post("/chatbot")
def chatbot(symptoms: str = Query(...)):

    symptom_text = symptoms.lower()

    # malaria-related symptoms
    malaria_symptoms = {
        "fever": 3,
        "chills": 3,
        "vomiting": 2,
        "headache": 2,
        "fatigue": 2,
        "body ache": 2,
        "weakness": 2,
        "nausea": 2,
        "sweating": 2,
        "dizziness": 1
    }

    matched = []
    score = 0

    for s, weight in malaria_symptoms.items():
        if s in symptom_text:
            matched.append(s)
            score += weight

    # -----------------------
    # Risk classification
    # -----------------------
    if score >= 6:
        risk_level = "High"
        advice = "Symptoms strongly suggest possible malaria infection."
        recommendation = "You should immediately proceed to blood smear analysis and consult a doctor."
        needs_portal = True

    elif score >= 3:
        risk_level = "Medium"
        advice = "Some symptoms are associated with malaria."
        recommendation = "Monitor symptoms closely and consider running the malaria screening test."
        needs_portal = False

    else:
        risk_level = "Low"
        advice = "Symptoms currently appear low risk for malaria."
        recommendation = "Stay hydrated and monitor your health."
        needs_portal = False

    return {
        "risk_level": risk_level,
        "advice": advice,
        "recommendation": recommendation,
        "matched_symptoms": matched,
        "symptom_score": score,
        "needs_portal": needs_portal
    }
# ---------------------------
# Analyze Blood Smear + Risk
# ---------------------------
@app.post("/analyze")
async def analyze(
    image: UploadFile = File(...),
    username: str = Form(...),
    name: str = Form(...),
    age: int = Form(...),
    location: str = Form(...),
    symptoms: str = Form(...),
    environment: str = Form("{}")
):
    try:
        # -----------------------------
        # 1. CLEAN INPUT
        # -----------------------------
        location = location.strip().lower()

        # -----------------------------
        # 2. IMAGE PROCESSING
        # -----------------------------
        try:
            image_bytes = await image.read()
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            img_tensor = transform(img).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(img_tensor)
                prob = torch.softmax(outputs, dim=1)
                malaria_prob = prob[0, 1].item()
        except Exception as e:
            return {"error": f"Image processing failed: {str(e)}"}

        # -----------------------------
        # 3. HEATMAP (OPTIONAL)
        # -----------------------------
        try:
            heatmap_img = generate_gradcam(img_tensor, model)
            buf = io.BytesIO()
            heatmap_img.save(buf, format="PNG")
            heatmap_bytes = buf.getvalue()

            heatmap_b64 = "data:image/png;base64," + base64.b64encode(heatmap_bytes).decode()
        except:
            heatmap_b64 = None
            heatmap_bytes = None

        # -----------------------------
        # 4. ENVIRONMENT PARSE
        # -----------------------------
        try:
            env_dict = json.loads(environment) if environment else {}
        except:
            env_dict = {}

        temperature = float(env_dict.get("temperature", 0))
        humidity = float(env_dict.get("humidity", 0))
        rainfall = float(env_dict.get("rainfall", 0))
        mosquito_density = float(env_dict.get("mosquito_density", 0))
        gender = env_dict.get("gender", "Male")

        # -----------------------------
        # 5. SYMPTOM PROCESSING
        # -----------------------------
        symptom_text = symptoms.lower()

        symptom_input = {
            "fever": 1 if "fever" in symptom_text else 0,
            "headache": 1 if "headache" in symptom_text else 0,
            "nausea": 1 if "nausea" in symptom_text else 0
        }

        try:
            symptom_result = predict(symptom_input)
            symptom_prob = symptom_result.get("probability", 50)
        except:
            symptom_prob = 50

        # -----------------------------
        # 6. ENVIRONMENT SCORE
        # -----------------------------
        env_score = 0

        if mosquito_density > 5:
            env_score += 0.35
        elif mosquito_density > 3:
            env_score += 0.2

        if temperature > 38:
            env_score += 0.2
        elif temperature > 30:
            env_score += 0.1

        if humidity > 75:
            env_score += 0.15
        elif humidity > 60:
            env_score += 0.08

        if rainfall > 100:
            env_score += 0.15
        elif rainfall > 50:
            env_score += 0.08

        env_score = min(env_score, 1.0)

        # -----------------------------
        # 7. FINAL SCORE
        # -----------------------------
        image_score = malaria_prob
        symptom_score = (symptom_prob or 0) / 100.0

        final_score = (
            image_score * 0.5 +
            symptom_score * 0.3 +
            env_score * 0.2
        )

        # -----------------------------
        # 8. RISK LEVEL
        # -----------------------------
        if final_score >= 0.6:
            risk = "High"
        elif final_score >= 0.35:
            risk = "Medium"
        else:
            risk = "Low"

        # -----------------------------
        # 9. RECOMMENDATION
        # -----------------------------
        if risk == "High":
            recommendation = "Visit doctor immediately and take malaria test."
        elif risk == "Medium":
            recommendation = "Monitor symptoms and visit clinic if needed."
        else:
            recommendation = "Low risk. Maintain precautions."

        # -----------------------------
        # 10. SAVE TO DB (SAFE)
        # -----------------------------
        try:
            env_dict["gender"] = gender

            cursor.execute("""
                INSERT INTO patient_analysis
                (username, name, age, gender, location, symptoms, malaria_probability, risk, environment, heatmap)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                username,
                name,
                age,
                gender,
                location,
                symptoms,
                malaria_prob,
                risk,
                json.dumps(env_dict),
                heatmap_bytes
            ))
            conn.commit()
        except Exception as e:
            print("DB ERROR:", e)

        # -----------------------------
        # 11. FINAL RESPONSE (IMPORTANT)
        # -----------------------------
        return {
            "name": name,
            "age": age,
            "gender": gender,
            "location": location,
            "symptoms": symptoms,
            "malaria_probability": round(image_score * 100, 2),
            "symptom_probability": round(symptom_score * 100, 2),
            "environment_probability": round(env_score * 100, 2),
            "final_probability": round(final_score * 100, 2),
            "risk": risk,
            "recommendation": recommendation,
            "environment": {
                "temperature": temperature,
                "humidity": humidity,
                "rainfall": rainfall,
                "mosquito_density": mosquito_density,
                "gender": gender
            },
            "heatmap": heatmap_b64
        }

    except Exception as e:
        return {"error": f"Unexpected error: {str(e)}"}



# ---------------------------
# Patient Records
# ---------------------------
@app.get("/patients")
def get_patients():
    cursor.execute("""
        SELECT username, name, age, gender, location, symptoms, malaria_probability, risk, environment
        FROM patient_analysis
    """)
    rows = cursor.fetchall()

    patients = []
    for row in rows:
        username, name, age, gender, location, symptoms, prob, risk, env_json = row
        try:
            env = json.loads(env_json) if env_json else {}
        except:
            env = {}

        patients.append({
            "username": username,
            "name": name,
            "age": age,
            "gender": gender,
            "location": location,
            "symptoms": symptoms,
            "malaria_probability": round(prob * 100, 2),
            "risk": risk,
            "temperature": env.get("temperature"),
            "humidity": env.get("humidity"),
            "rainfall": env.get("rainfall"),
            "mosquito_density": env.get("mosquito_density")
        })
    return patients

@app.get("/patients_with_location")
def get_patients_with_location():
    cursor.execute("""
        SELECT username, name, age, gender, location, symptoms, malaria_probability, risk, environment
        FROM patient_analysis
    """)
    rows = cursor.fetchall()

    patients = []
    for row in rows:
        username, name, age, gender, location, symptoms, prob, risk, env_json = row
        try:
            env = json.loads(env_json) if env_json else {}
        except:
            env = {}

        patients.append({
            "username": username,
            "name": name,
            "age": age,
            "gender": gender,
            "location": location,
            "symptoms": symptoms,
            "malaria_probability": round(prob * 100, 2),
            "risk": risk,
            "latitude": env.get("latitude"),
            "longitude": env.get("longitude")
        })
    return patients

# ---------------------------
# Generate PDF Report
# ---------------------------
@app.get("/report/{patient_id}")
def generate_report(patient_id: int):
    cursor.execute("""
        SELECT username, name, age, gender, location, symptoms, malaria_probability, risk, environment, heatmap
        FROM patient_analysis
        WHERE id=?
    """, (patient_id,))
    row = cursor.fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="Patient not found")

    username, name, age, gender, location, symptoms, malaria_prob, risk, env_json, heatmap_bytes = row
    env = json.loads(env_json) if env_json else {}

    pdf_buffer = io.BytesIO()
    c = canvas.Canvas(pdf_buffer, pagesize=A4)
    width, height = A4

    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, f"Malaria Patient Report: {name}")

    c.setFont("Helvetica", 12)
    c.drawString(50, height - 100, f"Username: {username}")
    c.drawString(50, height - 120, f"Age: {age}")
    c.drawString(200, height - 120, f"Gender: {gender}")
    c.drawString(50, height - 140, f"Location: {location}")
    c.drawString(50, height - 160, f"Symptoms: {symptoms}")
    c.drawString(50, height - 180, f"Malaria Probability: {malaria_prob * 100:.2f}%")
    c.drawString(50, height - 200, f"Risk Level: {risk}")
    c.drawString(50, height - 220, f"Environmental Factors: {env}")

    if heatmap_bytes:
        heatmap_img = ImageReader(io.BytesIO(heatmap_bytes))
        c.drawImage(heatmap_img, 50, height - 450, width=400, height=200)

    c.showPage()
    c.save()
    pdf_buffer.seek(0)

    os.makedirs("reports", exist_ok=True)
    pdf_path = f"reports/patient_{patient_id}.pdf"
    with open(pdf_path, "wb") as f:
        f.write(pdf_buffer.read())

    return FileResponse(
        pdf_path,
        filename=f"patient_{patient_id}_report.pdf",
        media_type="application/pdf"
    )

# ---------------------------
# Patient History Endpoint
# ---------------------------
@app.get("/patient_history/{username}")
def patient_history(username: str):
    cursor.execute("""
        SELECT id, name, age, gender, location, symptoms, malaria_probability, risk, environment
        FROM patient_analysis
        WHERE username=?
        ORDER BY id DESC
    """, (username,))
    rows = cursor.fetchall()

    history = []
    for row in rows:
        id_, name, age, gender, location, symptoms, prob, risk, env_json = row
        env = json.loads(env_json) if env_json else {}

        cursor.execute("SELECT heatmap FROM patient_analysis WHERE id=?", (id_,))
        heatmap_bytes = cursor.fetchone()[0]

        heatmap_b64 = None
        if heatmap_bytes:
            heatmap_b64 = "data:image/png;base64," + base64.b64encode(heatmap_bytes).decode()

        history.append({
            "id": id_,
            "name": name,
            "age": age,
            "gender": gender,
            "location": location,
            "symptoms": symptoms,
            "malaria_probability": round(prob * 100, 2),
            "risk": risk,
            "environment": env,
            "heatmap": heatmap_b64
        })
    return history

# -------- Symptom prediction endpoint ----------
@app.post("/predict")
def predict_symptoms(symptoms: dict):
    result = predict(symptoms)
    return JSONResponse(content=result)

# -------- Patient clustering endpoint ----------
@app.get("/cluster_patients")
def get_patient_clusters():
    result = cluster_patients()
    return JSONResponse(content=result)

# -------- Outbreak detection endpoint ----------
@app.get("/outbreak")
def get_outbreak():
    result = detect_outbreak()
    return JSONResponse(content=result)

# ---------------------------
# Save / Get Profile
# ---------------------------

    

       
@app.get("/profile/{username}")
def get_profile(username: str):
    try:
        cursor.execute("""
            SELECT age, gender, location
            FROM user_profiles
            WHERE username = ?
        """, (username,))

        row = cursor.fetchone()

        if row:
            return {
                "success": True,
                "age": row[0],
                "gender": row[1],
                "location": row[2]
            }
        else:
            return {"success": False}

    except Exception as e:
        return {"success": False, "error": str(e)}


@app.get("/location_stats")
def location_stats():
    cursor.execute("SELECT location, COUNT(*) FROM patient_analysis GROUP BY location")
    return [{"location": r[0], "cases": r[1]} for r in cursor.fetchall()]

@app.get("/high_risk_locations")
def high_risk():
    cursor.execute("SELECT location, COUNT(*) FROM patient_analysis WHERE risk='High' GROUP BY location")
    return [{"location": r[0], "cases": r[1]} for r in cursor.fetchall()]



# ---------------------------
# FORECAST API
# ---------------------------


@app.get("/forecast")
def get_forecast():
    try:
        forecast = forecast_outbreak()

        # Return only important columns
        result = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(10)

        # Convert to JSON
        data = result.to_dict(orient="records")

        # Format date
        for row in data:
            row["ds"] = row["ds"].strftime("%Y")

        return JSONResponse(content=data)

    except Exception as e:
        return {"error": str(e)}
    
@app.post("/save_profile")
def save_profile(
    username: str = Form(...),
    age: int = Form(...),
    gender: str = Form(...),
    location: str = Form(...)
):
    try:
        print("Saving profile:", username, age, gender, location)

        cursor.execute("""
            INSERT OR REPLACE INTO user_profiles (username, age, gender, location)
            VALUES (?, ?, ?, ?)
        """, (username, age, gender, location))

        conn.commit()

        return {"success": True}

    except Exception as e:
        print("SAVE PROFILE ERROR:", e)
        return {"success": False, "error": str(e)}