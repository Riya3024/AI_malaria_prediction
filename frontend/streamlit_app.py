import json
import requests
import re
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from gtts import gTTS
import tempfile
from streamlit_mic_recorder import speech_to_text

# -------------------------------------------------
# Page config
# -------------------------------------------------
st.set_page_config(
    page_title="Malaria HealthCare AI",
    page_icon="🩺",
    layout="wide"
)

# -------------------------------------------------
# Custom styling
# -------------------------------------------------
st.markdown("""
<style>
    .stApp {
        background:
            linear-gradient(135deg, #f4fbff 0%, #eef8f5 40%, #fdfcff 100%);
        background-attachment: fixed;
        color: #12344d;
    }

    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        max-width: 1250px;
    }

    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        color: #143d59;
        margin-bottom: 0.2rem;
        letter-spacing: -0.5px;
    }

    .sub-title {
        color: #5c7185;
        font-size: 1.05rem;
        margin-bottom: 1.2rem;
    }

    .hero-card {
        background: linear-gradient(135deg, #dff4ff 0%, #f5fffb 100%);
        border: 1px solid rgba(20, 61, 89, 0.08);
        border-radius: 24px;
        padding: 24px;
        box-shadow: 0 10px 28px rgba(16, 24, 40, 0.08);
        margin-bottom: 18px;
    }

    .health-card {
        background: rgba(255,255,255,0.96);
        border: 1px solid rgba(20, 61, 89, 0.08);
        padding: 18px;
        border-radius: 20px;
        box-shadow: 0 6px 22px rgba(16, 24, 40, 0.06);
        margin-bottom: 16px;
    }

    .feature-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8fcff 100%);
        border: 1px solid rgba(20, 61, 89, 0.08);
        border-radius: 20px;
        padding: 18px;
        box-shadow: 0 4px 18px rgba(0,0,0,0.05);
        margin-bottom: 14px;
        min-height: 140px;
    }

    .risk-high {
        background: linear-gradient(90deg, #ffe2e2 0%, #fff2f2 100%);
        color: #a10000;
        padding: 14px 16px;
        border-radius: 14px;
        border-left: 7px solid #e53935;
        font-weight: 700;
        margin: 12px 0;
        box-shadow: 0 4px 12px rgba(229, 57, 53, 0.12);
    }

    .risk-medium {
        background: linear-gradient(90deg, #fff3dc 0%, #fffaf0 100%);
        color: #9a5b00;
        padding: 14px 16px;
        border-radius: 14px;
        border-left: 7px solid #fb8c00;
        font-weight: 700;
        margin: 12px 0;
        box-shadow: 0 4px 12px rgba(251, 140, 0, 0.12);
    }

    .risk-low {
        background: linear-gradient(90deg, #dff5e5 0%, #f3fff6 100%);
        color: #1b5e20;
        padding: 14px 16px;
        border-radius: 14px;
        border-left: 7px solid #43a047;
        font-weight: 700;
        margin: 12px 0;
        box-shadow: 0 4px 12px rgba(67, 160, 71, 0.12);
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #ffffff 0%, #f7fbff 100%);
        border: 1px solid rgba(20, 61, 89, 0.08);
        padding: 12px;
        border-radius: 18px;
        box-shadow: 0 4px 14px rgba(0,0,0,0.05);
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #eef8ff 0%, #f4fbf7 100%);
        border-right: 1px solid rgba(20, 61, 89, 0.08);
    }

    div[data-testid="stButton"] > button {
        background: linear-gradient(135deg, #0ea5e9 0%, #14b8a6 100%);
        color: white;
        border: none;
        border-radius: 14px;
        font-weight: 700;
        padding: 0.6rem 1rem;
        box-shadow: 0 8px 18px rgba(20, 184, 166, 0.25);
        transition: all 0.25s ease;
    }

    div[data-testid="stButton"] > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 12px 24px rgba(14, 165, 233, 0.25);
        filter: brightness(1.03);
    }

    div[data-testid="stDownloadButton"] > button {
        background: linear-gradient(135deg, #7c3aed 0%, #2563eb 100%);
        color: white;
        border: none;
        border-radius: 14px;
        font-weight: 700;
        padding: 0.6rem 1rem;
        box-shadow: 0 8px 18px rgba(37, 99, 235, 0.22);
    }

    .small-muted {
        color: #648197;
        font-size: 0.95rem;
    }

    .badge {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 700;
        background: #e0f2fe;
        color: #075985;
        margin-right: 8px;
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# Session state
# -------------------------------------------------
if "user_profile" not in st.session_state:
    st.session_state.user_profile = None

if "triage_symptoms" not in st.session_state:
    st.session_state.triage_symptoms = ""

if "logged_in_user" not in st.session_state:
    st.session_state.logged_in_user = None

if "last_analysis_result" not in st.session_state:
    st.session_state.last_analysis_result = None

if "chatbot_result" not in st.session_state:
    st.session_state.chatbot_result = None

if "selected_menu" not in st.session_state:
    st.session_state.selected_menu = "Login/Signup"

if "patient_symptoms_text" not in st.session_state:
    st.session_state.patient_symptoms_text = ""

if "last_voice_text" not in st.session_state:
    st.session_state.last_voice_text = ""



# -------------------------------------------------
# Helpers
# -------------------------------------------------
def speak_result(risk, recommendation):
    text = f"Your malaria risk is {risk}. {recommendation}"
    tts = gTTS(text=text, lang="en")
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tts.save(tmp.name)
    return tmp.name


def explain_result(image_prob, symptom_prob, env_prob, temp, humidity, mosquito):
    reasons = []

    if image_prob > 50:
        reasons.append("Blood image shows malaria-like patterns")

    if symptom_prob > 50:
        reasons.append("Symptoms indicate malaria risk")

    if mosquito > 5:
        reasons.append("High mosquito density increases risk")

    if humidity > 60:
        reasons.append("High humidity supports mosquito growth")

    if temp > 30:
        reasons.append("Warm temperature favors malaria spread")

    return reasons

def handle_voice_input(state_key, last_key, label_key):
    voice_text = speech_to_text(
        language="en",
        start_prompt=f"🎤 Speak {label_key}",
        stop_prompt="⏹ Stop",
        just_once=True,
        use_container_width=True,
        key=f"{label_key}_voice"
    )

    if voice_text and voice_text != st.session_state.get(last_key, ""):
        current_text = st.session_state.get(state_key, "").strip()

        if current_text:
            st.session_state[state_key] = current_text + "\n" + voice_text
        else:
            st.session_state[state_key] = voice_text

        st.session_state[last_key] = voice_text

    return st.session_state.get(state_key, "")
def render_page_header(title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="main-title">{title}</div>
            <div class="sub-title">{subtitle}</div>
            <span class="badge">AI Screening</span>
            <span class="badge">Rural Health</span>
            <span class="badge">Malaria Monitoring</span>
        </div>
        """,
        unsafe_allow_html=True
    )

def render_risk_banner(risk: str, message: str):
    if risk == "High":
        st.markdown(f"<div class='risk-high'>⚠ {message}</div>", unsafe_allow_html=True)
    elif risk == "Medium":
        st.markdown(f"<div class='risk-medium'>⚠ {message}</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='risk-low'>✅ {message}</div>", unsafe_allow_html=True)

def render_probability_gauge(probability):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability,
        number={"suffix": "%"},
        title={"text": "Blood Smear Probability"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#0ea5e9"},
            "steps": [
                {"range": [0, 30], "color": "#dff5e5"},
                {"range": [30, 70], "color": "#fff3dc"},
                {"range": [70, 100], "color": "#ffe2e2"},
            ],
            "threshold": {
                "line": {"color": "#143d59", "width": 4},
                "thickness": 0.8,
                "value": probability
            }
        }
    ))

    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=60, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#143d59", "family": "Arial"}
    )

    st.plotly_chart(fig, width="stretch")

def render_pro_risk_meter(value):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"suffix": "%"},
        title={"text": "Malaria Risk Level"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#0ea5e9"},
            "steps": [
                {"range": [0, 30], "color": "#dff5e5"},
                {"range": [30, 60], "color": "#fff3dc"},
                {"range": [60, 100], "color": "#ffe2e2"},
            ]
        }
    ))

    fig.update_layout(
        height=300,
        paper_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(fig, width="stretch")

def render_simple_risk_meter(value):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"suffix": "%"},
        title={"text": "Malaria Risk Meter"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#0ea5e9"},
            "steps": [
                {"range": [0, 30], "color": "#dff5e5"},
                {"range": [30, 60], "color": "#fff3dc"},
                {"range": [60, 100], "color": "#ffe2e2"},
            ]
        }
    ))

    fig.update_layout(
        height=280,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#143d59"}
    )

    st.plotly_chart(fig, width="stretch")


def get_result_reasons(image_prob, symptom_prob, env_prob, mosquito_density, temperature, humidity):
    reasons = []

    if image_prob >= 50:
        reasons.append("Blood image shows possible malaria pattern.")
    else:
        reasons.append("Blood image does not show a strong malaria pattern.")

    if symptom_prob >= 50:
        reasons.append("Symptoms entered look risky for malaria.")
    else:
        reasons.append("Symptoms entered look less risky.")

    if mosquito_density >= 5:
        reasons.append("Mosquito density is high in your area.")

    if temperature >= 35:
        reasons.append("Hot weather may support mosquito growth.")

    if humidity >= 60:
        reasons.append("Humidity is high, which can increase mosquito activity.")

    if env_prob < 40 and mosquito_density < 5:
        reasons.append("Weather-related malaria risk is lower right now.")

    return reasons

# -------------------------------------------------
# Sidebar
# -------------------------------------------------
menu_options = [
    "Login/Signup",
    "Patient Portal",
    "Doctor Portal",
    "Outbreak Overview",
    "Chatbot",
    "Download Report",
    "Patient History",
    "Analytics",
    "Forecast"
]

menu = st.sidebar.selectbox(
    "Menu",
    menu_options,
    index=menu_options.index(st.session_state.selected_menu)
)

st.session_state.selected_menu = menu

st.sidebar.markdown("""
<div style="
    background: linear-gradient(135deg, #0ea5e9 0%, #14b8a6 100%);
    color: white;
    padding: 18px;
    border-radius: 18px;
    margin-bottom: 14px;
    box-shadow: 0 10px 22px rgba(20,184,166,0.22);
">
    <div style="font-size:1.2rem; font-weight:800;">🩺 Malaria HealthCare AI</div>
    <div style="font-size:0.9rem; opacity:0.92;">Smart rural screening and outbreak monitoring</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

if st.session_state.logged_in_user:
    st.sidebar.success(f"Logged in as: {st.session_state.logged_in_user}")
    if st.sidebar.button("Logout", use_container_width=True):
        st.session_state.logged_in_user = None
        st.session_state.triage_symptoms = ""
        st.session_state.last_analysis_result = None
        st.session_state.chatbot_result = None
        st.session_state.selected_menu = "Login/Signup"
        st.rerun()
else:
    st.sidebar.info("Not logged in")

# -------------------------------------------------
# Login / Signup
# -------------------------------------------------
if menu == "Login/Signup":
    render_page_header(
        "🔐 Malaria HealthCare AI",
        "Sign in to access AI-assisted diagnosis, outbreak monitoring, and patient reports."
    )

    st.markdown("""
    <div class="health-card">
        <h3 style="margin-top:0; color:#143d59;">🌿 Smart Malaria Care for Communities</h3>
        <p class="small-muted">
            Screen symptoms, analyze blood smear images, track patient history, and monitor outbreak patterns —
            all in one healthcare platform.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='health-card'>", unsafe_allow_html=True)
        st.markdown("### Login")
        username = st.text_input("Username", key="login_username")
        password = st.text_input("Password", type="password", key="login_password")

        if st.button("Login", width="stretch", key="login_btn"):
            try:
                r = requests.post(
                    "http://127.0.0.1:8000/login",
                    data={"username": username, "password": password}
                )
                result = r.json()

                if result.get("success"):
                    st.session_state.logged_in_user = username

                    # fetch saved profile
                    try:
                        profile_r = requests.get(f"http://127.0.0.1:8000/profile/{username}")
                        profile_data = profile_r.json()

                        if profile_data.get("success"):
                            st.session_state.user_profile = {
                                "age": profile_data.get("age"),
                                "gender": profile_data.get("gender"),
                                "location": profile_data.get("location")
                            }
                        else:
                            st.session_state.user_profile = None

                    except Exception:
                        st.session_state.user_profile = None

                    st.success(f"Welcome back, {username} 👋")

                else:
                    st.error("Invalid credentials")

            except Exception as e:
                st.error(f"Login failed: {e}")

        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='health-card'>", unsafe_allow_html=True)
        st.markdown("### New Patient Signup")
        new_username = st.text_input("Create Username", key="signup_username")
        new_password = st.text_input("Create Password", type="password", key="signup_password")

        if st.button("Signup", use_container_width=True, key="signup_btn"):
            try:
                r = requests.post(
                    "http://127.0.0.1:8000/signup",
                    data={"username": new_username, "password": new_password}
                )
                result = r.json()

                if result.get("success"):
                    st.success("Signup successful! Please login.")
                else:
                    st.error("Signup failed / user already exists")

            except Exception as e:
                st.error(f"Signup failed: {e}")

        st.markdown("</div>", unsafe_allow_html=True)

    f1, f2, f3 = st.columns(3)

    with f1:
        st.markdown("""
        <div class="feature-card">
            <h4 style="margin-top:0;">🩺 AI Diagnosis</h4>
            <p class="small-muted">Upload blood smear images and get malaria probability with heatmap support.</p>
        </div>
        """, unsafe_allow_html=True)

    with f2:
        st.markdown("""
        <div class="feature-card">
            <h4 style="margin-top:0;">📊 Doctor Dashboard</h4>
            <p class="small-muted">Track high-risk patients, monitor records, and identify emerging case patterns.</p>
        </div>
        """, unsafe_allow_html=True)

    with f3:
        st.markdown("""
        <div class="feature-card">
            <h4 style="margin-top:0;">📍 Outbreak Insights</h4>
            <p class="small-muted">View high-risk locations and environmental trends for better rural response planning.</p>
        </div>
        """, unsafe_allow_html=True)
# -------------------------------------------------
# Patient Portal
# -------------------------------------------------
if menu == "Patient Portal":
    if not st.session_state.logged_in_user:
        st.warning("Please login first.")
    else:
        render_page_header(
            "📝 Patient Portal",
            "Fill your details, symptoms, nearby weather conditions, and upload a blood smear image."
        )

        default_symptoms = st.session_state.get("triage_symptoms", "")
        profile = st.session_state.get("user_profile")

        # -----------------------------
        # Patient details
        # -----------------------------
        st.markdown("<div class='health-card'>", unsafe_allow_html=True)
        st.markdown("### 👤 Patient Details")

        # ✅ Initialize ONCE safely
        if "patient_symptoms_text" not in st.session_state:
            st.session_state.patient_symptoms_text = default_symptoms

        if "last_voice_text" not in st.session_state:
            st.session_state.last_voice_text = ""

        # -----------------------------
        # Voice Input
        # -----------------------------
        st.write("You can type symptoms, speak them, or use both.")

        voice_text = speech_to_text(
            language=st.session_state.get("voice_language", "en"),
            start_prompt="🎤 Start Voice Input",
            stop_prompt="⏹ Stop Recording",
            just_once=True,
            use_container_width=True,
            key="patient_voice_input"
        )

        if voice_text and voice_text != st.session_state.last_voice_text:
            current = st.session_state.patient_symptoms_text.strip()

            if current:
                st.session_state.patient_symptoms_text = current + "\n" + voice_text
            else:
                st.session_state.patient_symptoms_text = voice_text

            st.session_state.last_voice_text = voice_text

        # -----------------------------
        # Symptoms UI
        # -----------------------------
        col_sym1, col_sym2 = st.columns([5, 1])

        with col_sym1:
            symptoms = st.text_area(
                "Describe your symptoms",
                key="patient_symptoms_text",
                height=140
            )

        # ✅ FIXED CLEAR BUTTON (NO ERROR)
        def clear_symptoms():
            st.session_state.patient_symptoms_text = ""
            st.session_state.last_voice_text = ""

        with col_sym2:
            st.write("")
            st.write("")
            st.button("Clear", on_click=clear_symptoms, use_container_width=True)

        # -----------------------------
        # PROFILE HANDLING (FIXED SAFE)
        # -----------------------------
        st.markdown("<div class='health-card'>", unsafe_allow_html=True)
        st.markdown("### 👤 Patient Details")

        profile = st.session_state.get("user_profile")

        # -----------------------------
        # IF PROFILE EXISTS
        # -----------------------------
        if profile:
          age = profile.get("age", 30)
          gender = profile.get("gender", "Male")
          location = profile.get("location", "Sitamarhi")

   
          st.success(f"✅ Profile Loaded — Age: {age}, Gender: {gender}, Location: {location}")
          col1, col2 = st.columns([4, 1])
          with col2:
            if st.button("✏ Edit"):
              st.session_state.edit_profile = True

# -----------------------------
# IF FIRST TIME OR EDIT MODE
# -----------------------------
        if not profile or st.session_state.get("edit_profile", False):

         st.warning("⚠ Please fill your details (only once)")

         age = st.number_input("Age", min_value=1, max_value=120, value=30)
         gender = st.selectbox("Gender", ["Male", "Female", "Other"])
         location = st.text_input("Village / Location")

         if st.button("💾 Save Profile", use_container_width=True):

          if not location.strip():
            st.error("Location required")
          else:
            try:
                r = requests.post(
                    "http://127.0.0.1:8000/save_profile",
                    data={
                        "username": st.session_state.logged_in_user,
                        "age": age,
                        "gender": gender,
                        "location": location
                    }
                )

                result = r.json()

                if result.get("success"):
                    st.session_state.user_profile = {
                        "age": age,
                        "gender": gender,
                        "location": location
                    }

                    st.session_state.edit_profile = False
                    st.success("Profile saved successfully ✅")
                    st.rerun()

                else:
                    st.error("Failed to save profile")

            except Exception as e:
                st.error(f"Error: {e}")

        st.markdown("</div>", unsafe_allow_html=True)
        # -----------------------------
        # Weather Section (VOICE SAFE)
        # -----------------------------
        st.markdown("<div class='health-card'>", unsafe_allow_html=True)
        st.markdown("### 🌦 Weather Around You")

        if "weather_text" not in st.session_state:
            st.session_state.weather_text = ""

        if "last_weather_voice" not in st.session_state:
            st.session_state.last_weather_voice = ""

        st.write("Speak like: temperature 32 humidity 70 rainfall 20 mosquito 5")

        weather_voice = speech_to_text(
            language=st.session_state.get("voice_language", "en"),
            start_prompt="🎤 Speak Weather",
            stop_prompt="⏹ Stop",
            just_once=True,
            use_container_width=True,
            key="weather_voice"
        )

        if weather_voice and weather_voice != st.session_state.last_weather_voice:
            st.session_state.weather_text = weather_voice
            st.session_state.last_weather_voice = weather_voice

        weather_text = st.text_area(
            "Weather Input",
            key="weather_text",
            height=100
        )

        # Extract values
        def extract(pattern, text, default):
            match = re.search(pattern, text.lower())
            return float(match.group(1)) if match else default

        temperature = extract(r"temperature (\d+)", weather_text, 32)
        humidity = extract(r"humidity (\d+)", weather_text, 70)
        rainfall = extract(r"rainfall (\d+)", weather_text, 50)
        mosquito_density = int(extract(r"mosquito(?: density)? (\d+)", weather_text, 5))

        c1, c2 = st.columns(2)
        with c1:
            temperature = st.number_input("Temperature (°C)", value=float(temperature))
            humidity = st.number_input("Humidity (%)", value=float(humidity))
        with c2:
            rainfall = st.number_input("Rainfall (mm)", value=float(rainfall))
            mosquito_density = st.slider("Mosquito Density", 0, 100, mosquito_density)

        st.markdown("</div>", unsafe_allow_html=True)

        # -----------------------------
        # Upload
        # -----------------------------
        st.markdown("<div class='health-card'>", unsafe_allow_html=True)
        image_file = st.file_uploader("Upload Blood Smear", type=["png", "jpg", "jpeg"])
        st.markdown("</div>", unsafe_allow_html=True)

        # -----------------------------
        # Analyze
        # -----------------------------
        if st.button("🔍 Check Malaria Risk", use_container_width=True):

         if not image_file:
          st.warning("Upload image")

         elif not symptoms.strip():
          st.warning("Enter symptoms")

         elif not str(location).strip():
           st.warning("Enter location")

         else:
          with st.spinner("Analyzing..."):
            try:
                data = {
                    "username": st.session_state.logged_in_user,
                    "name": st.session_state.logged_in_user,
                    "age": age,
                    "location": location,
                    "symptoms": symptoms,
                    "environment": json.dumps({
                        "temperature": temperature,
                        "humidity": humidity,
                        "rainfall": rainfall,
                        "mosquito_density": mosquito_density,
                        "gender": gender
                    })
                }

                files = {"image": image_file}

                r = requests.post(
                    "http://127.0.0.1:8000/analyze",
                    files=files,
                    data=data
                )

                if r.status_code != 200:
                    st.error(f"Server Error: {r.status_code}")
                    st.write(r.text)

                else:
                    # ✅ GET RESULT
                    result = r.json()

                    # ✅ SAVE FIRST (VERY IMPORTANT)
                    st.session_state.last_analysis_result = result

                    # ----------------------------
                    # SHOW RESULT
                    # ----------------------------
                    if "error" in result:
                        st.error(result["error"])

                    else:
                        st.markdown("## 🩺 Your Result")

                        image_prob = result.get("malaria_probability", 0)
                        symptom_prob = result.get("symptom_probability", 0)
                        env_prob = result.get("environment_probability", 0)
                        final_prob = result.get("final_probability", 0)
                        risk = result.get("risk", "Unknown")
                        recommendation = result.get("recommendation", "")
                        env = result.get("environment", {})

                        temperature_val = env.get("temperature", 0)
                        humidity_val = env.get("humidity", 0)
                        rainfall_val = env.get("rainfall", 0)
                        mosquito_density_val = env.get("mosquito_density", 0)

                        # Risk Banner
                        if risk == "High":
                            st.error("🔴 High Malaria Risk")
                        elif risk == "Medium":
                            st.warning("🟡 Medium Malaria Risk")
                        else:
                            st.success("🟢 Low Malaria Risk")

                        st.markdown("### 🧠 Why this result?")

                        reasons = explain_result(
                          image_prob,
    symptom_prob,
    env_prob,
    temperature_val,
    humidity_val,
    mosquito_density_val
)

                        for r in reasons:
                         st.write(f"• {r}")

                        # Summary
                        col1, col2 = st.columns(2)

                        with col1:
                            st.metric("Final Risk", risk)
                            st.metric("Probability", f"{final_prob}%")

                        with col2:
                            st.write("### Doctor Advice")
                            st.write(recommendation)

                        # Model Outputs
                        c1, c2, c3 = st.columns(3)

                        with c1:
                            st.write("### Blood Image")
                            st.write(f"{image_prob}%")

                        with c2:
                            st.write("### Symptoms")
                            st.write(f"{symptom_prob}%")

                        with c3:
                            st.write("### Weather Risk")
                            st.write(f"{env_prob}%")
                        
                        col1, col2 = st.columns([1,1])
                        #----meter and risk level side by side
                        with col1:
                         render_pro_risk_meter(final_prob)

                        with col2:
                         st.metric("Risk Level", risk)
                         st.metric("Final Probability", f"{final_prob}%")    

                        # Environment
                        st.markdown("### 🌦 Environment")
                        st.write(f"Temperature: {temperature_val} °C")
                        st.write(f"Humidity: {humidity_val} %")
                        st.write(f"Rainfall: {rainfall_val} mm")
                        st.write(f"Mosquito Density: {mosquito_density_val}")

                        # Heatmap
                        if result.get("heatmap"):
                            st.markdown("### 🧪 Blood Image Analysis")
                            st.image(result["heatmap"])

                         # -----------------------------------
                         # What should you do now?
                         # -----------------------------------
                        st.markdown("### 🧭 What should you do now?")

                        if risk == "High":
                         st.error("Immediate Action Required")
                         st.write("• Visit nearest hospital immediately")
                         st.write("• Take malaria blood test urgently")
                         st.write("• Do not ignore fever, chills, vomiting")
                         st.write("• Start treatment as per doctor advice")

                        elif risk == "Medium":
                         st.warning("Monitor Your Health")
                         st.write("• Observe symptoms for next 24–48 hours")
                         st.write("• Drink plenty of water")
                         st.write("• Take rest")
                         st.write("• Visit clinic if fever continues")

                        else:
                         st.success("Stay Safe")
                         st.write("• Currently low risk")
                         st.write("• Continue precautions")
                         st.write("• Monitor if symptoms increase") 

                         # -----------------------------------
                         # Prevention Tips
                         # -----------------------------------
                        st.markdown("### 🌿 Prevention Tips")

                        st.write("• Use mosquito nets while sleeping")
                        st.write("• Avoid stagnant water near your house")
                        st.write("• Wear full sleeve clothes in evening")
                        st.write("• Use mosquito repellent creams")
                        st.write("• Keep surroundings clean and dry")
                        st.write("• Visit doctor if fever lasts more than 2 days")  




                        st.markdown("### 🔊 Voice Summary")

                        audio_file = speak_result(risk, recommendation)
                        st.audio(audio_file)

            except Exception as e:
                st.error(f"Request Failed: {str(e)}")
# -------------------------------------------------
# Doctor Portal
# -------------------------------------------------
if menu == "Doctor Portal":
    render_page_header(
        "👨‍⚕ Doctor Dashboard",
        "Monitor patient records, identify high-risk cases, and review overall malaria trends."
    )

    st.markdown("""
    <div class="health-card">
        <h3 style="margin-top:0;">📌 Clinical Monitoring Center</h3>
        <p class="small-muted">
            Review patient risk levels, identify urgent cases, and use environmental patterns to improve intervention.
        </p>
    </div>
    """, unsafe_allow_html=True)

    try:
        r = requests.get("http://127.0.0.1:8000/patients")
        df = pd.DataFrame(r.json())
    except Exception as e:
        df = pd.DataFrame()
        st.error(f"Failed to load patient data: {e}")

    if not df.empty:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Patients", len(df))
        col2.metric("High Risk Patients", len(df[df["risk"] == "High"]) if "risk" in df.columns else 0)
        col3.metric(
            "Average Malaria Probability",
            f"{df['malaria_probability'].mean():.2f}%" if "malaria_probability" in df.columns else "N/A"
        )

        st.markdown("<div class='health-card'>", unsafe_allow_html=True)
        st.markdown("### All Patient Records")
        st.dataframe(df, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        if "risk" in df.columns:
            st.markdown("<div class='health-card'>", unsafe_allow_html=True)
            st.markdown("### High-Risk Cases")
            high_df = df[df["risk"] == "High"]
            if not high_df.empty:
                st.dataframe(high_df, use_container_width=True)
            else:
                st.success("No high-risk patients at the moment.")
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("No patient data available.")

# -------------------------------------------------
# Outbreak Overview
# -------------------------------------------------
if menu == "Outbreak Overview":
    render_page_header(
        "📍 Outbreak Overview",
        "Review villages or locations with higher malaria case concentration."
    )

    try:
        # ✅ FIXED API (real-time DB aggregation)
        r = requests.get("http://127.0.0.1:8000/location_stats")
        data = r.json()
    except Exception as e:
        data = {"message": f"Error loading outbreak data: {e}"}

    # -------------------------------
    # VALIDATION
    # -------------------------------
    if isinstance(data, dict) and "message" in data:
        st.warning(data["message"])

    elif isinstance(data, list) and len(data) > 0:

        # -------------------------------
        # DATAFRAME CREATION (FIXED)
        # -------------------------------
        df_outbreak = pd.DataFrame(data)

        # Ensure proper column names
        if "location" in df_outbreak.columns:
            df_outbreak.rename(columns={
                "location": "Location",
                "cases": "Cases"
            }, inplace=True)

        # Sort descending
        df_outbreak = df_outbreak.sort_values(by="Cases", ascending=False)

        # -------------------------------
        # METRICS
        # -------------------------------
        total_cases = int(df_outbreak["Cases"].sum())
        top_location = df_outbreak.iloc[0]["Location"]
        top_cases = int(df_outbreak.iloc[0]["Cases"])

        s1, s2, s3 = st.columns(3)
        s1.metric("Tracked Locations", len(df_outbreak))
        s2.metric("Total Cases", total_cases)
        s3.metric("Top Hotspot", f"{top_location} ({top_cases})")

        # -------------------------------
        # UI DISPLAY
        # -------------------------------
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("<div class='health-card'>", unsafe_allow_html=True)
            st.markdown("### High-Risk Locations")
            st.dataframe(df_outbreak, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col2:
            st.markdown("<div class='health-card'>", unsafe_allow_html=True)

            fig = px.bar(
                df_outbreak,
                x="Location",
                y="Cases",
                title="Top Outbreak Locations",
                text="Cases"
            )

            fig.update_traces(textposition="outside")
            fig.update_layout(
                xaxis_title="Location",
                yaxis_title="Cases",
                uniformtext_minsize=8,
                uniformtext_mode='hide'
            )

            st.plotly_chart(fig, use_container_width=True)

            st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.info("No outbreak data available.")

# -------------------------------------------------
# Chatbot
# -------------------------------------------------
if menu == "Chatbot":
    render_page_header(
        "🤖 Symptom Triage Assistant",
        "Get quick malaria-related guidance before proceeding to full blood smear analysis."
    )

    st.markdown("""
    <div class="health-card">
        <h3 style="margin-top:0;">💬 Quick Triage Support</h3>
        <p class="small-muted">
            Describe symptoms in simple words. The assistant will estimate malaria-related risk and suggest next steps.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # -----------------------------
    # Voice + Text Input (NEW)
    # -----------------------------
    if "chatbot_text" not in st.session_state:
        st.session_state.chatbot_text = ""

    if "last_chatbot_voice" not in st.session_state:
        st.session_state.last_chatbot_voice = ""

    st.write("You can type or speak your symptoms (English / Hindi / Tamil).")

    sym = handle_voice_input(
        "chatbot_text",
        "last_chatbot_voice",
        "chatbot"
    )

    sym = st.text_area(
        "Describe your symptoms",
        value=sym,
        key="chatbot_text",
        height=160
    )

    # -----------------------------
    # API Call
    # -----------------------------
    if st.button("Check Symptoms", use_container_width=True):
        with st.spinner("Reviewing symptoms..."):
            try:
                res = requests.post(
                    "http://127.0.0.1:8000/chatbot",
                    params={"symptoms": sym}
                )
                result = res.json()
            except Exception as e:
                result = {
                    "risk_level": "Low",
                    "advice": f"Unable to reach chatbot service: {e}",
                    "recommendation": "Please try again later.",
                    "needs_portal": False
                }

        st.session_state.triage_symptoms = sym
        st.session_state.chatbot_result = result

    # -----------------------------
    # Results Display
    # -----------------------------
    chatbot_result = st.session_state.get("chatbot_result")

    if chatbot_result:
        risk_level = chatbot_result.get("risk_level", "Low")
        advice = chatbot_result.get("advice", "No advice available.")
        recommendation = chatbot_result.get("recommendation", "")
        needs_portal = chatbot_result.get("needs_portal", False)

        if risk_level == "High":
            render_risk_banner("High", advice)
        elif risk_level == "Medium":
            render_risk_banner("Medium", advice)
        else:
            render_risk_banner("Low", advice)

        if recommendation:
            st.info(recommendation)

        matched = chatbot_result.get("matched_symptoms", [])
        score = chatbot_result.get("symptom_score", None)

        with st.expander("Symptom Details"):
            if matched:
                st.write("**Matched Symptoms:**", ", ".join(matched))
            if score is not None:
                st.write("**Symptom Score:**", score)
            st.write(chatbot_result)

        # -----------------------------
        # Continue Button
        # -----------------------------
        if risk_level == "High" or needs_portal:
            if st.button("🩺 Continue to Patient Portal", use_container_width=True, type="primary"):
                st.session_state.selected_menu = "Patient Portal"
                st.rerun()
# -------------------------------------------------
# Download Report
# -------------------------------------------------
if menu == "Download Report":
    render_page_header(
        "📄 Download Patient Report",
        "Download a generated PDF report using the patient analysis record ID."
    )

    patient_id = st.number_input("Enter Patient ID", min_value=1, step=1)

    if st.button("Fetch Report", use_container_width=True):
        try:
            r = requests.get(f"http://127.0.0.1:8000/report/{patient_id}")
            if r.status_code == 200:
                st.download_button(
                    label="⬇ Download PDF Report",
                    data=r.content,
                    file_name=f"patient_{patient_id}_report.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )
            else:
                st.error("Report not found")
        except Exception as e:
            st.error(f"Failed to download report: {e}")

# -------------------------------------------------
# Patient History
# -------------------------------------------------
if menu == "Patient History":
    if not st.session_state.logged_in_user:
        st.warning("Please login first.")
    else:
        render_page_header(
            f"📚 {st.session_state.logged_in_user}'s Medical History",
            "View previous analysis records, heatmaps, and download historical reports."
        )

        try:
            r = requests.get(
                f"http://127.0.0.1:8000/patient_history/{st.session_state.logged_in_user}"
            )
            history = r.json() if r.status_code == 200 else []
        except Exception as e:
            history = []
            st.error(f"Could not fetch patient history: {e}")

        if not history:
            st.info("No records found.")
        else:
            probs = []
            ids = []

            for record in history:
                with st.expander(f"Record ID: {record['id']} | Risk: {record['risk']}"):
                    st.write(f"**Symptoms:** {record['symptoms']}")
                    st.write(f"**Malaria Probability:** {record['malaria_probability']}%")
                    st.write(f"**Environment:** {record['environment']}")

                    if "heatmap" in record and record["heatmap"]:
                        st.image(record["heatmap"], caption="Grad-CAM Heatmap", width=300)

                    ids.append(record["id"])
                    probs.append(record["malaria_probability"])

                    try:
                        pdf_r = requests.get(f"http://127.0.0.1:8000/report/{record['id']}")
                        if pdf_r.status_code == 200:
                            st.download_button(
                                label=f"Download Report for Record {record['id']}",
                                data=pdf_r.content,
                                file_name=f"patient_{record['id']}_report.pdf",
                                mime="application/pdf",
                                key=f"download_history_{record['id']}"
                            )
                    except:
                        st.warning("Could not load report for this record.")

            if ids and probs:
                hist_df = pd.DataFrame({
                    "Record ID": ids,
                    "Malaria Probability": probs
                })
                fig = px.line(
                    hist_df,
                    x="Record ID",
                    y="Malaria Probability",
                    markers=True,
                    title="Malaria Probability Trend"
                )
                st.plotly_chart(fig, use_container_width=True)

# -------------------------------------------------
# Analytics
# -------------------------------------------------
if menu == "Analytics":
    render_page_header(
        "📊 Malaria Analytics Dashboard",
        "Cluster patients and predict malaria risk based on symptoms."
    )

    # =========================================
    # 👥 PATIENT CLUSTERS
    # =========================================
    st.markdown("### 👥 Patient Clusters")

    try:
        r = requests.get("http://127.0.0.1:8000/cluster_patients")
        clusters = r.json()
    except Exception as e:
        clusters = []
        st.error(f"Failed to load cluster data: {e}")

    if clusters:
        df_clusters = pd.DataFrame(clusters)
        st.dataframe(df_clusters, use_container_width=True)

        if "age" in df_clusters.columns and "temperature" in df_clusters.columns:
            fig = px.scatter(
                df_clusters,
                x="age",
                y="temperature",
                color="cluster",
                hover_data=["risk"],
                title="Patient Cluster Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough patient data for clustering.")

    # =========================================
    # 🦟 MALARIA PREDICTION (ADVANCED)
    # =========================================
    st.markdown("### 🦟 Malaria Risk Prediction")

    st.markdown("#### ✔ Select Symptoms")

    c1, c2, c3 = st.columns(3)
    fever = c1.checkbox("Fever")
    chills = c2.checkbox("Chills")
    headache = c3.checkbox("Headache")

    c4, c5, c6 = st.columns(3)
    nausea = c4.checkbox("Nausea")
    vomiting = c5.checkbox("Vomiting")
    fatigue = c6.checkbox("Fatigue")

    c7, c8 = st.columns(2)
    sweating = c7.checkbox("Sweating")
    dizziness = c8.checkbox("Dizziness")

    st.markdown("#### ✍️ Or Type Symptoms")
    typed_input = st.text_area(
        "Enter symptoms (comma separated)",
        placeholder="e.g. fever, chills, headache"
    )

    if st.button("Predict Malaria Risk"):

        # -----------------------------------
        # Combine inputs
        # -----------------------------------
        selected_symptoms = {
            "fever": fever,
            "chills": chills,
            "headache": headache,
            "nausea": nausea,
            "vomiting": vomiting,
            "fatigue": fatigue,
            "sweating": sweating,
            "dizziness": dizziness
        }

        # Convert typed symptoms
        typed_symptoms = []
        if typed_input:
            typed_symptoms = [s.strip().lower() for s in typed_input.split(",")]

        # -----------------------------------
        # Symptom weights (important)
        # -----------------------------------
        weights = {
            "fever": 3,
            "chills": 3,
            "sweating": 3,
            "headache": 2,
            "vomiting": 2,
            "nausea": 2,
            "fatigue": 2,
            "dizziness": 1
        }

        score = 0
        matched = []

        # Checkbox symptoms
        for symptom, val in selected_symptoms.items():
            if val:
                score += weights.get(symptom, 1)
                matched.append(symptom)

        # Typed symptoms
        for symptom in typed_symptoms:
            if symptom in weights:
                score += weights[symptom]
                matched.append(symptom)

        # -----------------------------------
        # Risk Classification
        # -----------------------------------
        if score >= 8:
            risk = "High"
            advice = "⚠️ Strong malaria symptoms. Get tested immediately."
        elif score >= 4:
            risk = "Medium"
            advice = "⚠️ Possible malaria. Monitor symptoms."
        else:
            risk = "Low"
            advice = "🟢 Low risk. Stay hydrated and observe."

        confidence = min((score / 12) * 100, 100)

        # -----------------------------------
        # OUTPUT
        # -----------------------------------
        st.success(f"🦟 Malaria Risk: **{risk}**")
        st.info(f"Confidence: {confidence:.2f}%")

        st.write("### Matched Symptoms:")
        st.write(", ".join(set(matched)) if matched else "None")

        st.warning(advice)




if menu == "Forecast":

    render_page_header(
        "🔮 Malaria Forecast",
        "Predict future malaria outbreak trends using AI"
    )

    try:
        r = requests.get("http://127.0.0.1:8000/forecast")
        data = r.json()

    except Exception as e:
        data = {"error": str(e)}

    if isinstance(data, dict) and "error" in data:
        st.error(data["error"])

    elif isinstance(data, list) and len(data) > 0:

        df_forecast = pd.DataFrame(data)

        # Convert types
        df_forecast["ds"] = df_forecast["ds"].astype(int)

        # -------------------------
        # METRICS
        # -------------------------
        latest = df_forecast.iloc[-1]
        prev = df_forecast.iloc[-2]

        growth = ((latest["yhat"] - prev["yhat"]) / prev["yhat"]) * 100

        c1, c2 = st.columns(2)
        c1.metric("Latest Predicted Cases", int(latest["yhat"]))
        c2.metric("Growth Rate", f"{growth:.2f}%")

        # -------------------------
        # LINE CHART
        # -------------------------
        fig = px.line(
            df_forecast,
            x="ds",
            y="yhat",
            title="Malaria Case Forecast",
            markers=True
        )

        # Add confidence band
        fig.add_traces([
            go.Scatter(
                x=df_forecast["ds"],
                y=df_forecast["yhat_upper"],
                mode='lines',
                name='Upper Bound',
                line=dict(dash='dot')
            ),
            go.Scatter(
                x=df_forecast["ds"],
                y=df_forecast["yhat_lower"],
                mode='lines',
                name='Lower Bound',
                line=dict(dash='dot')
            )
        ])

        st.plotly_chart(fig, use_container_width=True)

        # -------------------------
        # TABLE
        # -------------------------
        st.dataframe(df_forecast, use_container_width=True)

        # -------------------------
        # ALERT
        # -------------------------
        if growth > 10:
            st.error("🚨 Outbreak likely increasing rapidly!")
        elif growth > 0:
            st.warning("⚠️ Cases are increasing.")
        else:
            st.success("🟢 Cases stable or decreasing.")

    else:
        st.info("No forecast data available.")