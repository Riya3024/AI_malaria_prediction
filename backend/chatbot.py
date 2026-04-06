def triage(text):

    text=text.lower()

    if "fever" in text and "chills" in text:

        return {
        "risk":"High",
        "advice":"Possible malaria. Seek medical test."
        }

    if "headache" in text:

        return {
        "risk":"Medium",
        "advice":"Monitor symptoms"
        }
def triage(text):

    text = text.lower()

    # symptom flags
    fever = "fever" in text
    chills = "chills" in text
    headache = "headache" in text
    vomiting = "vomit" in text or "vomiting" in text
    fatigue = "fatigue" in text or "tired" in text
    body_ache = "body ache" in text or "muscle pain" in text

    # HIGH RISK
    if fever and chills and headache:
        return {
            "risk": "High",
            "disease": "Possible Malaria",
            "advice": "High risk symptoms detected. Get a blood smear test immediately and consult a doctor."
        }

    if fever and vomiting and fatigue:
        return {
            "risk": "High",
            "disease": "Severe Fever Infection",
            "advice": "Possible severe infection. Seek medical attention."
        }

    # MEDIUM RISK
    if fever and headache:
        return {
            "risk": "Medium",
            "disease": "Fever Infection",
            "advice": "Monitor temperature and take rest. If symptoms persist, consult a doctor."
        }

    if headache and fatigue:
        return {
            "risk": "Medium",
            "disease": "Possible Viral Infection",
            "advice": "Stay hydrated and monitor symptoms."
        }

    # LOW RISK
    return {
        "risk": "Low",
        "disease": "Low Risk",
        "advice": "Symptoms appear mild. Rest and monitor health."
    }
    return {
    "risk":"Low",
    "advice":"Low probability"
    }