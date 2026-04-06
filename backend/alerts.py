import requests
import datetime

WEBHOOK = "http://localhost:5678/webhook/malaria"


def send_alert(data):

    payload = {
        "event": "HIGH_RISK_PATIENT",
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "data": data
    }

    try:

        response = requests.post(
            WEBHOOK,
            json=payload,
            timeout=5
        )

        if response.status_code == 200:
            print("Alert sent to n8n")

        else:
            print("Alert failed:", response.status_code)

    except Exception as e:

        print("n8n not running:", e)