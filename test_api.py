import requests
import sys

try:
    response = requests.post(
        "http://127.0.0.1:8000/predict",
        json={
            "Distance": 500,
            "Weather": "Rainy",
            "Day": "Monday",
            "Time_of_Day": "Morning",
            "Train_Type": "Express",
            "Congestion": "High"
        }
    )
    if response.status_code == 200:
        print("API Test Passed!")
        print("Response:", response.json())
    else:
        print(f"API Test Failed with status {response.status_code}: {response.text}")
        sys.exit(1)
except Exception as e:
    print(f"Connection Error: {e}")
    sys.exit(1)
