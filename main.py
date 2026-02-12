from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Model and Encoders
try:
    model = joblib.load('model.joblib')
    encoders = joblib.load('encoders.joblib')
    print("Model and Encoders loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    encoders = None

class PredictionRequest(BaseModel):
    Distance: int
    Weather: str
    Day: str
    Time_of_Day: str
    Train_Type: str
    Congestion: str

@app.get("/")
def read_root():
    return {"message": "Train Delay Prediction API is running!"}

@app.post("/predict")
def predict_delay(data: PredictionRequest):
    if not model or not encoders:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        # Prepare input data
        input_data = pd.DataFrame([data.dict()])
        
        # Apply Encoders
        for col, encoder in encoders.items():
            # Handle unknown categories gracefully if possible, or error
            if col == 'weather':
                if data.Weather not in encoder.classes_:
                     raise HTTPException(status_code=400, detail=f"Invalid Weather: {data.Weather}")
                input_data['Weather'] = encoder.transform([data.Weather])
            elif col == 'day':
                if data.Day not in encoder.classes_:
                     raise HTTPException(status_code=400, detail=f"Invalid Day: {data.Day}")
                input_data['Day'] = encoder.transform([data.Day])
            elif col == 'time':
                if data.Time_of_Day not in encoder.classes_:
                     raise HTTPException(status_code=400, detail=f"Invalid Time_of_Day: {data.Time_of_Day}")
                input_data['Time_of_Day'] = encoder.transform([data.Time_of_Day])
            elif col == 'train_type':
                if data.Train_Type not in encoder.classes_:
                     raise HTTPException(status_code=400, detail=f"Invalid Train_Type: {data.Train_Type}")
                input_data['Train_Type'] = encoder.transform([data.Train_Type])
            elif col == 'congestion':
                 if data.Congestion not in encoder.classes_:
                     raise HTTPException(status_code=400, detail=f"Invalid Congestion: {data.Congestion}")
                 input_data['Congestion'] = encoder.transform([data.Congestion])

        # Predict
        prediction = model.predict(input_data)[0]
        
        return {
            "predicted_delay_minutes": int(prediction),
            "status": "On Time" if prediction < 15 else "Delayed"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
