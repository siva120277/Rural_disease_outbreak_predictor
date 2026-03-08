from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware
import os

app = FastAPI(title="Rural Disease Outbreak Predictor API")

# Setup CORS to allow the frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Only for dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained model. If it doesn't exist, we will have a problem.
model_path = os.path.join(os.path.dirname(__file__), "model.joblib")
if os.path.exists(model_path):
    model = joblib.load(model_path)
else:
    model = None
    print("WARNING: model.joblib not found. Please run train.py first.")

class SymptomReport(BaseModel):
    Fever: int
    Cough: int
    Headache: int
    Diarrhea: int
    lat: float
    lng: float

@app.post("/predict")
async def predict_outbreak(report: SymptomReport):
    if model is None:
        return {"error": "Model not loaded on server."}
        
    # Prepare input for model
    input_data = pd.DataFrame([{
        "Fever": report.Fever,
        "Cough": report.Cough,
        "Headache": report.Headache,
        "Diarrhea": report.Diarrhea
    }])
    
    # Predict
    prediction = model.predict(input_data)[0]
    
    risk_level = "High Risk" if prediction == 1 else "Low Risk"
    
    return {
        "risk_level": risk_level,
        "location": {"lat": report.lat, "lng": report.lng},
        "symptoms": {
            "Fever": report.Fever,
            "Cough": report.Cough,
            "Headache": report.Headache,
            "Diarrhea": report.Diarrhea
        }
    }
