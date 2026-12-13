from datetime import datetime
from typing import Literal

import joblib
import pandas as pd
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.dataset import add_date_features
from src.model import NoShowMLP

app = FastAPI(title="No-Show Predictor API")

# Allow browser requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load once, when the server starts
prep = joblib.load("outputs/preprocess.joblib")
ckpt = torch.load("outputs/model.pt", map_location="cpu")
model = NoShowMLP(ckpt["n_features"])
model.load_state_dict(ckpt["state_dict"])
model.eval()

Flag = Literal[0, 1]


class PatientInput(BaseModel):
    gender: Literal["F", "M"]
    age: int = Field(ge=0, le=120)
    neighbourhood: str
    scheduled_day: datetime
    appointment_day: datetime
    scholarship: Flag
    hypertension: Flag
    diabetes: Flag
    alcoholism: Flag
    handicap: int = Field(ge=0, le=4)
    sms_received: Flag


@app.get("/")
def home():
    return {"message": "API is running"}


@app.post("/predict")
def predict(data: PatientInput):
    # Same column names as the training CSV
    row = pd.DataFrame([{
        "Gender": data.gender,
        "ScheduledDay": data.scheduled_day,
        "AppointmentDay": data.appointment_day,
        "Age": data.age,
        "Neighbourhood": data.neighbourhood,
        "Scholarship": data.scholarship,
        "Hipertension": data.hypertension,
        "Diabetes": data.diabetes,
        "Alcoholism": data.alcoholism,
        "Handcap": data.handicap,
        "SMS_received": data.sms_received,
    }])
    X = pd.get_dummies(add_date_features(row), columns=["Gender", "Neighbourhood"])
    X = X.reindex(columns=prep["feature_names"], fill_value=0)
    X = prep["scaler"].transform(X.to_numpy(dtype="float32"))

    with torch.no_grad():
        risk = torch.sigmoid(model(torch.tensor(X, dtype=torch.float32))).item()

    return {"risk_score": round(risk, 3)}