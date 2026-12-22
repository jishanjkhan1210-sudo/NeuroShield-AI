from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# Initialize the FastAPI application
app = FastAPI(title="NeuroShield-AI Fraud Detection API")

# Load the pre-trained machine learning models
iso_forest = joblib.load("models/iso_forest.pkl")
xgb_model = joblib.load("models/xgb_fraud_model.pkl")

# Define the input data schema matching the trained model columns
class Transaction(BaseModel):
    transaction_amount: float
    time_since_last_tx: float
    failed_login_attempts: int
    device_trust_score: float
    location_distance_km: float
    is_foreign_ip: int
    is_night_tx: int

@app.get("/")
def home():
    return {"message": "NeuroShield-AI API is running!"}

@app.post("/predict")
def predict_fraud(tx: Transaction):
    # Convert incoming transaction data into a pandas DataFrame
    input_df = pd.DataFrame([tx.model_dump()])
    
    # 1. Calculate the anomaly score using Isolation Forest
    input_df['anomaly_score'] = iso_forest.decision_function(input_df)
    
    # 2. Generate the final prediction and fraud probability using XGBoost
    prediction = int(xgb_model.predict(input_df)[0])
    fraud_prob = float(xgb_model.predict_proba(input_df)[0][1] * 100)
    
    return {
        "is_fraud": bool(prediction == 1),
        "fraud_probability": round(fraud_prob, 2),
        "status": "FRAUD" if prediction == 1 else "SAFE"
    }