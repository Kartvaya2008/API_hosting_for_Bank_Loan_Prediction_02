
from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI(title="Bank Loan Prediction API")

model = joblib.load("loan_model.pkl")

columns = [
    "no_of_dependents",
    "education",
    "self_employed",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value"
]

@app.get("/")
def home():
    return {"message": "Loan Prediction API running"}

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])
    df = df[columns]

    prediction = model.predict(df)[0]
    result = "Approved" if prediction == 1 else "Rejected"

    return {"prediction": result}
