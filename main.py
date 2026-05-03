from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.responses import FileResponse
import joblib
import pandas as pd

app = FastAPI()

# Load model
model = joblib.load("loan_model_compressed.pkl")

# Schema input
class LoanData(BaseModel):
    loan_amnt: float
    term: int
    int_rate: float
    installment: float
    emp_length: int
    home_ownership: str
    annual_inc: float
    verification_status: str
    purpose: str
    dti: float
    revol_util: float

@app.get("/")
def home():
    return FileResponse("index.html")

@app.post("/predict")
def predict(data: LoanData):
    try:
        input_dict = data.dict()
        input_df = pd.DataFrame([input_dict])

        # Mapping (PHẢI giống lúc train)
        home_map = {"RENT": 2, "MORTGAGE": 0, "OWN": 1, "ANY": 3}
        verify_map = {"Verified": 2, "Source Verified": 1, "Not Verified": 0}
        purpose_map = {
            "debt_consolidation": 1, 
            "credit_card": 0, 
            "home_improvement": 2, 
            "major_purchase": 3, 
            "small_business": 5, 
            "other": 4
        }

        input_df['home_ownership'] = input_df['home_ownership'].map(home_map).fillna(0)
        input_df['verification_status'] = input_df['verification_status'].map(verify_map).fillna(0)
        input_df['purpose'] = input_df['purpose'].map(purpose_map).fillna(0)

        # Đúng thứ tự cột
        correct_order = [
            'loan_amnt', 'term', 'int_rate', 'installment', 'emp_length', 
            'home_ownership', 'annual_inc', 'verification_status', 
            'purpose', 'dti', 'revol_util'
        ]
        input_df = input_df[correct_order]

        # Predict
        prediction = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0]

        good_prob = float(proba[1]) * 100
        bad_prob = float(proba[0]) * 100

        print("Prediction:", prediction)
        print("Good %:", good_prob, "| Bad %:", bad_prob)

        # FIX LABEL: 1 = GoodLoan
        if int(prediction) == 1:
            result = "GoodLoan"
        else:
            result = "BadLoan"

        return {
            "prediction": result,
            "good_prob": round(good_prob, 2),
            "bad_prob": round(bad_prob, 2)
        }

    except Exception as e:
        print("❌ ERROR:", str(e))
        return {"prediction": "Lỗi hệ thống"}