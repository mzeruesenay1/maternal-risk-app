from fastapi import FastAPI # FastAPI framework
from pydantic import BaseModel # describes what input/data shape to expect
import joblib # load saved trained model

# Create app object
app = FastAPI()

# Load the model
model = joblib.load("backend/model/maternal_risk_model.pkl")

# Define inputs
class PatientData(BaseModel):
    Age: int
    SystolicBP: int
    DiastolicBP: int
    BS: float
    BodyTemp: float
    HeartRate: int

@app.post("/predict")
def predict(data: PatientData):
    features = [[
        data.Age, data.SystolicBP, data.DiastolicBP, data.BS, data.BodyTemp, data.HeartRate
    ]]
    
    prediction = model.predict(features)[0]
    return {"prediction": prediction}
   

