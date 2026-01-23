from fastapi import FastAPI
import joblib
from pydantic import BaseModel, Field
import pandas as pd
from config.config import MODEL_PATH

def load_model(path: str):
    return joblib.load(path)
# Load model avant une fois 
model = load_model(MODEL_PATH)

app = FastAPI(title="Winequality prediction")


class InputFeatures(BaseModel):
    fixed_acidity: float = Field(alias="fixed acidity")
    volatile_acidity: float = Field(alias="volatile acidity")
    citric_acid: float = Field(alias="citric acid")
    residual_sugar: float = Field(alias="residual sugar")
    chlorides: float
    free_sulfur_dioxide: float = Field(alias="free sulfur dioxide")
    total_sulfur_dioxide: float = Field(alias="total sulfur dioxide")
    density: float
    pH: float
    sulphates: float
    alcohol: float

    class Config:
        populate_by_name = True

@app.get("/")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(features: InputFeatures):
    input_df = pd.DataFrame([features.dict()])
    input_df.columns = [c.replace("_", " ") for c in input_df.columns]
    prediction = model.predict(input_df)[0]
    return {"quality": int(round(prediction))}

