# app.py
from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np
from fastapi.middleware.cors import CORSMiddleware

# Define input schema
class HouseData(BaseModel):
    area: float
    bedrooms: int
    stories: int
    mainroad: int
    parkings: int

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
with open('mymodel.sav', 'rb') as f:
    model = pickle.load(f)

@app.post("/predict")
def predict_price(data: HouseData):
    # Convert to array for prediction
    features = np.array([[data.area, data.bedrooms, data.stories, data.mainroad, data.parkings]])
    prediction = model.predict(features)
    return {"predicted_price": float(prediction[0])}
