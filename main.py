from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'random_forest_model.joblib')

try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    raise RuntimeError(f"Model tidak ditemukan di: {MODEL_PATH}")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"], 
)

PROVINSI = [
    'Bengkulu', 'Jambi', 'Lampung', 'Riau',
    'Sumatera Barat', 'Sumatera Selatan', 'Sumatera Utara'
]
PROVINSI_SUMATERA = ["Aceh"] + PROVINSI
PROVINSI_SUMATERA.sort()

class InputData(BaseModel):
    tahun: int
    curah_hujan: float
    suhu_rata2: float
    luas_panen: float
    nama_provinsi: str
    kelembapan: float


@app.get("/")
def home():
    return {"status": "Backend Panen Padi is running!", "service": "Render"}

@app.post("/predict")
def predict_panen(data: InputData):
    input_dict = {
        'Tahun': [data.tahun], 
        'Curah hujan': [data.curah_hujan],
        'Kelembapan': [data.kelembapan],
        'Suhu rata-rata': [data.suhu_rata2],
        'Luas Panen': [data.luas_panen]
    }

    for provinsi in PROVINSI_SUMATERA:
        input_dict[f'Provinsi_{provinsi}'] = [1 if data.nama_provinsi == provinsi else 0]

    input_df = pd.DataFrame(input_dict)

    expected_columns = [
        'Tahun', 'Luas Panen', 'Curah hujan', 'Kelembapan', 'Suhu rata-rata',
        'Provinsi_Bengkulu', 'Provinsi_Jambi', 'Provinsi_Lampung', 'Provinsi_Riau',
        'Provinsi_Sumatera Barat', 'Provinsi_Sumatera Selatan', 'Provinsi_Sumatera Utara'
    ]
    input_df = input_df.reindex(columns=expected_columns, fill_value=0)

    try:
        prediksi = model.predict(input_df)[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {e}")

    return {"prediksi_panen": round(prediksi, 2)}

@app.get("/provinces")
def get_provinces():
    return {"provinces": PROVINSI_SUMATERA}