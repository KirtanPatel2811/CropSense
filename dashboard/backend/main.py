"""
CropSense — FastAPI Backend
dashboard/backend/main.py
"""

import sys
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from dashboard.backend.predictor import get_predictor

app = FastAPI(title="CropSense API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend
frontend_dir = Path(__file__).parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")


class PredictRequest(BaseModel):
    lat: float = Field(..., ge=20.0, le=25.0, description="Latitude (Gujarat range)")
    lon: float = Field(..., ge=68.0, le=75.0, description="Longitude (Gujarat range)")


@app.get("/")
async def root():
    index = frontend_dir / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "CropSense API running!"}


@app.get("/health")
async def health():
    return {"status": "ok", "model": "CropSense v1.0"}


@app.post("/predict")
async def predict(req: PredictRequest):
    try:
        predictor = get_predictor()
        result = predictor.predict(req.lat, req.lon)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/info")
async def model_info():
    return {
        "model": "CropSense CNN-LSTM Fusion",
        "parameters": "1,373,894",
        "accuracy": "92.76%",
        "f1_score": "0.9189",
        "r2": "0.5984",
        "classes": ["Stressed", "Moderate", "Healthy"],
        "coverage": "Gujarat, India",
        "data_sources": ["Sentinel-2", "Open-Meteo", "ISRIC SoilGrids"],
    }
