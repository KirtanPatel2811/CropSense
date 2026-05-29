# 🌾 CropSense — AI-Powered Crop Health Monitoring System

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-red.svg)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136-green.svg)](https://fastapi.tiangolo.com)
[![Accuracy](https://img.shields.io/badge/Accuracy-92.76%25-brightgreen.svg)]()
[![F1 Score](https://img.shields.io/badge/F1_Score-0.919-brightgreen.svg)]()

> A deep learning system for satellite-based crop health monitoring over Gujarat, India.
> Fuses Sentinel-2 satellite imagery, weather time series, and soil properties using a
> CNN-LSTM architecture to detect crop stress weeks before visible damage occurs.

---

## 🎯 Overview

CropSense is a full-stack AI system that:
- Downloads and processes **real Sentinel-2 satellite imagery** via Google Earth Engine
- Fuses **multi-spectral imagery + weather + soil** in a single deep learning model
- Classifies crop health into **Stressed / Moderate / Healthy** with **92.76% accuracy**
- Provides a **live web dashboard** where farmers and agri-officers can click any field
  on a map and get instant crop health analysis with actionable recommendations

---

## 🏗️ Architecture

```
Sentinel-2 (B, T, 16, 64, 64) ──► TemporalCNNEncoder ──► (B, T, 256)
                                                                    │
                                                               LSTMBranch ──► (B, 256)
                                                                    │
Weather    (B, T, 30, 15)     ──────────────────────────────────── │         │
                                                                              ├──► FusionHead
Soil       (B, 8)             ──► SoilMLP ──► (B, 64) ────────────────────── │
                                                                    ▼
                                                     Health Score (0-1) + Stress Class (0/1/2)
```

### Model Components
| Component | Architecture | Parameters |
|---|---|---|
| CNN Encoder | ResNet-style, shared across T | 887K |
| LSTM Branch | Bi-LSTM + Temporal Attention | 1.2M |
| Soil MLP | 3-layer MLP | 2.5K |
| Fusion Head | Multi-task (regression + classification) | 124K |
| **Total** | **CNN-LSTM Fusion** | **1.37M** |

---

## 📊 Results

| Metric | Value |
|---|---|
| Accuracy (3-class) | **92.76%** |
| F1 Score (macro) | **0.919** |
| R² (health score) | **0.598** |
| RMSE | **0.054** |
| MAE | **0.022** |

Training data: **2511 samples** | Validation: **538** | Test: **539**
Coverage: **Full Gujarat, India** | Resolution: **100m** | Period: **2023**

---

## 🗂️ Project Structure

```
CropSense/
├── config/
│   └── config.yaml              # Central configuration
├── data_pipeline/
│   ├── gee_sentinel2.py         # GEE Sentinel-2 data pipeline
│   ├── gee_download.py          # Direct download (no Drive needed)
│   ├── gee_direct_download.py   # geemap-based downloader
│   ├── weather_pipeline.py      # Open-Meteo weather data
│   ├── soil_pipeline.py         # ISRIC SoilGrids data
│   └── dataset_assembler.py     # Multi-modal dataset builder
├── models/
│   ├── cnn_encoder.py           # Temporal CNN encoder
│   ├── lstm_branch.py           # Bi-LSTM + attention branch
│   ├── fusion_model.py          # Full fusion model + loss
│   └── train.py                 # Training pipeline (MLflow)
├── dashboard/
│   ├── backend/
│   │   ├── main.py              # FastAPI server
│   │   └── predictor.py         # Inference pipeline
│   └── frontend/
│       └── index.html           # Leaflet.js dashboard
├── utils/
│   └── helpers.py               # Shared utilities
└── requirements.txt
```

---

## 🚀 Quick Start

### 1. Clone & Setup Environment
```bash
git clone https://github.com/YOUR_USERNAME/CropSense.git
cd CropSense
conda create -n cropsense python=3.10 -y
conda activate cropsense
conda install -c conda-forge gdal rasterio geopandas fiona -y
pip install -r requirements.txt
```

### 2. Authenticate Google Earth Engine
```bash
earthengine authenticate
```

### 3. Download Real Satellite Data
```bash
# Download 12 months of Sentinel-2 (Gujarat 2023)
python data_pipeline/gee_direct_download.py --year 2023 --scale 100

# Convert GeoTIFFs to patches
python data_pipeline/gee_download.py --mode convert
```

### 4. Build Dataset
```bash
python data_pipeline/weather_pipeline.py
python data_pipeline/soil_pipeline.py
python data_pipeline/dataset_assembler.py
```

### 5. Train Model
```bash
python models/train.py

# Monitor with MLflow
mlflow ui
```

### 6. Launch Dashboard
```bash
uvicorn dashboard.backend.main:app --reload --port 8000
# Open http://127.0.0.1:8000
```

---

## 🌍 Data Sources

| Source | Data | Access |
|---|---|---|
| **Sentinel-2** (ESA/Copernicus) | 16-band multi-spectral imagery | Google Earth Engine (free) |
| **Open-Meteo** | Temperature, rainfall, ET₀, humidity | REST API (free, no key) |
| **ISRIC SoilGrids** | Clay, sand, pH, SOC, nitrogen, CEC | REST API (free) |

---

## 🌾 Spectral Indices Computed

| Index | Formula | Use |
|---|---|---|
| NDVI | (NIR-RED)/(NIR+RED) | Vegetation density |
| EVI | 2.5×(NIR-RED)/(NIR+6RED-7.5BLUE+1) | Enhanced vegetation |
| LSWI | (NIR-SWIR1)/(NIR+SWIR1) | Leaf water content |
| SAVI | 1.5×(NIR-RED)/(NIR+RED+0.5) | Soil-adjusted vegetation |
| NDRE | (NIR-RedEdge)/(NIR+RedEdge) | Early stress detection |
| NDWI | (GREEN-NIR)/(GREEN+NIR) | Water stress |

---

## 🖥️ Dashboard Features

- 🗺️ **Interactive map** — click any field in Gujarat for instant analysis
- 💚 **Health score ring** — continuous score 0-100%
- 📊 **Class probabilities** — Stressed / Moderate / Healthy bars
- 📈 **NDVI trend chart** — 12-month vegetation health timeline
- 🎯 **Temporal attention** — which months the model focused on
- 💡 **Recommendations** — actionable advice for farmers/agri-officers

---

## 🔬 Research Contribution

1. **Multi-modal temporal fusion** — end-to-end CNN-LSTM combining satellite
   spatial features with weather temporal sequences and static soil properties
2. **Indian crop focus** — trained and validated on Gujarat agricultural regions
3. **Early warning capability** — NDRE and LSWI indices enable stress detection
   before visible crop damage
4. **Interpretable attention** — temporal attention weights show which growing
   season months are critical for health prediction

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Deep Learning | PyTorch 2.1 |
| Satellite Data | Google Earth Engine + geemap |
| Geospatial | rasterio, geopandas |
| Backend API | FastAPI + Uvicorn |
| Frontend | Leaflet.js + Chart.js |
| Experiment Tracking | MLflow |
| Data Sources | Open-Meteo, ISRIC SoilGrids |

---

## 👨‍💻 Author

**Kirtan Santoki**
B.Tech Computer Science & Engineering
Chandubhai S. Patel Institute of Technology (CSPIT), CHARUSAT


---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

Copyright (c) 2026 Kirtan Santoki

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

---

*Built with 🌾 for Indian farmers and agricultural sustainability*
