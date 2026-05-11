"""
CropSense — Model Predictor
dashboard/backend/predictor.py

Loads trained model and runs inference for any lat/lon point.
Fetches live satellite + weather + soil data and returns
crop health score + stress class + attention weights.
"""

import sys
import json
import time
import warnings
import numpy as np
import torch
from pathlib import Path
from datetime import datetime, timedelta
from loguru import logger

warnings.filterwarnings("ignore")
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from models.fusion_model import CropSenseModel
from utils.helpers import load_config

# ─── Class Labels ────────────────────────────────────────────

CLASS_LABELS = {
    0: {"name": "Stressed", "color": "#ef4444", "emoji": "🔴"},
    1: {"name": "Moderate", "color": "#f59e0b", "emoji": "🟡"},
    2: {"name": "Healthy", "color": "#22c55e", "emoji": "🟢"},
}

GEE_PROJECT = "winged-guild-460605-u6"


# ─── Predictor Class ──────────────────────────────────────────


class CropSensePredictor:
    """
    End-to-end inference pipeline.
    Loads model once and reuses for all requests.
    """

    def __init__(
        self,
        checkpoint_path: str = "checkpoints/best_model.pt",
        config_path: str = "config/config.yaml",
    ):

        self.cfg = load_config(config_path)
        self.device = torch.device("cpu")
        self.checkpoint = checkpoint_path
        self.model = None
        self.hparams = None
        self._load_model()
        self._init_gee()

    def _load_model(self):
        """Load trained model from checkpoint."""
        ckpt = torch.load(self.checkpoint, map_location=self.device)
        self.hparams = ckpt["hparams"]

        self.model = CropSenseModel(
            in_channels=16,
            cnn_feature_dim=self.hparams["cnn_feat_dim"],
            sat_temporal_dim=self.hparams["cnn_feat_dim"],
            weather_dim=self.hparams["weather_dim"],
            lstm_out_dim=self.hparams["lstm_out_dim"],
            window_days=30,
            n_weather_vars=15,
            n_soil_props=8,
            soil_dim=self.hparams["soil_dim"],
            dropout=0.0,
        ).to(self.device)

        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        logger.success(f"Model loaded from {self.checkpoint}")

    def _init_gee(self):
        """Initialize Google Earth Engine."""
        try:
            import ee

            ee.Initialize(project=GEE_PROJECT)
            self.ee = ee
            logger.success("GEE initialized.")
        except Exception as e:
            logger.warning(f"GEE not available: {e}")
            self.ee = None

    # ── Satellite Data ────────────────────────────────────────

    def _fetch_satellite_sequence(self, lat: float, lon: float) -> np.ndarray:
        """
        Fetch last 12 months of Sentinel-2 monthly composites
        for a point, returning (12, 16, 64, 64) array.
        """
        if self.ee is None:
            return self._mock_satellite(lat, lon)

        ee = self.ee
        roi = ee.Geometry.Point([lon, lat]).buffer(3200).bounds()
        bands = [b for b in self.cfg["sentinel2"]["bands"] if b != "SCL"]
        all_bands = bands + ["NDVI", "EVI", "LSWI", "SAVI", "NDRE", "NDWI"]

        end_dt = datetime.now()
        patches = []

        for m in range(11, -1, -1):
            month_dt = end_dt - timedelta(days=30 * m)
            m_start = month_dt.strftime("%Y-%m-01")
            next_m = (month_dt.month % 12) + 1
            next_y = month_dt.year + (1 if month_dt.month == 12 else 0)
            m_end = f"{next_y}-{next_m:02d}-01"

            try:
                composite = (
                    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
                    .filterBounds(roi)
                    .filterDate(m_start, m_end)
                    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
                    .map(self._mask_clouds)
                    .map(self._add_indices)
                    .median()
                    .select(all_bands)
                    .toFloat()
                )

                data = composite.sampleRectangle(region=roi, defaultValue=0).getInfo()

                arrays = []
                for band in all_bands:
                    arr = np.array(data["properties"][band], dtype=np.float32)
                    from scipy.ndimage import zoom

                    if arr.shape != (64, 64):
                        arr = zoom(arr, (64 / arr.shape[0], 64 / arr.shape[1]), order=1)
                    arrays.append(arr)

                patch = np.stack(arrays, axis=0)
                patches.append(patch)

            except Exception as e:
                logger.debug(f"Month {m_start} failed: {e}")
                patches.append(np.zeros((16, 64, 64), dtype=np.float32))

        sequence = np.stack(patches, axis=0)  # (12, 16, 64, 64)
        return sequence

    def _mask_clouds(self, image):
        ee = self.ee
        scl = image.select("SCL")
        mask = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
        return image.updateMask(mask).divide(10000)

    def _add_indices(self, image):
        ee = self.ee
        ndvi = image.normalizedDifference(["B8", "B4"]).rename("NDVI").toFloat()
        evi = (
            image.expression(
                "2.5*((NIR-RED)/(NIR+6*RED-7.5*BLUE+1))",
                {
                    "NIR": image.select("B8"),
                    "RED": image.select("B4"),
                    "BLUE": image.select("B2"),
                },
            )
            .rename("EVI")
            .toFloat()
        )
        lswi = image.normalizedDifference(["B8", "B11"]).rename("LSWI").toFloat()
        savi = (
            image.expression(
                "1.5*(NIR-RED)/(NIR+RED+0.5)",
                {"NIR": image.select("B8"), "RED": image.select("B4")},
            )
            .rename("SAVI")
            .toFloat()
        )
        ndre = image.normalizedDifference(["B8", "B5"]).rename("NDRE").toFloat()
        ndwi = image.normalizedDifference(["B3", "B8"]).rename("NDWI").toFloat()
        return image.addBands([ndvi, evi, lswi, savi, ndre, ndwi])

    def _mock_satellite(self, lat: float, lon: float) -> np.ndarray:
        """Fallback mock data when GEE unavailable."""
        np.random.seed(int(abs(lat * 100 + lon * 100)))
        return np.random.rand(12, 16, 64, 64).astype(np.float32) * 0.5

    # ── Weather Data ──────────────────────────────────────────

    def _fetch_weather(self, lat: float, lon: float) -> np.ndarray:
        """
        Fetch last 12 months of weather windows.
        Returns (12, 30, 15) array.
        """
        import requests

        end_dt = datetime.now()
        start_dt = end_dt - timedelta(days=395)

        variables = self.cfg["weather"]["variables"]

        url = "https://archive-api.open-meteo.com/v1/archive"
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_dt.strftime("%Y-%m-%d"),
            "end_date": end_dt.strftime("%Y-%m-%d"),
            "daily": variables,
            "timezone": "Asia/Kolkata",
        }

        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()["daily"]

            import pandas as pd

            df = pd.DataFrame(data)
            df["date"] = pd.to_datetime(df["time"])

            windows = []
            for m in range(11, -1, -1):
                target = end_dt - timedelta(days=30 * m)
                start = target - timedelta(days=30)
                w_df = df[
                    (df["date"] >= str(start.date()))
                    & (df["date"] < str(target.date()))
                ][variables]
                if len(w_df) < 30:
                    pad = np.zeros((30 - len(w_df), len(variables)), dtype=np.float32)
                    vals = np.vstack([pad, w_df.values.astype(np.float32)])
                else:
                    vals = w_df.tail(30).values.astype(np.float32)

                # Z-score normalize
                mean = vals.mean(axis=0, keepdims=True)
                std = vals.std(axis=0, keepdims=True) + 1e-8
                windows.append((vals - mean) / std)

            return np.stack(windows, axis=0)  # (12, 30, n_vars)

        except Exception as e:
            logger.warning(f"Weather fetch failed: {e}. Using zeros.")
            return np.zeros((12, 30, len(variables)), dtype=np.float32)

    # ── Soil Data ─────────────────────────────────────────────

    def _fetch_soil(self, lat: float, lon: float) -> np.ndarray:
        """Fetch soil properties from SoilGrids."""
        import requests

        properties = self.cfg["soil"]["properties"]
        url = "https://rest.isric.org/soilgrids/v2.0/properties/query"
        params = {
            "lon": lon,
            "lat": lat,
            "property": properties,
            "depth": "0-5cm",
            "value": "mean",
        }

        try:
            resp = requests.get(url, params=params, timeout=20)
            resp.raise_for_status()
            data = resp.json()

            vals = []
            for layer in data["properties"]["layers"]:
                for d in layer["depths"]:
                    if d["label"] == "0-5cm":
                        v = d["values"].get("mean", 0) or 0
                        vals.append(float(v) / 10.0)
                        break

            if len(vals) != len(properties):
                vals = [0.0] * len(properties)

            # Normalize using saved stats
            stats_path = Path("data/raw/soil/soil_norm_stats.json")
            if stats_path.exists():
                with open(stats_path) as f:
                    stats = json.load(f)
                normed = []
                for i, prop in enumerate(properties):
                    m = stats[prop]["mean"]
                    s = stats[prop]["std"] + 1e-8
                    normed.append((vals[i] - m) / s)
                return np.array(normed, dtype=np.float32)

            return np.array(vals, dtype=np.float32)

        except Exception as e:
            logger.warning(f"Soil fetch failed: {e}. Using zeros.")
            return np.zeros(len(properties), dtype=np.float32)

    # ── Main Predict ──────────────────────────────────────────

    def predict(self, lat: float, lon: float) -> dict:
        """
        Full inference pipeline for one location.

        Args:
            lat: Latitude
            lon: Longitude

        Returns:
            dict with health_score, stress_class, attention_weights,
            ndvi_trend, recommendations
        """
        logger.info(f"Running inference for ({lat:.4f}, {lon:.4f})")
        t0 = time.time()

        # ── Fetch data ────────────────────────────────────────
        satellite = self._fetch_satellite_sequence(lat, lon)
        weather = self._fetch_weather(lat, lon)
        soil = self._fetch_soil(lat, lon)

        # ── Prepare tensors ───────────────────────────────────
        sat_t = torch.nan_to_num(
            torch.tensor(satellite[None], dtype=torch.float32),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        )

        # Pad/trim weather vars to match training (15 vars)
        n_vars = 15
        if weather.shape[2] < n_vars:
            pad = np.zeros(
                (weather.shape[0], weather.shape[1], n_vars - weather.shape[2]),
                dtype=np.float32,
            )
            weather = np.concatenate([weather, pad], axis=2)
        elif weather.shape[2] > n_vars:
            weather = weather[:, :, :n_vars]

        wea_t = torch.tensor(weather[None], dtype=torch.float32)
        soil_t = torch.tensor(soil[None], dtype=torch.float32)

        # ── Inference ─────────────────────────────────────────
        with torch.no_grad():
            health, logits, sat_w, wea_w = self.model(sat_t, wea_t, soil_t)

        health_score = float(health.squeeze())
        stress_class = int(logits.squeeze().argmax())
        probs = torch.softmax(logits.squeeze(), dim=0).numpy()
        sat_weights = sat_w.squeeze().numpy().tolist()
        wea_weights = wea_w.squeeze().numpy().tolist()

        # ── NDVI trend (last 12 months) ───────────────────────
        ndvi_idx = 10  # NDVI is band index 10
        ndvi_trend = [float(np.nanmean(satellite[t, ndvi_idx])) for t in range(12)]

        # ── Generate recommendations ──────────────────────────
        recommendations = self._get_recommendations(
            stress_class, health_score, ndvi_trend, soil
        )

        elapsed = time.time() - t0
        logger.success(
            f"Inference complete in {elapsed:.1f}s | "
            f"Health: {health_score:.3f} | "
            f"Class: {CLASS_LABELS[stress_class]['name']}"
        )

        return {
            "lat": lat,
            "lon": lon,
            "health_score": round(health_score, 4),
            "health_percent": round(health_score * 100, 1),
            "stress_class": stress_class,
            "stress_label": CLASS_LABELS[stress_class]["name"],
            "stress_color": CLASS_LABELS[stress_class]["color"],
            "stress_emoji": CLASS_LABELS[stress_class]["emoji"],
            "class_probs": {
                CLASS_LABELS[i]["name"]: round(float(p), 4) for i, p in enumerate(probs)
            },
            "ndvi_trend": ndvi_trend,
            "sat_attention": sat_weights,
            "weather_attention": wea_weights,
            "recommendations": recommendations,
            "inference_time_s": round(elapsed, 2),
            "timestamp": datetime.now().isoformat(),
        }

    def _get_recommendations(
        self, stress_class: int, health_score: float, ndvi_trend: list, soil: np.ndarray
    ) -> list:
        """Generate actionable recommendations based on predictions."""
        recs = []

        if stress_class == 0:
            recs += [
                "🚨 Immediate irrigation recommended — severe water stress detected",
                "📊 Check soil moisture levels in the next 24 hours",
                "🌾 Consider applying foliar spray to reduce heat stress",
            ]
        elif stress_class == 1:
            recs += [
                "⚠️ Monitor closely — moderate stress conditions observed",
                "💧 Schedule irrigation within 3-5 days",
                "🔍 Inspect for early pest or disease signs",
            ]
        else:
            recs += [
                "✅ Crop health is good — continue current management",
                "📅 Next scheduled check recommended in 2 weeks",
            ]

        # NDVI trend analysis
        if len(ndvi_trend) >= 3:
            recent_trend = ndvi_trend[-1] - ndvi_trend[-3]
            if recent_trend < -0.05:
                recs.append("📉 NDVI declining — early stress signal detected")
            elif recent_trend > 0.05:
                recs.append("📈 NDVI improving — positive crop development trend")

        return recs


# ─── Singleton ────────────────────────────────────────────────

_predictor = None


def get_predictor() -> CropSensePredictor:
    global _predictor
    if _predictor is None:
        _predictor = CropSensePredictor()
    return _predictor
