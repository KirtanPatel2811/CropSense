"""
CropSense — Shared Utilities
utils/helpers.py
"""

import os
import json
import yaml
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from loguru import logger


# ─── Config Loader ────────────────────────────────────────────

def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load YAML config and return as dict."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    logger.info(f"Config loaded from {config_path}")
    return cfg


# ─── Directory Setup ──────────────────────────────────────────

def ensure_dirs(cfg: dict):
    """Create all required project directories."""
    paths = cfg["paths"]
    for key, path in paths.items():
        if path.endswith("/") or "." not in Path(path).name:
            Path(path).mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    logger.info("All project directories verified.")


# ─── Bounding Box Utilities ───────────────────────────────────

def bbox_to_geojson(bbox: list) -> dict:
    """
    Convert [west, south, east, north] bbox to GeoJSON polygon.
    Useful for GEE region definition.
    """
    west, south, east, north = bbox
    return {
        "type": "Polygon",
        "coordinates": [[
            [west, south],
            [east, south],
            [east, north],
            [west, north],
            [west, south],
        ]]
    }


def bbox_to_centroid(bbox: list) -> tuple:
    """Return (lat, lon) centroid of a bounding box."""
    west, south, east, north = bbox
    return ((south + north) / 2, (west + east) / 2)


def generate_grid_points(bbox: list, step_deg: float = 0.1) -> list:
    """
    Generate a regular grid of (lat, lon) points within a bounding box.
    Used to query soil and weather APIs at multiple locations.
    
    Args:
        bbox:     [west, south, east, north]
        step_deg: Grid spacing in degrees (~11km at step=0.1)
    Returns:
        List of (lat, lon) tuples
    """
    west, south, east, north = bbox
    lons = np.arange(west, east, step_deg)
    lats = np.arange(south, north, step_deg)
    points = [(round(lat, 4), round(lon, 4)) for lat in lats for lon in lons]
    logger.info(f"Generated {len(points)} grid points over ROI.")
    return points


# ─── Date Utilities ───────────────────────────────────────────

def date_range_chunks(start: str, end: str, chunk_days: int = 90) -> list:
    """
    Split a date range into chunks to avoid GEE memory limits.
    Returns list of (start_str, end_str) tuples.
    """
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt   = datetime.strptime(end,   "%Y-%m-%d")
    chunks = []
    current = start_dt
    while current < end_dt:
        chunk_end = min(current + timedelta(days=chunk_days), end_dt)
        chunks.append((current.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")))
        current = chunk_end
    logger.info(f"Date range split into {len(chunks)} chunks of ~{chunk_days} days.")
    return chunks


# ─── Normalization ────────────────────────────────────────────

def minmax_normalize(arr: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Normalize array to [0, 1] given known range."""
    return np.clip((arr - vmin) / (vmax - vmin + 1e-8), 0, 1)


def compute_band_stats(data_dir: str, band_names: list) -> pd.DataFrame:
    """
    Compute per-band mean and std across all .npy patches in data_dir.
    Used for ImageNet-style normalization of satellite patches.
    """
    stats = {b: {"sum": 0, "sq_sum": 0, "count": 0} for b in band_names}
    files = list(Path(data_dir).glob("*.npy"))
    
    logger.info(f"Computing band stats from {len(files)} patches...")
    for fpath in files:
        arr = np.load(fpath)          # Shape: (C, H, W)
        for i, band in enumerate(band_names):
            vals = arr[i].flatten()
            stats[band]["sum"]    += vals.sum()
            stats[band]["sq_sum"] += (vals ** 2).sum()
            stats[band]["count"]  += len(vals)
    
    rows = []
    for band, s in stats.items():
        mean = s["sum"] / s["count"]
        std  = np.sqrt(s["sq_sum"] / s["count"] - mean ** 2)
        rows.append({"band": band, "mean": round(mean, 6), "std": round(std, 6)})
    
    df = pd.DataFrame(rows)
    logger.info("Band statistics computed.")
    return df


# ─── Patch Quality Filter ─────────────────────────────────────

def is_valid_patch(patch: np.ndarray, 
                   nodata_threshold: float = 0.2,
                   nodata_value: float = 0.0) -> bool:
    """
    Return True if patch has less than nodata_threshold fraction of no-data pixels.
    Filters out cloud-masked or edge patches.
    """
    nodata_frac = np.mean(patch == nodata_value)
    return nodata_frac < nodata_threshold


# ─── Save / Load Helpers ──────────────────────────────────────

def save_json(obj: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    logger.debug(f"Saved JSON → {path}")


def load_json(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def log_pipeline_step(step_name: str, status: str, details: dict = None):
    """Structured logging for pipeline steps."""
    msg = f"[PIPELINE] {step_name} | {status}"
    if details:
        msg += f" | {details}"
    if status == "SUCCESS":
        logger.success(msg)
    elif status == "FAILED":
        logger.error(msg)
    else:
        logger.info(msg)