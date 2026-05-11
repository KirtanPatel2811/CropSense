"""
CropSense — Weather Data Pipeline (Open-Meteo)
data_pipeline/weather_pipeline.py

Fetches historical daily weather for each field point in the ROI.
No API key required. Data saved as per-point CSV files and a
combined numpy array aligned with Sentinel-2 time steps.

Usage:
    python data_pipeline/weather_pipeline.py
"""

import sys
import time
import numpy as np
import pandas as pd
import requests
import requests_cache
from retry_requests import retry
from pathlib import Path
from tqdm import tqdm
from loguru import logger

sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils.helpers import (
    load_config,
    ensure_dirs,
    generate_grid_points,
    log_pipeline_step,
)


# ─── Open-Meteo Client Setup ──────────────────────────────────


def get_openmeteo_client():
    """
    Set up a cached + auto-retry Open-Meteo session.
    Cache avoids re-fetching the same location/date on re-runs.
    """
    cache_session = requests_cache.CachedSession(".weather_cache", expire_after=3600)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    return retry_session


# ─── Single Point Fetcher ─────────────────────────────────────


def fetch_weather_for_point(
    lat: float, lon: float, start_date: str, end_date: str, variables: list, session
) -> pd.DataFrame | None:
    time.sleep(1.5)  # ADD THIS LINE — before every API call
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": variables,
        "timezone": "Asia/Kolkata",
    }

    try:
        response = session.get(url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()

        daily = data.get("daily", {})
        if not daily:
            logger.warning(f"Empty weather response for ({lat}, {lon})")
            return None

        df = pd.DataFrame(daily)
        df["lat"] = lat
        df["lon"] = lon
        df["date"] = pd.to_datetime(df["time"])
        df = df.drop(columns=["time"])
        return df

    except Exception as e:
        logger.error(f"Weather fetch failed for ({lat}, {lon}): {e}")
        return None


# ─── Rolling Window Feature Builder ──────────────────────────


def build_weather_windows(
    df: pd.DataFrame, target_dates: list, window_days: int, variables: list
) -> np.ndarray:
    """
    For each target date (Sentinel-2 composite date), build a rolling
    window of the past `window_days` weather observations.

    Args:
        df:           Weather DataFrame with 'date' column
        target_dates: List of date strings matching composite dates
        window_days:  Number of past days to include
        variables:    List of variable names to use

    Returns:
        np.ndarray of shape (T, window_days, n_vars)
        where T = number of target dates
    """
    df = df.sort_values("date").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])

    windows = []
    for date_str in target_dates:
        target = pd.to_datetime(date_str)
        start = target - pd.Timedelta(days=window_days)

        window_df = df[(df["date"] >= start) & (df["date"] < target)][variables]

        if len(window_df) < window_days:
            # Pad with zeros if not enough history (start of dataset)
            pad = pd.DataFrame(
                np.zeros((window_days - len(window_df), len(variables))),
                columns=variables,
            )
            window_df = pd.concat([pad, window_df], ignore_index=True)
        else:
            window_df = window_df.tail(window_days)

        windows.append(window_df.values.astype(np.float32))

    return np.stack(windows, axis=0)  # (T, window_days, n_vars)


# ─── Normalize Weather Data ───────────────────────────────────


def compute_weather_normalization_stats(weather_arrays: list) -> dict:
    """
    Compute global mean and std per variable across all points and time steps.
    Saves stats to disk for inference-time normalization.
    """
    all_data = np.concatenate(weather_arrays, axis=0)  # (N*T, window_days, n_vars)
    flat = all_data.reshape(-1, all_data.shape[-1])

    stats = {"mean": flat.mean(axis=0).tolist(), "std": flat.std(axis=0).tolist()}
    return stats


def normalize_weather(arr: np.ndarray, stats: dict) -> np.ndarray:
    """Z-score normalize weather array using precomputed stats."""
    mean = np.array(stats["mean"], dtype=np.float32)
    std = np.array(stats["std"], dtype=np.float32)
    return (arr - mean) / (std + 1e-8)


# ─── ET0 Feature Engineering ─────────────────────────────────


def engineer_et_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add engineered features building on ET knowledge from ISRO work:
      - VPD:    Vapour Pressure Deficit (proxy for atmospheric demand)
      - GDD:    Growing Degree Days (crop development tracker)
      - CWD:    Crop Water Deficit (ET0 - Precipitation)
      - SPI_7d: 7-day Standardised Precipitation Index proxy
    """
    # Vapour Pressure Deficit (hPa approximation)
    if "temperature_2m_max" in df.columns and "relative_humidity_2m_max" in df.columns:
        T = df["temperature_2m_max"]
        RH = df["relative_humidity_2m_max"]
        es = 0.6108 * np.exp(17.27 * T / (T + 237.3))  # Saturation VP (kPa)
        df["vpd"] = es * (1 - RH / 100)

    # Growing Degree Days (base temp 10°C for most crops)
    if "temperature_2m_max" in df.columns and "temperature_2m_min" in df.columns:
        t_mean = (df["temperature_2m_max"] + df["temperature_2m_min"]) / 2
        df["gdd"] = (t_mean - 10).clip(lower=0)
        df["gdd_cumsum"] = df["gdd"].cumsum()

    # Crop Water Deficit
    if "et0_fao_evapotranspiration" in df.columns and "precipitation_sum" in df.columns:
        df["cwd"] = df["et0_fao_evapotranspiration"] - df["precipitation_sum"]
        df["cwd_7d_sum"] = df["cwd"].rolling(7, min_periods=1).sum()

    # 7-day rolling precipitation (SPI proxy)
    if "precipitation_sum" in df.columns:
        df["precip_7d_sum"] = df["precipitation_sum"].rolling(7, min_periods=1).sum()
        df["precip_30d_sum"] = df["precipitation_sum"].rolling(30, min_periods=1).sum()

    return df


# ─── Main Pipeline ────────────────────────────────────────────


def run_weather_pipeline(
    config_path: str = "config/config.yaml",
    field_points: list = None,
    target_dates: list = None,
):
    """
    Full weather pipeline:
        1. Load config
        2. For each field point → fetch daily weather
        3. Engineer ET-based features
        4. Build rolling windows aligned to Sentinel-2 composite dates
        5. Normalize and save

    Args:
        config_path:  Path to config.yaml
        field_points: List of (lat, lon). If None, auto-generates grid.
        target_dates: List of monthly composite date strings.
                      If None, generates from config time range.
    Returns:
        Dict mapping (lat, lon) → np.ndarray of shape (T, window_days, n_vars)
    """
    cfg = load_config(config_path)
    ensure_dirs(cfg)
    session = get_openmeteo_client()

    variables = cfg["weather"]["variables"]
    window_days = cfg["weather"]["window_days"]
    out_dir = Path(cfg["paths"]["raw_weather"])

    # ── Field Points ──
    if field_points is None:
        weather_step = cfg["roi"].get("weather_grid_step", 0.5)
        field_points = generate_grid_points(cfg["roi"]["bbox"], step_deg=weather_step)

    # ── Target Dates (monthly composites) ──
    if target_dates is None:
        target_dates = (
            pd.date_range(
                start=cfg["time"]["start_date"], end=cfg["time"]["end_date"], freq="MS"
            )
            .strftime("%Y-%m-%d")
            .tolist()
        )

    logger.info(
        f"Fetching weather for {len(field_points)} points × {len(target_dates)} dates"
    )

    all_windows = []
    point_index = []
    failed = 0

    for lat, lon in tqdm(field_points, desc="Weather fetch"):
        fname = out_dir / f"weather_{lat:.4f}_{lon:.4f}.csv"

        # ── Use cached CSV if available ──
        if fname.exists():
            df = pd.read_csv(fname, parse_dates=["date"])
        else:
            df = fetch_weather_for_point(
                lat,
                lon,
                cfg["time"]["start_date"],
                cfg["time"]["end_date"],
                variables,
                session,
            )
            if df is None:
                failed += 1
                continue
            df = engineer_et_features(df)
            df.to_csv(fname, index=False)
        #  time.sleep(2.0)  # Polite rate limiting

        # ── Build rolling windows ──
        # Use base + engineered variables
        all_vars = [v for v in df.columns if v not in ["date", "lat", "lon"]]
        windows = build_weather_windows(df, target_dates, window_days, all_vars)

        all_windows.append(windows)
        point_index.append({"lat": lat, "lon": lon, "variables": all_vars})

    # ── Compute normalization stats ──
    stats = compute_weather_normalization_stats(all_windows)

    # ── Save stats ──
    import json

    with open(out_dir / "normalization_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    # ── Save point index ──
    pd.DataFrame(point_index).to_csv(out_dir / "point_index.csv", index=False)

    log_pipeline_step(
        "run_weather_pipeline",
        "SUCCESS",
        {
            "points_processed": len(all_windows),
            "failed": failed,
            "dates": len(target_dates),
            "window_days": window_days,
        },
    )

    # Return as dict keyed by (lat, lon)
    result = {}
    for i, meta in enumerate(point_index):
        key = (meta["lat"], meta["lon"])
        result[key] = normalize_weather(all_windows[i], stats)

    logger.success(f"Weather pipeline complete. {len(result)} points processed.")
    return result, stats


# ─── CLI Entry ────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CropSense Weather Pipeline")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    weather_data, stats = run_weather_pipeline(config_path=args.config)
    logger.info(f"Sample output shape: {list(weather_data.values())[0].shape}")
    # Expected: (T, 30, n_vars) where T = number of monthly composites
