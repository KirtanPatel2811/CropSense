"""
CropSense — Soil Data Pipeline (ISRIC SoilGrids REST API)
data_pipeline/soil_pipeline.py

Fetches soil properties for each field point using the free
ISRIC SoilGrids REST API. No API key required.
Saves per-point soil vectors as CSV + combined numpy array.

Usage:
    python data_pipeline/soil_pipeline.py
"""

import sys
import time
import json
import requests
import numpy as np
import pandas as pd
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


# ─── SoilGrids API ────────────────────────────────────────────

SOILGRIDS_URL = "https://rest.isric.org/soilgrids/v2.0/properties/query"

PROPERTY_UNITS = {
    "clay": "g/kg",
    "sand": "g/kg",
    "silt": "g/kg",
    "phh2o": "pH × 10",
    "soc": "dg/kg",
    "bdod": "cg/cm³",
    "nitrogen": "cg/kg",
    "cec": "mmol/kg",
}


def fetch_soil_for_point(
    lat: float, lon: float, properties: list, depth: str = "0-5cm"
) -> dict | None:
    """
    Fetch soil properties for a single (lat, lon) from SoilGrids API.

    Returns:
        Dict of {property_name: mean_value} or None if failed.
    """
    params = {
        "lon": lon,
        "lat": lat,
        "property": properties,
        "depth": depth,
        "value": "mean",
    }

    try:
        response = requests.get(
            SOILGRIDS_URL,
            params=params,
            timeout=30,
            headers={"Accept": "application/json"},
        )
        response.raise_for_status()
        data = response.json()

        result = {"lat": lat, "lon": lon}

        for layer in data.get("properties", {}).get("layers", []):
            prop_name = layer["name"]
            depths = layer.get("depths", [])
            for d in depths:
                if d["label"] == depth:
                    val = d["values"].get("mean", None)
                    # Convert scaled values to real units
                    if val is not None:
                        val = val / 10.0  # SoilGrids returns scaled integers
                    result[prop_name] = val
                    break

        return result

    except Exception as e:
        logger.debug(f"Soil fetch failed for ({lat}, {lon}): {e}")
        return None


# ─── Batch Fetcher ────────────────────────────────────────────


def fetch_soil_batch(
    field_points: list,
    properties: list,
    depth: str,
    output_dir: Path,
    delay: float = 1.2,
) -> pd.DataFrame:
    """
    Fetch soil data for all field points with polite rate limiting.
    Caches per-point CSV to avoid re-fetching on re-runs.

    Args:
        field_points: List of (lat, lon) tuples
        properties:   Soil properties to fetch
        depth:        Depth label e.g. '0-5cm'
        output_dir:   Where to save CSVs
        delay:        Seconds between API calls (be polite!)

    Returns:
        Combined DataFrame of all soil data
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    failed = 0

    for lat, lon in tqdm(field_points, desc="Soil fetch"):
        cache_file = output_dir / f"soil_{lat:.4f}_{lon:.4f}.json"

        # ── Use cache if available ──
        if cache_file.exists():
            with open(cache_file) as f:
                row = json.load(f)
        else:
            row = fetch_soil_for_point(lat, lon, properties, depth)
            if row is None:
                failed += 1
                continue
            with open(cache_file, "w") as f:
                json.dump(row, f)
            time.sleep(delay)  # Polite rate limiting

        all_rows.append(row)

    df = pd.DataFrame(all_rows)
    logger.info(f"Soil fetch complete: {len(df)} points, {failed} failed.")
    return df


# ─── Normalization ────────────────────────────────────────────


def normalize_soil(df: pd.DataFrame, properties: list) -> tuple[np.ndarray, dict]:
    """
    Z-score normalize soil properties.

    Returns:
        (normalized_array, stats_dict)
        array shape: (N, n_properties)
    """
    stats = {}
    arrays = []

    for prop in properties:
        if prop not in df.columns:
            logger.warning(f"Property '{prop}' missing — filling with zeros.")
            df[prop] = 0.0

        col = df[prop].fillna(df[prop].median()).values.astype(np.float32)
        mean = float(col.mean())
        std = float(col.std()) + 1e-8
        normed = (col - mean) / std

        stats[prop] = {"mean": mean, "std": std}
        arrays.append(normed)

    arr = np.stack(arrays, axis=1)  # (N, n_properties)
    return arr, stats


# ─── Spatial Interpolation ────────────────────────────────────


def interpolate_soil_to_sequence(
    soil_df: pd.DataFrame, sequence_index: pd.DataFrame, properties: list
) -> np.ndarray:
    """
    For each sequence in sequence_index, find nearest soil grid point
    and assign its soil vector.

    Returns:
        np.ndarray of shape (n_sequences, n_properties)
    """
    from scipy.spatial import KDTree

    soil_coords = soil_df[["lat", "lon"]].values
    tree = KDTree(soil_coords)

    seq_coords = sequence_index[["lat", "lon"]].values
    _, indices = tree.query(seq_coords)

    soil_arr = soil_df[properties].fillna(0).values.astype(np.float32)
    matched = soil_arr[indices]  # (n_sequences, n_properties)

    logger.info(f"Soil interpolated for {len(matched)} sequences.")
    return matched


# ─── Main Pipeline ────────────────────────────────────────────


def run_soil_pipeline(
    config_path: str = "config/config.yaml", field_points: list = None
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """
    Full soil pipeline:
        1. Load config
        2. Fetch soil properties for all field points
        3. Normalize and save
        4. Return DataFrame + normalized array + stats

    Args:
        config_path:  Path to config.yaml
        field_points: List of (lat, lon). If None, auto-generates grid.

    Returns:
        (soil_df, normalized_array, norm_stats)
    """
    cfg = load_config(config_path)
    ensure_dirs(cfg)

    properties = cfg["soil"]["properties"]
    depth = cfg["soil"]["depth"]
    out_dir = Path(cfg["paths"]["raw_soil"])

    # ── Field Points ──
    if field_points is None:
        field_points = generate_grid_points(cfg["roi"]["bbox"])

    logger.info(f"Starting soil pipeline for {len(field_points)} points...")

    # ── Fetch ──
    soil_df = fetch_soil_batch(field_points, properties, depth, out_dir)

    # ── Save raw ──
    soil_df.to_csv(out_dir / "soil_all_points.csv", index=False)
    logger.info(f"Raw soil data saved → {out_dir / 'soil_all_points.csv'}")

    # ── Normalize ──
    norm_arr, stats = normalize_soil(soil_df, properties)

    # ── Save normalized array + stats ──
    np.save(out_dir / "soil_normalized.npy", norm_arr)
    with open(out_dir / "soil_norm_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    logger.success(
        f"Soil pipeline complete. "
        f"Shape: {norm_arr.shape} | "
        f"Properties: {properties}"
    )

    log_pipeline_step(
        "run_soil_pipeline",
        "SUCCESS",
        {
            "points": len(soil_df),
            "properties": len(properties),
            "shape": list(norm_arr.shape),
        },
    )

    return soil_df, norm_arr, stats


# ─── CLI Entry ────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CropSense Soil Pipeline")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    soil_df, arr, stats = run_soil_pipeline(config_path=args.config)
    print(f"\nSample soil row:\n{soil_df.head(2)}")
    print(f"Normalized array shape: {arr.shape}")
