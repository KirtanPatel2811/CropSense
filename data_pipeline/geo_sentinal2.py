"""
CropSense — Sentinel-2 Data Pipeline (Google Earth Engine)
data_pipeline/gee_sentinel2.py

Fetches Sentinel-2 SR imagery for the configured ROI and date range,
applies cloud masking, computes spectral indices, and exports
multi-temporal patches as NumPy arrays (.npy) with metadata CSV.

Usage:
    python data_pipeline/gee_sentinel2.py
"""

import ee
import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from loguru import logger

sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils.helpers import (
    load_config,
    ensure_dirs,
    date_range_chunks,
    is_valid_patch,
    log_pipeline_step,
)


# ─── GEE Authentication ───────────────────────────────────────


def initialize_gee(project_id: str = None):
    """
    Authenticate and initialize Google Earth Engine.
    Run `earthengine authenticate` once in terminal before first use.

    Args:
        project_id: Your GEE Cloud project ID (e.g. 'my-cropsense-project')
    """
    try:
        if project_id:
            ee.Initialize(project=project_id)
        else:
            ee.Initialize()
        logger.success("Google Earth Engine initialized successfully.")
    except Exception as e:
        logger.error(f"GEE initialization failed: {e}")
        logger.info("Run `earthengine authenticate` in your terminal first.")
        raise


# ─── Cloud Masking ────────────────────────────────────────────


def mask_s2_clouds(image: ee.Image) -> ee.Image:
    """
    Mask clouds and cloud shadows using Sentinel-2 Scene Classification Layer (SCL).
    SCL values:
        3  = Cloud shadow
        8  = Cloud medium probability
        9  = Cloud high probability
        10 = Thin cirrus
        11 = Snow / Ice (optional mask)
    """
    scl = image.select("SCL")
    cloud_mask = (
        scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))  # not cloud shadow
    )
    return image.updateMask(cloud_mask).divide(10000)  # Scale to [0, 1]


# ─── Spectral Indices ─────────────────────────────────────────


def add_spectral_indices(image: ee.Image) -> ee.Image:
    """
    Compute and add all spectral indices as new bands.
    Bands are scaled to [0,1] after mask_s2_clouds() call.
    """
    # ── NDVI: Normalized Difference Vegetation Index ──────────
    ndvi = image.normalizedDifference(["B8", "B4"]).rename("NDVI")

    # ── EVI: Enhanced Vegetation Index ───────────────────────
    evi = image.expression(
        "2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))",
        {
            "NIR": image.select("B8"),
            "RED": image.select("B4"),
            "BLUE": image.select("B2"),
        },
    ).rename("EVI")

    # ── LSWI: Land Surface Water Index (moisture-sensitive) ───
    lswi = image.normalizedDifference(["B8", "B11"]).rename("LSWI")

    # ── SAVI: Soil-Adjusted Vegetation Index ─────────────────
    savi = image.expression(
        "1.5 * (NIR - RED) / (NIR + RED + 0.5)",
        {"NIR": image.select("B8"), "RED": image.select("B4")},
    ).rename("SAVI")

    # ── NDRE: Normalized Difference Red Edge (early stress) ───
    ndre = image.normalizedDifference(["B8", "B5"]).rename("NDRE")

    # ── NDWI: Normalized Difference Water Index ───────────────
    ndwi = image.normalizedDifference(["B3", "B8"]).rename("NDWI")

    return image.addBands([ndvi, evi, lswi, savi, ndre, ndwi])


# ─── Image Collection Builder ─────────────────────────────────


def build_s2_collection(cfg: dict) -> ee.ImageCollection:
    """
    Build a cloud-filtered, masked, and index-enriched Sentinel-2 collection.
    """
    roi_geom = ee.Geometry.BBox(*cfg["roi"]["bbox"])  # west, south, east, north

    collection = (
        ee.ImageCollection(cfg["sentinel2"]["collection"])
        .filterBounds(roi_geom)
        .filterDate(cfg["time"]["start_date"], cfg["time"]["end_date"])
        .filter(
            ee.Filter.lt(
                "CLOUDY_PIXEL_PERCENTAGE", cfg["sentinel2"]["cloud_cover_threshold"]
            )
        )
        .select(cfg["sentinel2"]["bands"])
        .map(mask_s2_clouds)
        .map(add_spectral_indices)
    )

    count = collection.size().getInfo()
    logger.info(f"Sentinel-2 collection built: {count} images after cloud filtering.")
    return collection, roi_geom


# ─── Monthly Composite ────────────────────────────────────────


def make_monthly_composites(
    collection: ee.ImageCollection, start: str, end: str
) -> list:
    """
    Create monthly median composites to reduce temporal noise and
    ensure regular time steps for the LSTM branch.

    Returns list of (date_str, ee.Image) tuples.
    """
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")

    composites = []
    year = start_dt.year
    month = start_dt.month

    while datetime(year, month, 1) <= end_dt:
        m_start = f"{year}-{month:02d}-01"
        next_month = month + 1 if month < 12 else 1
        next_year = year if month < 12 else year + 1
        m_end = f"{next_year}-{next_month:02d}-01"

        monthly = (
            collection.filterDate(m_start, m_end)
            .median()
            .set("system:time_start", ee.Date(m_start).millis())
            .set("composite_date", m_start)
        )
        composites.append((m_start, monthly))

        month = next_month
        year = next_year

    logger.info(f"Created {len(composites)} monthly composites.")
    return composites


# ─── Patch Extraction ─────────────────────────────────────────


def extract_patch(
    image: ee.Image,
    point: ee.Geometry.Point,
    patch_size: int,
    scale: int,
    band_names: list,
) -> np.ndarray | None:
    """
    Extract a spatial patch (H x W x C) centred on a point.

    Returns:
        np.ndarray of shape (C, patch_size, patch_size) or None if failed.
    """
    try:
        region = point.buffer(patch_size * scale / 2).bounds()

        data = (
            image.select(band_names)
            .sampleRectangle(region=region, defaultValue=0)
            .getInfo()
        )

        arrays = []
        for band in band_names:
            arr = np.array(data["properties"][band], dtype=np.float32)
            # Resize to patch_size x patch_size if needed
            if arr.shape[0] != patch_size or arr.shape[1] != patch_size:
                from scipy.ndimage import zoom

                scale_h = patch_size / arr.shape[0]
                scale_w = patch_size / arr.shape[1]
                arr = zoom(arr, (scale_h, scale_w), order=1)
            arrays.append(arr)

        patch = np.stack(arrays, axis=0)  # (C, H, W)
        return patch

    except Exception as e:
        logger.debug(f"Patch extraction failed: {e}")
        return None


# ─── Field-Level Sequence Builder ────────────────────────────


def build_field_sequences(
    cfg: dict, field_points: list, composites: list, output_dir: str
):
    """
    For each field point, extract a time series of patches across all
    monthly composites and save as .npy sequences.

    File structure:
        output_dir/
            {lat}_{lon}_{start_month}/
                sequence.npy        # (T, C, H, W) — T time steps
                metadata.json

    Args:
        field_points: List of (lat, lon) tuples
        composites:   List of (date_str, ee.Image) from make_monthly_composites
        output_dir:   Where to save the sequences
    """
    import json

    patch_size = cfg["sentinel2"]["patch_size"]
    scale = cfg["sentinel2"]["scale"]
    seq_len = cfg["dataset"]["sequence_length"]

    # All bands + indices
    all_bands = [b for b in cfg["sentinel2"]["bands"] if b != "SCL"] + [
        "NDVI",
        "EVI",
        "LSWI",
        "SAVI",
        "NDRE",
        "NDWI",
    ]

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    saved_count = 0
    failed_count = 0
    metadata_rows = []

    logger.info(f"Building sequences for {len(field_points)} field points...")

    for lat, lon in tqdm(field_points, desc="Field points"):
        point = ee.Geometry.Point([lon, lat])

        # Slide a window of seq_len across composites
        for i in range(len(composites) - seq_len + 1):
            window = composites[i : i + seq_len]
            start_date = window[0][0]
            end_date = window[-1][0]

            seq_patches = []
            valid = True

            for date_str, image in window:
                patch = extract_patch(image, point, patch_size, scale, all_bands)

                if patch is None or not is_valid_patch(patch):
                    valid = False
                    break

                seq_patches.append(patch)

            if not valid:
                failed_count += 1
                continue

            # Stack to (T, C, H, W)
            sequence = np.stack(seq_patches, axis=0).astype(np.float32)

            # Save
            seq_name = f"{lat:.4f}_{lon:.4f}_{start_date}"
            seq_dir = out_path / seq_name
            seq_dir.mkdir(exist_ok=True)

            np.save(seq_dir / "sequence.npy", sequence)

            meta = {
                "lat": lat,
                "lon": lon,
                "start_date": start_date,
                "end_date": end_date,
                "seq_len": seq_len,
                "bands": all_bands,
                "patch_size": patch_size,
                "shape": list(sequence.shape),
            }
            with open(seq_dir / "metadata.json", "w") as f:
                json.dump(meta, f, indent=2)

            metadata_rows.append(
                {
                    "seq_id": seq_name,
                    "lat": lat,
                    "lon": lon,
                    "start_date": start_date,
                    "end_date": end_date,
                    "path": str(seq_dir),
                }
            )
            saved_count += 1

    # Save master index
    df = pd.DataFrame(metadata_rows)
    df.to_csv(out_path / "sequence_index.csv", index=False)

    log_pipeline_step(
        "build_field_sequences",
        "SUCCESS",
        {
            "saved": saved_count,
            "failed": failed_count,
            "total_points": len(field_points),
        },
    )
    return df


# ─── Main Pipeline ────────────────────────────────────────────


def run_sentinel2_pipeline(
    config_path: str = "config/config.yaml",
    gee_project_id: str = None,
    field_points: list = None,
):
    """
    Full Sentinel-2 pipeline:
        1. Init GEE
        2. Build cloud-filtered collection
        3. Make monthly composites
        4. Extract patch sequences for all field points
        5. Save to disk with metadata

    Args:
        config_path:   Path to config.yaml
        gee_project_id: Your GEE project ID string
        field_points:  List of (lat, lon); if None, uses grid over ROI
    """
    cfg = load_config(config_path)
    ensure_dirs(cfg)

    # ── Step 1: GEE Init ──
    initialize_gee(gee_project_id)

    # ── Step 2: Build Collection ──
    collection, roi_geom = build_s2_collection(cfg)

    # ── Step 3: Monthly Composites ──
    composites = make_monthly_composites(
        collection, cfg["time"]["start_date"], cfg["time"]["end_date"]
    )

    # ── Step 4: Field Points ──
    if field_points is None:
        from utils.helpers import generate_grid_points

        field_points = generate_grid_points(cfg["roi"]["bbox"], step_deg=0.15)
        logger.info(f"Using auto-generated grid: {len(field_points)} points")

    # ── Step 5: Extract Sequences ──
    df = build_field_sequences(
        cfg, field_points, composites, cfg["paths"]["raw_sentinel2"]
    )

    logger.success(f"Sentinel-2 pipeline complete. {len(df)} sequences saved.")
    return df


# ─── CLI Entry ────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CropSense Sentinel-2 Pipeline")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--project", default=None, help="GEE Cloud project ID")
    args = parser.parse_args()

    run_sentinel2_pipeline(config_path=args.config, gee_project_id=args.project)
