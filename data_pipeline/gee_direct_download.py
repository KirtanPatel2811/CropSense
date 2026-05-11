"""
CropSense — GEE Direct Download (No Google Drive needed!)
data_pipeline/gee_direct_download.py

Downloads Sentinel-2 monthly composites DIRECTLY to your laptop
using geemap — completely bypasses Google Drive.

Strategy:
    - Full Gujarat is split into smaller tiles
    - Each tile downloaded directly as .tif
    - Tiles merged into one composite per month
    - Total size: ~8-15 GB for full Gujarat 2023

Usage:
    python data_pipeline/gee_direct_download.py --year 2023
    python data_pipeline/gee_direct_download.py --year 2023 --months 1 2 3
"""

import ee
import geemap
import sys
import time
import warnings
import numpy as np
from pathlib import Path
from loguru import logger

warnings.filterwarnings("ignore")

sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils.helpers import load_config, ensure_dirs, log_pipeline_step

GEE_PROJECT = "winged-guild-460605-u6"


# ─── GEE Init ─────────────────────────────────────────────────


def init_gee():
    ee.Initialize(project=GEE_PROJECT)
    logger.success("GEE initialized.")


# ─── Cloud Mask + Indices ─────────────────────────────────────


def mask_s2_clouds(image):
    scl = image.select("SCL")
    mask = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
    return image.updateMask(mask).divide(10000)


def add_indices(image):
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


def build_composite(cfg: dict, year: int, month: int) -> ee.Image:
    """Build one monthly median composite."""
    roi = ee.Geometry.BBox(*cfg["roi"]["bbox"])
    bands = [b for b in cfg["sentinel2"]["bands"] if b != "SCL"]
    all_bands = bands + ["NDVI", "EVI", "LSWI", "SAVI", "NDRE", "NDWI"]

    m_start = f"{year}-{month:02d}-01"
    next_m = month + 1 if month < 12 else 1
    next_y = year if month < 12 else year + 1
    m_end = f"{next_y}-{next_m:02d}-01"

    composite = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate(m_start, m_end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
        .select(cfg["sentinel2"]["bands"])
        .map(mask_s2_clouds)
        .map(add_indices)
        .median()
        .select(all_bands)
        .toFloat()
        .clip(roi)
    )
    return composite


# ─── Tile-based Direct Downloader ────────────────────────────


def download_composite_direct(
    cfg: dict, year: int, month: int, output_dir: str, scale: int = 30
):
    """
    Download one monthly composite directly to disk using geemap.
    No Google Drive needed!

    Tiling strategy:
        Full Gujarat at 10m = too large for single download
        We use scale=30m for full area (still excellent for crop monitoring)
        OR scale=10m with automatic tiling by geemap

    Args:
        scale: 30 = faster/smaller (~200MB/month), 10 = full res (~2GB/month)
               Start with 30 for testing, switch to 10 for final data.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_file = out_dir / f"S2_{year}_{month:02d}.tif"

    if out_file.exists():
        logger.info(f"Already exists, skipping: {out_file.name}")
        return str(out_file)

    logger.info(f"Downloading S2_{year}_{month:02d} at {scale}m resolution...")
    composite = build_composite(cfg, year, month)
    roi = ee.Geometry.BBox(*cfg["roi"]["bbox"])

    try:
        geemap.download_ee_image(
            image=composite,
            filename=str(out_file),
            region=roi,
            scale=scale,
            crs="EPSG:4326",
            dtype="float32",
        )
        size_mb = out_file.stat().st_size / 1e6
        logger.success(f"Downloaded: {out_file.name} ({size_mb:.1f} MB)")
        return str(out_file)

    except Exception as e:
        logger.error(f"Download failed for month {month}: {e}")
        return None


# ─── Main Downloader ──────────────────────────────────────────


def download_all_months(
    cfg: dict, year: int, months: list, output_dir: str, scale: int = 30
):
    """
    Download all monthly composites sequentially.

    Args:
        scale: Resolution in metres.
               30m  → ~100-200MB per month, ~1.5GB total  ✅ recommended start
               10m  → ~500MB-2GB per month, ~15GB total   (use after testing)
    """
    logger.info(
        f"Starting direct download:\n"
        f"  Year     : {year}\n"
        f"  Months   : {months}\n"
        f"  Scale    : {scale}m\n"
        f"  Output   : {output_dir}\n"
        f"  Est size : ~{len(months) * (200 if scale==30 else 1000)} MB"
    )

    results = []
    failed = []

    for month in months:
        logger.info(f"\n{'─'*50}")
        logger.info(f"Month {month:02d}/{max(months)} — {year}-{month:02d}")

        result = download_composite_direct(cfg, year, month, output_dir, scale)

        if result:
            results.append(result)
        else:
            failed.append(month)

        # Small pause between downloads
        time.sleep(2)

    logger.success(
        f"\n{'='*50}\n"
        f"Download complete!\n"
        f"  ✅ Success : {len(results)} months\n"
        f"  ❌ Failed  : {len(failed)} months {failed if failed else ''}\n"
        f"  📁 Saved to: {output_dir}\n"
        f"{'='*50}"
    )

    log_pipeline_step(
        "download_all_months",
        "SUCCESS",
        {"downloaded": len(results), "failed": len(failed)},
    )
    return results, failed


# ─── CLI Entry ────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="CropSense — Direct GEE Download (No Drive needed)"
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument("--months", type=int, nargs="+", default=list(range(1, 13)))
    parser.add_argument(
        "--scale",
        type=int,
        default=30,
        help="Resolution in metres. 30=fast, 10=full res",
    )
    parser.add_argument("--output", default="data/raw/sentinel2/tiffs")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    init_gee()

    download_all_months(
        cfg=cfg,
        year=args.year,
        months=args.months,
        output_dir=args.output,
        scale=args.scale,
    )
