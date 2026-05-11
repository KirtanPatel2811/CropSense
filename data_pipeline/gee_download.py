"""
CropSense — GEE Real Data Downloader
data_pipeline/gee_download.py

Downloads real Sentinel-2 monthly composites for Gujarat ROI
directly as GeoTIFF exports to Google Drive, then we convert
them to our .npy patch format locally.

Strategy (standard professional GEE workflow):
    1. Build monthly composites in GEE
    2. Export each composite as GeoTIFF → Google Drive
    3. You download from Drive → paste into data/raw/sentinel2/tiffs/
    4. We run patch extractor locally

Usage:
    python data_pipeline/gee_download.py --mode export   ← submit GEE jobs
    python data_pipeline/gee_download.py --mode convert  ← convert downloaded tiffs
    python data_pipeline/gee_download.py --mode status   ← check export progress
"""

import ee
import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from loguru import logger

sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils.helpers import load_config, ensure_dirs, log_pipeline_step

GEE_PROJECT = "winged-guild-460605-u6"

# ─── GEE Init ─────────────────────────────────────────────────


def init_gee():
    import warnings

    warnings.filterwarnings("ignore")
    ee.Initialize(project=GEE_PROJECT)
    logger.success("GEE initialized.")


# ─── Cloud Mask ───────────────────────────────────────────────


def mask_s2_clouds(image):
    scl = image.select("SCL")
    mask = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
    return image.updateMask(mask).divide(10000)


# ─── Spectral Indices ─────────────────────────────────────────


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


# ─── Export Monthly Composites to Drive ───────────────────────


def export_monthly_composites(
    cfg: dict, year: int = 2023, months: list = None, drive_folder: str = "CropSense_S2"
):
    """
    Export one GeoTIFF per month to Google Drive.
    Each file covers the full Gujarat ROI at 10m resolution.
    Files are named: S2_{year}_{month:02d}.tif

    Args:
        cfg:          Config dict
        year:         Year to export
        months:       List of month numbers. Default: [1..12]
        drive_folder: Google Drive folder name
    """
    if months is None:
        months = list(range(1, 13))

    roi = ee.Geometry.BBox(*cfg["roi"]["bbox"])
    bands = [b for b in cfg["sentinel2"]["bands"] if b != "SCL"]
    all_bands = bands + ["NDVI", "EVI", "LSWI", "SAVI", "NDRE", "NDWI"]

    tasks = []
    logger.info(f"Submitting {len(months)} export tasks to GEE...")

    for month in months:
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
        )

        task_name = f"S2_{year}_{month:02d}"

        task = ee.batch.Export.image.toDrive(
            image=composite,
            description=task_name,
            folder=drive_folder,
            fileNamePrefix=task_name,
            region=roi,
            scale=10,
            crs="EPSG:4326",
            maxPixels=1e10,
            fileFormat="GeoTIFF",
        )
        task.start()
        tasks.append({"name": task_name, "task_id": task.id, "status": "SUBMITTED"})
        logger.info(f"  Submitted: {task_name} (task_id: {task.id})")
        time.sleep(0.5)

    # Save task log
    task_df = pd.DataFrame(tasks)
    task_df.to_csv("data/raw/sentinel2/export_tasks.csv", index=False)
    logger.success(
        f"\n{len(tasks)} export tasks submitted!\n"
        f"Monitor at: https://code.earthengine.google.com/tasks\n"
        f"Task log saved: data/raw/sentinel2/export_tasks.csv"
    )
    return task_df


# ─── Check Export Status ──────────────────────────────────────


def check_export_status():
    """Check status of all submitted GEE export tasks."""
    task_file = Path("data/raw/sentinel2/export_tasks.csv")
    if not task_file.exists():
        logger.warning("No export_tasks.csv found. Run with --mode export first.")
        return

    task_df = pd.read_csv(task_file)
    logger.info(f"Checking {len(task_df)} tasks...")

    statuses = []
    for _, row in task_df.iterrows():
        try:
            status = ee.data.getTaskStatus(row["task_id"])[0]
            state = status.get("state", "UNKNOWN")
        except:
            state = "ERROR"
        statuses.append(state)
        print(f"  {row['name']:20s} → {state}")

    done = statuses.count("COMPLETED")
    running = statuses.count("RUNNING")
    pending = statuses.count("READY")
    failed = statuses.count("FAILED")

    print(
        f"\nSummary: ✅ {done} done | 🔄 {running} running | "
        f"⏳ {pending} pending | ❌ {failed} failed"
    )


# ─── Local Patch Extractor ────────────────────────────────────


def convert_tiffs_to_patches(
    cfg: dict,
    tiff_dir: str = "data/raw/sentinel2/tiffs",
    output_dir: str = "data/raw/sentinel2",
):
    """
    Convert downloaded GeoTIFF files to our .npy patch format.

    Steps:
        1. Scan tiff_dir for S2_YYYY_MM.tif files
        2. For each tiff → extract 64×64 patches on a grid
        3. Save patches + build sequence_index.csv

    Args:
        tiff_dir:   Where you downloaded the GeoTIFFs from Drive
        output_dir: Where to save .npy patches
    """
    try:
        import rasterio
        from rasterio.windows import Window
    except ImportError:
        logger.error("rasterio not installed. Run: pip install rasterio")
        return

    tiff_path = Path(tiff_dir)
    out_path = Path(output_dir)
    patch_size = cfg["sentinel2"]["patch_size"]  # 64
    seq_len = cfg["dataset"]["sequence_length"]  # 12

    # Find all tiff files sorted by date
    tiffs = sorted(tiff_path.glob("S2_*.tif"))
    if not tiffs:
        logger.warning(f"No GeoTIFF files found in {tiff_dir}")
        logger.info("Download files from Google Drive first:")
        logger.info("  Drive folder: CropSense_S2")
        logger.info(f"  Save to: {tiff_dir}")
        return

    logger.info(f"Found {len(tiffs)} GeoTIFF files.")

    # Parse dates from filenames: S2_2023_01.tif → 2023-01-01
    tiff_dates = []
    for t in tiffs:
        parts = t.stem.split("_")  # ["S2", "2023", "01"]
        date = f"{parts[1]}-{parts[2]}-01"
        tiff_dates.append((date, t))

    # Create output dirs
    out_path.mkdir(parents=True, exist_ok=True)
    (tiff_path.parent / "patches").mkdir(exist_ok=True)

    metadata_rows = []
    saved = 0

    # Open first tiff to get grid dimensions
    with rasterio.open(tiff_dates[0][1]) as src:
        W_total = src.width
        H_total = src.height
        transform = src.transform
        logger.info(f"Tiff dimensions: {W_total} × {H_total} pixels")

    # Sliding grid of patches
    stride = patch_size  # No overlap for now
    n_cols = W_total // stride
    n_rows = H_total // stride
    logger.info(f"Extracting {n_cols * n_rows} patch positions per time step...")

    # Slide window of seq_len across time
    for t_start in range(len(tiff_dates) - seq_len + 1):
        window_tiffs = tiff_dates[t_start : t_start + seq_len]
        start_date = window_tiffs[0][0]
        end_date = window_tiffs[-1][0]

        # For each spatial position
        for row_i in tqdm(range(n_rows), desc=f"Seq {start_date}", leave=False):
            for col_j in range(n_cols):
                x_off = col_j * stride
                y_off = row_i * stride

                seq_patches = []
                valid = True

                for date_str, tiff_file in window_tiffs:
                    try:
                        with rasterio.open(tiff_file) as src:
                            win = Window(x_off, y_off, patch_size, patch_size)
                            patch = src.read(window=win).astype(np.float32)
                            # patch shape: (C, H, W)

                        # Skip if mostly zeros (ocean/masked)
                        if np.mean(patch == 0) > 0.3:
                            valid = False
                            break

                        seq_patches.append(patch)

                    except Exception as e:
                        valid = False
                        break

                if not valid:
                    continue

                # Stack to (T, C, H, W)
                sequence = np.stack(seq_patches, axis=0)

                # Get lat/lon of patch center using affine transform
                px_center = x_off + patch_size // 2
                py_center = y_off + patch_size // 2
                with rasterio.open(window_tiffs[0][1]) as src:
                    lon, lat = src.xy(py_center, px_center)

                seq_name = f"{lat:.4f}_{lon:.4f}_{start_date}"
                seq_dir = out_path / seq_name
                seq_dir.mkdir(exist_ok=True)

                np.save(seq_dir / "sequence.npy", sequence)

                import json

                meta = {
                    "lat": lat,
                    "lon": lon,
                    "start_date": start_date,
                    "end_date": end_date,
                    "seq_len": seq_len,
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
                saved += 1

    # Save sequence index
    df = pd.DataFrame(metadata_rows)
    df.to_csv(out_path / "sequence_index.csv", index=False)

    log_pipeline_step(
        "convert_tiffs_to_patches",
        "SUCCESS",
        {"sequences_saved": saved, "tiffs_processed": len(tiffs)},
    )

    logger.success(
        f"Conversion complete!\n"
        f"  Sequences saved : {saved}\n"
        f"  Index saved     : {out_path}/sequence_index.csv"
    )
    return df


# ─── CLI Entry ────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CropSense GEE Downloader")
    parser.add_argument(
        "--mode",
        choices=["export", "status", "convert"],
        required=True,
        help="export: submit GEE jobs | "
        "status: check progress | "
        "convert: tiff → npy patches",
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument(
        "--months",
        type=int,
        nargs="+",
        default=list(range(1, 13)),
        help="Which months to export e.g. --months 1 2 3",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    init_gee()

    if args.mode == "export":
        export_monthly_composites(cfg, year=args.year, months=args.months)

    elif args.mode == "status":
        check_export_status()

    elif args.mode == "convert":
        tiff_dir = "data/raw/sentinel2/tiffs"
        Path(tiff_dir).mkdir(parents=True, exist_ok=True)
        convert_tiffs_to_patches(cfg, tiff_dir=tiff_dir)
