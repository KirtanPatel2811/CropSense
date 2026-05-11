"""
CropSense — Dataset Assembler
data_pipeline/dataset_assembler.py

Combines Sentinel-2 sequences + Weather windows + Soil vectors
into a unified, model-ready dataset saved as .npz files.

Final dataset structure per sample:
    satellite : (T, C, H, W)   — T time steps, C bands+indices
    weather   : (T, W_days, V) — T steps, window_days, n_vars
    soil      : (P,)           — soil property vector
    label     : scalar         — health score or stress class

Usage:
    python data_pipeline/dataset_assembler.py
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from loguru import logger

sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils.helpers import load_config, ensure_dirs, log_pipeline_step


# ─── Label Generation (Proxy) ────────────────────────────────
# NOTE: In Phase 2 we replace this with real ground truth labels.
# For now we derive a proxy health score from NDVI + LSWI.


def derive_health_label(sequence: np.ndarray, band_names: list) -> float:
    """
    Derive a crop health score [0, 1] from the last time step
    of the satellite sequence using NDVI and LSWI.

    NDVI > 0.5 and LSWI > 0.1 → healthy
    NDVI < 0.2               → stressed

    Returns:
        Float health score in [0, 1]
    """
    try:
        ndvi_idx = band_names.index("NDVI")
        lswi_idx = band_names.index("LSWI")
    except ValueError:
        # Fallback: use first band mean
        return float(np.clip(sequence[-1].mean(), 0, 1))

    last_step = sequence[-1]  # (C, H, W)
    ndvi_mean = float(np.nanmean(last_step[ndvi_idx]))
    lswi_mean = float(np.nanmean(last_step[lswi_idx]))

    # Combine into health score
    ndvi_score = np.clip((ndvi_mean + 1) / 2, 0, 1)  # map [-1,1] → [0,1]
    lswi_score = np.clip((lswi_mean + 1) / 2, 0, 1)
    health = 0.7 * ndvi_score + 0.3 * lswi_score

    return round(float(health), 4)


def health_to_class(score: float) -> int:
    if score < 0.60:
        return 0  # Stressed
    elif score < 0.70:
        return 1  # Moderate
    else:
        return 2  # Healthy


# ─── Weather Aligner ──────────────────────────────────────────


def align_weather_to_sequence(
    weather_df: pd.DataFrame, target_dates: list, window_days: int, variables: list
) -> np.ndarray:
    """
    Build weather windows aligned to sequence time steps.
    Returns array of shape (T, window_days, n_vars).
    """
    weather_df = weather_df.sort_values("date").reset_index(drop=True)
    weather_df["date"] = pd.to_datetime(weather_df["date"])

    windows = []
    for date_str in target_dates:
        target = pd.to_datetime(date_str)
        start = target - pd.Timedelta(days=window_days)
        w_df = weather_df[
            (weather_df["date"] >= start) & (weather_df["date"] < target)
        ][variables]

        if len(w_df) < window_days:
            pad = np.zeros((window_days - len(w_df), len(variables)), dtype=np.float32)
            vals = np.vstack([pad, w_df.values.astype(np.float32)])
        else:
            vals = w_df.tail(window_days).values.astype(np.float32)

        windows.append(vals)

    return np.stack(windows, axis=0)  # (T, window_days, n_vars)


# ─── Core Assembler ───────────────────────────────────────────


def assemble_dataset(config_path: str = "config/config.yaml"):
    """
    Main assembly function:
        1. Load sequence index (from Sentinel-2 pipeline)
        2. For each sequence → load .npy patch stack
        3. Match nearest soil vector
        4. Match weather windows
        5. Derive proxy label
        6. Save unified .npz samples
        7. Split into train / val / test sets

    NOTE: Sentinel-2 sequences must already be downloaded
          from Google Drive into data/raw/sentinel2/
          Weather CSVs must be in data/raw/weather/
          Soil CSV must be in data/raw/soil/
    """
    cfg = load_config(config_path)
    ensure_dirs(cfg)
    out_dir = Path(cfg["paths"]["processed"])
    s2_dir = Path(cfg["paths"]["raw_sentinel2"])
    weather_dir = Path(cfg["paths"]["raw_weather"])
    soil_dir = Path(cfg["paths"]["raw_soil"])

    window_days = cfg["weather"]["window_days"]
    train_r = cfg["dataset"]["train_ratio"]
    val_r = cfg["dataset"]["val_ratio"]

    # ── Load Sequence Index ──
    seq_index_path = s2_dir / "sequence_index.csv"
    if not seq_index_path.exists():
        logger.warning(
            "sequence_index.csv not found in data/raw/sentinel2/.\n"
            "This file is generated after downloading GEE exports.\n"
            "Running assembler in DEMO MODE with synthetic data."
        )
        _run_demo_mode(out_dir, cfg)
        return

    seq_df = pd.read_csv(seq_index_path)
    logger.info(f"Loaded {len(seq_df)} sequences from index.")

    # ── Load Soil Data ──
    soil_df = pd.read_csv(soil_dir / "soil_all_points.csv")
    soil_props = cfg["soil"]["properties"]
    soil_norm = np.load(soil_dir / "soil_normalized.npy")

    with open(soil_dir / "soil_norm_stats.json") as f:
        soil_stats = json.load(f)

    # ── Load Weather Norm Stats ──
    with open(weather_dir / "normalization_stats.json") as f:
        weather_stats = json.load(f)

    # ── KDTree for nearest soil point ──
    from scipy.spatial import KDTree

    soil_tree = KDTree(soil_df[["lat", "lon"]].values)
    soil_coords = soil_df[["lat", "lon"]].values

    # ── Band names for label derivation ──
    # ── Band names for label derivation ──
    sample_meta_path = next(s2_dir.glob("*/metadata.json"), None)
    if sample_meta_path:
        with open(sample_meta_path) as f:
            meta_data = json.load(f)
            band_names = meta_data.get(
                "bands",
                [b for b in cfg["sentinel2"]["bands"] if b != "SCL"]
                + ["NDVI", "EVI", "LSWI", "SAVI", "NDRE", "NDWI"],
            )
    else:
        band_names = [b for b in cfg["sentinel2"]["bands"] if b != "SCL"] + [
            "NDVI",
            "EVI",
            "LSWI",
            "SAVI",
            "NDRE",
            "NDWI",
        ]

    # ── Assemble Samples ──
    samples = []
    skipped = 0

    logger.info("Assembling multimodal samples...")

    for _, row in tqdm(seq_df.iterrows(), total=len(seq_df), desc="Assembly"):
        seq_path = Path(row["path"]) / "sequence.npy"
        if not seq_path.exists():
            skipped += 1
            continue

        # Load satellite sequence (T, C, H, W)
        satellite = np.load(seq_path).astype(np.float32)

        # Get sequence dates
        start_dt = pd.to_datetime(row["start_date"])
        seq_len = cfg["dataset"]["sequence_length"]
        dates = pd.date_range(start=start_dt, periods=seq_len, freq="MS")
        date_strs = dates.strftime("%Y-%m-%d").tolist()

        # Load matching weather CSV
        # Load nearest weather CSV (coarse grid → nearest neighbour)
        lat, lon = row["lat"], row["lon"]
        w_file = weather_dir / f"weather_{lat:.4f}_{lon:.4f}.csv"

        if not w_file.exists():
            # Find nearest available weather point
            weather_csvs = list(weather_dir.glob("weather_*.csv"))
            if not weather_csvs:
                skipped += 1
                continue
            best_file = None
            best_dist = float("inf")
            for wf in weather_csvs:
                parts = wf.stem.split("_")  # weather_lat_lon
                try:
                    wlat = float(parts[1])
                    wlon = float(parts[2])
                    dist = (wlat - lat) ** 2 + (wlon - lon) ** 2
                    if dist < best_dist:
                        best_dist = dist
                        best_file = wf
                except:
                    continue
            w_file = best_file

        if w_file is None:
            skipped += 1
            continue

        w_df = pd.read_csv(w_file, parse_dates=["date"])
        w_vars = [c for c in w_df.columns if c not in ["date", "lat", "lon"]]
        weather = align_weather_to_sequence(w_df, date_strs, window_days, w_vars)

        # Normalize weather
        mean = np.array(weather_stats["mean"][: len(w_vars)], dtype=np.float32)
        std = np.array(weather_stats["std"][: len(w_vars)], dtype=np.float32)
        weather = (weather - mean) / (std + 1e-8)

        # Nearest soil vector
        _, soil_idx = soil_tree.query([lat, lon])
        soil_vec = soil_norm[soil_idx].astype(np.float32)

        # Derive label
        health_score = derive_health_label(satellite, band_names)
        stress_class = health_to_class(health_score)

        samples.append(
            {
                "seq_id": row["seq_id"],
                "lat": lat,
                "lon": lon,
                "start_date": row["start_date"],
                "satellite": satellite,
                "weather": weather,
                "soil": soil_vec,
                "health_score": health_score,
                "stress_class": stress_class,
            }
        )

    logger.info(f"Assembly complete: {len(samples)} samples | {skipped} skipped.")

    # ── Train / Val / Test Split ──
    _save_splits(samples, out_dir, train_r, val_r, cfg)


def _save_splits(samples: list, out_dir: Path, train_r: float, val_r: float, cfg: dict):
    """Split samples and save as .npz files."""

    indices = list(range(len(samples)))
    train_idx, temp_idx = train_test_split(
        indices, train_size=train_r, random_state=42, shuffle=True
    )
    val_size = val_r / (1 - train_r)
    val_idx, test_idx = train_test_split(temp_idx, train_size=val_size, random_state=42)

    splits = {"train": train_idx, "val": val_idx, "test": test_idx}

    for split_name, idxs in splits.items():
        split_dir = out_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)

        sat_list, wea_list, soil_list = [], [], []
        score_list, class_list, meta = [], [], []

        for i in idxs:
            s = samples[i]
            sat_list.append(s["satellite"])
            wea_list.append(s["weather"])
            soil_list.append(s["soil"])
            score_list.append(s["health_score"])
            class_list.append(s["stress_class"])
            meta.append(
                {
                    "seq_id": s["seq_id"],
                    "lat": s["lat"],
                    "lon": s["lon"],
                    "start_date": s["start_date"],
                }
            )

        np.savez_compressed(
            split_dir / f"{split_name}_dataset.npz",
            satellite=np.array(sat_list),
            weather=np.array(wea_list),
            soil=np.array(soil_list),
            health_score=np.array(score_list),
            stress_class=np.array(class_list),
        )
        pd.DataFrame(meta).to_csv(split_dir / f"{split_name}_meta.csv", index=False)

        logger.success(
            f"{split_name.upper():5s} → {len(idxs):4d} samples | "
            f"satellite: {np.array(sat_list).shape} | "
            f"weather: {np.array(wea_list).shape} | "
            f"soil: {np.array(soil_list).shape}"
        )

    log_pipeline_step(
        "assemble_dataset",
        "SUCCESS",
        {
            "total": len(samples),
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx),
        },
    )


def _run_demo_mode(out_dir: Path, cfg: dict):
    """
    Generate synthetic samples for pipeline testing.
    Runs when GEE sequences are not yet downloaded.
    Shapes match exactly what the real assembler produces.
    """
    logger.info("DEMO MODE — generating 200 synthetic samples for pipeline testing.")

    T = cfg["dataset"]["sequence_length"]
    C = len([b for b in cfg["sentinel2"]["bands"] if b != "SCL"]) + 6
    H = W = cfg["sentinel2"]["patch_size"]
    W_days = cfg["weather"]["window_days"]
    V = len(cfg["weather"]["variables"]) + 6  # +6 engineered features
    P = len(cfg["soil"]["properties"])

    n = 200
    samples = []
    for i in range(n):
        satellite = np.random.rand(T, C, H, W).astype(np.float32)
        weather = np.random.randn(T, W_days, V).astype(np.float32)
        soil = np.random.randn(P).astype(np.float32)
        health_score = float(np.random.rand())
        stress_class = health_to_class(health_score)
        samples.append(
            {
                "seq_id": f"demo_{i:04d}",
                "lat": 22.0,
                "lon": 72.0,
                "start_date": "2022-01-01",
                "satellite": satellite,
                "weather": weather,
                "soil": soil,
                "health_score": health_score,
                "stress_class": stress_class,
            }
        )

    _save_splits(
        samples,
        out_dir,
        cfg["dataset"]["train_ratio"],
        cfg["dataset"]["val_ratio"],
        cfg,
    )
    logger.success("DEMO MODE complete — dataset structure validated!")


# ─── CLI Entry ────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CropSense Dataset Assembler")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()
    assemble_dataset(config_path=args.config)
