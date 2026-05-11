"""
CropSense — Training Pipeline
models/train.py

Full training loop with:
    - MLflow experiment tracking
    - Learning rate scheduling
    - Early stopping
    - Checkpoint saving
    - Validation metrics per epoch

Usage:
    python models/train.py
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    mean_squared_error,
)
import mlflow
import mlflow.pytorch
from loguru import logger

sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils.helpers import load_config, ensure_dirs, log_pipeline_step
from models.fusion_model import CropSenseModel, CropSenseLoss


# ─── Dataset ──────────────────────────────────────────────────


class CropSenseDataset(Dataset):
    """
    Loads pre-assembled .npz files from data/processed/{split}/

    Each sample contains:
        satellite    : (T, C, H, W)
        weather      : (T, W_days, V)
        soil         : (P,)
        health_score : scalar float
        stress_class : scalar int  {0, 1, 2}
    """

    def __init__(self, npz_path: str):
        data = np.load(npz_path)
        self.satellite = torch.tensor(data["satellite"], dtype=torch.float32)
        self.weather = torch.tensor(data["weather"], dtype=torch.float32)
        self.soil = torch.tensor(data["soil"], dtype=torch.float32)
        self.health_score = torch.tensor(data["health_score"], dtype=torch.float32)
        self.stress_class = torch.tensor(data["stress_class"], dtype=torch.long)

        logger.info(
            f"Dataset loaded: {len(self)} samples | "
            f"sat={tuple(self.satellite.shape[1:])} | "
            f"weather={tuple(self.weather.shape[1:])} | "
            f"soil={tuple(self.soil.shape[1:])}"
        )

    def __len__(self):
        return len(self.satellite)

    def __getitem__(self, idx):
        return {
            "satellite": self.satellite[idx],
            "weather": self.weather[idx],
            "soil": self.soil[idx],
            "health_score": self.health_score[idx],
            "stress_class": self.stress_class[idx],
        }


# ─── Metrics ──────────────────────────────────────────────────


def compute_metrics(
    health_preds: list, health_targets: list, class_preds: list, class_targets: list
) -> dict:
    """Compute all evaluation metrics for one epoch."""

    hp = np.nan_to_num(np.array(health_preds), nan=0.5)
    ht = np.nan_to_num(np.array(health_targets), nan=0.5)
    cp = np.array(class_preds)
    ct = np.array(class_targets)

    mse = mean_squared_error(ht, hp)
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(hp - ht)))

    # R² score
    ss_res = np.sum((ht - hp) ** 2)
    ss_tot = np.sum((ht - np.mean(ht)) ** 2)
    r2 = float(1 - ss_res / (ss_tot + 1e-8))

    acc = float(accuracy_score(ct, cp))
    f1 = float(f1_score(ct, cp, average="macro", zero_division=0))

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "acc": round(acc, 4),
        "f1": round(f1, 4),
    }


# ─── Early Stopping ───────────────────────────────────────────


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


# ─── Training Utilities ───────────────────────────────────────


def run_epoch(model, loader, criterion, optimizer, device, is_train: bool) -> tuple:
    """Run one full epoch. Returns (avg_loss, metrics_dict)."""

    model.train() if is_train else model.eval()

    total_loss = 0.0
    health_preds, health_targets = [], []
    class_preds, class_targets = [], []

    ctx = torch.enable_grad() if is_train else torch.no_grad()

    with ctx:
        for batch in tqdm(
            loader, desc="Train" if is_train else "Val ", leave=False, ncols=80
        ):
            sat = torch.nan_to_num(
                batch["satellite"].to(device), nan=0.0, posinf=1.0, neginf=0.0
            )
            wea = torch.nan_to_num(
                batch["weather"].to(device), nan=0.0, posinf=1.0, neginf=-1.0
            )
            soil = torch.nan_to_num(
                batch["soil"].to(device), nan=0.0, posinf=1.0, neginf=0.0
            )
            # Replace NaN with band mean (not zero — zero kills gradients)
            for b in range(sat.shape[2]):
                band = sat[:, :, b, :, :]
                band_mean = torch.nanmean(band)
                if torch.isnan(band_mean):
                    band_mean = torch.tensor(0.1)
                sat[:, :, b, :, :] = torch.nan_to_num(band, nan=band_mean.item())
            wea = torch.nan_to_num(wea, nan=0.0)
            soil = torch.nan_to_num(soil, nan=0.0)
            h_tgt = batch["health_score"].to(device)
            c_tgt = batch["stress_class"].to(device)

            health, logits, _, _ = model(sat, wea, soil)
            # Replace NaN in predictions with neutral value
            health = torch.nan_to_num(health, nan=0.5)
            logits = torch.nan_to_num(logits, nan=0.0)
            loss, _, _ = criterion(health, logits, h_tgt, c_tgt)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                # Check gradients are flowing
                total_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                optimizer.step()

            total_loss += loss.item()

            health_preds.extend(health.squeeze(-1).cpu().detach().numpy())
            health_targets.extend(h_tgt.cpu().numpy())
            class_preds.extend(logits.argmax(-1).cpu().detach().numpy())
            class_targets.extend(c_tgt.cpu().numpy())

    avg_loss = total_loss / len(loader)
    metrics = compute_metrics(health_preds, health_targets, class_preds, class_targets)
    return avg_loss, metrics


# ─── Main Training Function ───────────────────────────────────


def train(config_path: str = "config/config.yaml"):
    """
    Full training pipeline:
        1. Load data
        2. Init model, optimizer, scheduler
        3. MLflow experiment tracking
        4. Train loop with early stopping
        5. Save best checkpoint
        6. Final evaluation on test set
    """
    cfg = load_config(config_path)
    ensure_dirs(cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on: {device}")

    processed = Path(cfg["paths"]["processed"])

    # ── Hyperparameters ────────────────────────────────────────
    hparams = {
        "batch_size": 4,
        "epochs": 50,
        "lr": 1e-4,  # Lower LR
        "weight_decay": 1e-5,
        "patience": 10,
        "alpha": 0.3,  # Less regression weight
        "beta": 0.7,  # More classification weight
        "dropout": 0.2,
        "cnn_feat_dim": 128,  # Smaller model
        "lstm_out_dim": 128,
        "weather_dim": 64,
        "soil_dim": 32,
    }

    # ── Data ───────────────────────────────────────────────────
    train_ds = CropSenseDataset(processed / "train" / "train_dataset.npz")
    val_ds = CropSenseDataset(processed / "val" / "val_dataset.npz")
    test_ds = CropSenseDataset(processed / "test" / "test_dataset.npz")

    train_loader = DataLoader(
        train_ds,
        batch_size=hparams["batch_size"],
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=hparams["batch_size"], shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_ds, batch_size=hparams["batch_size"], shuffle=False, num_workers=0
    )

    # Infer dims from first sample
    sample = train_ds[0]
    T, C, H, W = sample["satellite"].shape
    _, W_days, V = sample["weather"].shape
    P = sample["soil"].shape[0]

    logger.info(f"Data dims — T:{T} C:{C} H:{H} W:{W} W_days:{W_days} V:{V} P:{P}")

    # ── Model ──────────────────────────────────────────────────
    model = CropSenseModel(
        in_channels=C,
        cnn_feature_dim=hparams["cnn_feat_dim"],
        sat_temporal_dim=hparams["cnn_feat_dim"],
        weather_dim=hparams["weather_dim"],
        lstm_out_dim=hparams["lstm_out_dim"],
        window_days=W_days,
        n_weather_vars=V,
        n_soil_props=P,
        soil_dim=hparams["soil_dim"],
        dropout=hparams["dropout"],
    ).to(device)

    # Weighted loss to handle class imbalance
    class_weights = torch.tensor([100.0, 1.0, 0.8], dtype=torch.float32).to(device)
    criterion = CropSenseLoss(
        alpha=hparams["alpha"], beta=hparams["beta"], class_weights=class_weights
    )
    optimizer = AdamW(
        model.parameters(), lr=hparams["lr"], weight_decay=hparams["weight_decay"]
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=hparams["epochs"], eta_min=1e-6)
    stopper = EarlyStopping(patience=hparams["patience"])

    params = model.count_parameters()
    logger.info(f"Total parameters: {params['total']:,}")

    # ── MLflow ─────────────────────────────────────────────────
    mlflow.set_experiment("CropSense")
    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)
    best_ckpt = ckpt_dir / "best_model.pt"

    with mlflow.start_run(run_name="CropSense_v1"):
        mlflow.log_params(hparams)
        mlflow.log_param("device", str(device))
        mlflow.log_param("total_params", params["total"])
        mlflow.log_param("train_size", len(train_ds))
        mlflow.log_param("val_size", len(val_ds))

        best_val_loss = float("inf")
        history = []

        logger.info("Starting training...")

        for epoch in range(1, hparams["epochs"] + 1):

            train_loss, train_m = run_epoch(
                model, train_loader, criterion, optimizer, device, True
            )
            val_loss, val_m = run_epoch(
                model, val_loader, criterion, None, device, False
            )

            scheduler.step()
            lr = scheduler.get_last_lr()[0]

            # ── Log to MLflow ──────────────────────────────────
            mlflow.log_metrics(
                {
                    "train_loss": round(train_loss, 4),
                    "val_loss": round(val_loss, 4),
                    "val_r2": val_m["r2"],
                    "val_rmse": val_m["rmse"],
                    "val_acc": val_m["acc"],
                    "val_f1": val_m["f1"],
                    "lr": round(lr, 8),
                },
                step=epoch,
            )

            # ── Save best checkpoint ───────────────────────────
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "val_loss": val_loss,
                        "val_metrics": val_m,
                        "hparams": hparams,
                    },
                    best_ckpt,
                )
                star = " ⭐"
            else:
                star = ""

            logger.info(
                f"Epoch {epoch:03d}/{hparams['epochs']} | "
                f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
                f"R²: {val_m['r2']:.3f} | Acc: {val_m['acc']:.3f} | "
                f"F1: {val_m['f1']:.3f} | LR: {lr:.2e}{star}"
            )

            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    **val_m,
                }
            )

            # ── Early Stopping ─────────────────────────────────
            if stopper.step(val_loss):
                logger.info(f"Early stopping at epoch {epoch}.")
                break

        # ── Save training history ──────────────────────────────
        hist_df = pd.DataFrame(history)
        hist_df.to_csv(ckpt_dir / "training_history.csv", index=False)
        mlflow.log_artifact(str(ckpt_dir / "training_history.csv"))

        # ── Final Test Evaluation ──────────────────────────────
        logger.info("Loading best checkpoint for test evaluation...")
        ckpt = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state"])

        test_loss, test_m = run_epoch(
            model, test_loader, criterion, None, device, False
        )

        mlflow.log_metrics(
            {
                "test_loss": round(test_loss, 4),
                "test_r2": test_m["r2"],
                "test_rmse": test_m["rmse"],
                "test_acc": test_m["acc"],
                "test_f1": test_m["f1"],
            }
        )

        mlflow.pytorch.log_model(model, "cropsense_model")

        logger.success(
            f"\n{'='*55}\n"
            f"  FINAL TEST RESULTS\n"
            f"{'='*55}\n"
            f"  R²    (regression) : {test_m['r2']:.4f}\n"
            f"  RMSE  (regression) : {test_m['rmse']:.4f}\n"
            f"  MAE   (regression) : {test_m['mae']:.4f}\n"
            f"  Acc   (3-class)    : {test_m['acc']:.4f}\n"
            f"  F1    (3-class)    : {test_m['f1']:.4f}\n"
            f"{'='*55}"
        )

        log_pipeline_step("train", "SUCCESS", test_m)

    return model, hist_df, test_m


# ─── CLI Entry ────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CropSense Training")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()
    train(config_path=args.config)
