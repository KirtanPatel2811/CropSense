"""
CropSense — Full Fusion Model
models/fusion_model.py

Combines CNN spatial features + LSTM temporal features + Soil vector
into final predictions:
    1. Health Score  (regression,  0-1 continuous)
    2. Stress Class  (classification, 3 classes: Healthy/Moderate/Stressed)

Architecture Overview:
    Satellite (B,T,C,H,W) ──► TemporalCNNEncoder ──► (B,T,256) ──┐
                                                                    ├──► LSTMBranch ──► (B,256)
    Weather   (B,T,W,V)   ──────────────────────────────────────── ┘                       │
                                                                                            ├──► FusionHead ──► predictions
    Soil      (B,8)        ──► SoilMLP ──► (B,64) ─────────────────────────────────────── ┘
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from models.cnn_encoder import TemporalCNNEncoder
from models.lstm_branch import LSTMBranch


# ─── Soil MLP ─────────────────────────────────────────────────


class SoilMLP(nn.Module):
    """
    Small MLP to embed the static soil property vector.

    Input:  (B, n_soil_props)   e.g. (B, 8)
    Output: (B, soil_dim)
    """

    def __init__(self, n_soil_props: int = 8, soil_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_soil_props, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, soil_dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm(soil_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


# ─── Fusion Head ──────────────────────────────────────────────


class FusionHead(nn.Module):
    """
    Final fusion + prediction heads.

    Takes concatenated [temporal_context | soil_embedding]
    and produces:
        - health_score : (B, 1)    continuous regression
        - stress_logits: (B, 3)    classification logits

    Shared backbone → two separate heads (multi-task learning).
    """

    def __init__(
        self,
        temporal_dim: int = 256,
        soil_dim: int = 64,
        hidden_dim: int = 256,
        n_classes: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()

        fused_dim = temporal_dim + soil_dim

        # ── Shared backbone ───────────────────────────────────
        self.shared = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim // 2),
        )

        # ── Regression head: health score ─────────────────────
        self.regression_head = nn.Sequential(
            nn.Linear(hidden_dim // 2, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
            nn.Sigmoid(),  # Output in [0, 1]
        )

        # ── Classification head: stress class ─────────────────
        self.classification_head = nn.Sequential(
            nn.Linear(hidden_dim // 2, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, n_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, temporal: torch.Tensor, soil: torch.Tensor) -> tuple:
        """
        Args:
            temporal : (B, temporal_dim)
            soil     : (B, soil_dim)
        Returns:
            health_score  : (B, 1)  — sigmoid output [0,1]
            stress_logits : (B, 3)  — raw logits for CE loss
        """
        x = torch.cat([temporal, soil], dim=-1)
        shared = self.shared(x)

        health_score = self.regression_head(shared)
        stress_logits = self.classification_head(shared)

        return health_score, stress_logits


# ─── Full CropSense Model ─────────────────────────────────────


class CropSenseModel(nn.Module):
    """
    Full CropSense multi-modal fusion model.

    Inputs:
        satellite : (B, T, C, H, W)    Sentinel-2 patch sequences
        weather   : (B, T, W_days, V)  Weather windows per time step
        soil      : (B, P)             Soil property vector

    Outputs:
        health_score  : (B, 1)         Continuous health score [0,1]
        stress_logits : (B, 3)         Stress class logits
        sat_weights   : (B, T)         Satellite attention weights
        wea_weights   : (B, T)         Weather attention weights
    """

    def __init__(
        self,
        # Satellite
        in_channels: int = 16,
        cnn_feature_dim: int = 256,
        # Temporal
        sat_temporal_dim: int = 256,
        weather_dim: int = 128,
        lstm_out_dim: int = 256,
        window_days: int = 30,
        n_weather_vars: int = 15,
        # Soil
        n_soil_props: int = 8,
        soil_dim: int = 64,
        # Head
        hidden_dim: int = 256,
        n_classes: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()

        # ── 1. Spatial encoder (shared across T) ──────────────
        self.cnn_encoder = TemporalCNNEncoder(
            in_channels=in_channels,
            feature_dim=cnn_feature_dim,
            dropout=dropout,
        )

        # ── 2. Temporal LSTM branch ───────────────────────────
        self.lstm_branch = LSTMBranch(
            cnn_feature_dim=cnn_feature_dim,
            sat_temporal_dim=sat_temporal_dim,
            weather_dim=weather_dim,
            window_days=window_days,
            n_vars=n_weather_vars,
            lstm_out_dim=lstm_out_dim,
            dropout=dropout,
        )

        # ── 3. Soil MLP ───────────────────────────────────────
        self.soil_mlp = SoilMLP(
            n_soil_props=n_soil_props,
            soil_dim=soil_dim,
            dropout=dropout,
        )

        # ── 4. Fusion + prediction heads ─────────────────────
        self.fusion_head = FusionHead(
            temporal_dim=lstm_out_dim,
            soil_dim=soil_dim,
            hidden_dim=hidden_dim,
            n_classes=n_classes,
            dropout=dropout,
        )

    def forward(
        self, satellite: torch.Tensor, weather: torch.Tensor, soil: torch.Tensor
    ) -> tuple:
        """
        Full forward pass.

        Args:
            satellite : (B, T, C, H, W)
            weather   : (B, T, W_days, V)
            soil      : (B, P)

        Returns:
            health_score  : (B, 1)
            stress_logits : (B, 3)
            sat_weights   : (B, T)   attention — for interpretability
            wea_weights   : (B, T)   attention — for interpretability
        """
        # ── Spatial features for each time step ───────────────
        cnn_feats = self.cnn_encoder(satellite)  # (B, T, cnn_feature_dim)

        # ── Temporal fusion of satellite + weather ────────────
        temporal, sat_w, wea_w = self.lstm_branch(
            cnn_feats, weather
        )  # (B, lstm_out_dim)

        # ── Soil embedding ────────────────────────────────────
        soil_emb = self.soil_mlp(soil)  # (B, soil_dim)

        # ── Final prediction ──────────────────────────────────
        health_score, stress_logits = self.fusion_head(temporal, soil_emb)

        return health_score, stress_logits, sat_w, wea_w

    def count_parameters(self) -> dict:
        """Return parameter counts per module."""
        return {
            "cnn_encoder": sum(p.numel() for p in self.cnn_encoder.parameters()),
            "lstm_branch": sum(p.numel() for p in self.lstm_branch.parameters()),
            "soil_mlp": sum(p.numel() for p in self.soil_mlp.parameters()),
            "fusion_head": sum(p.numel() for p in self.fusion_head.parameters()),
            "total": sum(p.numel() for p in self.parameters()),
        }


# ─── Loss Function ────────────────────────────────────────────


class CropSenseLoss(nn.Module):
    """
    Multi-task loss combining regression + classification.

        Total = α × MSE(health_score) + β × CrossEntropy(stress_class)

    α and β are tunable weights (default 0.5 each).
    """

    def __init__(
        self, alpha: float = 0.5, beta: float = 0.5, class_weights: torch.Tensor = None
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.mse = nn.MSELoss()
        self.ce = nn.CrossEntropyLoss(weight=class_weights)

    def forward(
        self,
        health_pred: torch.Tensor,
        stress_logits: torch.Tensor,
        health_target: torch.Tensor,
        stress_target: torch.Tensor,
    ) -> tuple:
        """
        Args:
            health_pred   : (B, 1)   predicted score
            stress_logits : (B, 3)   predicted logits
            health_target : (B,)     ground truth score
            stress_target : (B,)     ground truth class (long)

        Returns:
            total_loss, regression_loss, classification_loss
        """
        reg_loss = self.mse(health_pred.squeeze(-1), health_target.float())
        cls_loss = self.ce(stress_logits, stress_target.long())
        total = self.alpha * reg_loss + self.beta * cls_loss

        return total, reg_loss, cls_loss


# ─── Quick Sanity Check ───────────────────────────────────────

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Testing CropSenseModel on {device}...")

    B, T = 4, 12
    C = 16
    H = W = 64
    W_days = 30
    V = 15
    P = 8

    model = CropSenseModel(
        in_channels=C,
        window_days=W_days,
        n_weather_vars=V,
        n_soil_props=P,
    ).to(device)

    # Dummy inputs
    satellite = torch.randn(B, T, C, H, W).to(device)
    weather = torch.randn(B, T, W_days, V).to(device)
    soil = torch.randn(B, P).to(device)

    # Forward pass
    health, logits, sat_w, wea_w = model(satellite, weather, soil)

    print(f"\nInput shapes:")
    print(f"  satellite : {tuple(satellite.shape)}")
    print(f"  weather   : {tuple(weather.shape)}")
    print(f"  soil      : {tuple(soil.shape)}")

    print(f"\nOutput shapes:")
    print(
        f"  health_score  : {tuple(health.shape)}   range [{health.min():.3f}, {health.max():.3f}]"
    )
    print(f"  stress_logits : {tuple(logits.shape)}")
    print(f"  sat_weights   : {tuple(sat_w.shape)}   sum={sat_w.sum(-1).mean():.3f}")
    print(f"  wea_weights   : {tuple(wea_w.shape)}   sum={wea_w.sum(-1).mean():.3f}")

    # Loss test
    criterion = CropSenseLoss(alpha=0.5, beta=0.5)
    health_target = torch.rand(B).to(device)
    stress_target = torch.randint(0, 3, (B,)).to(device)
    total, reg, cls = criterion(health, logits, health_target, stress_target)

    print(f"\nLoss test:")
    print(f"  Total loss : {total.item():.4f}")
    print(f"  Regression : {reg.item():.4f}")
    print(f"  Class loss : {cls.item():.4f}")

    # Parameter count
    params = model.count_parameters()
    print(f"\nParameter counts:")
    for k, v in params.items():
        print(f"  {k:15s}: {v:>10,}")

    print("\nCropSense Fusion Model OK ✅")
