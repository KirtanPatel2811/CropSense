"""
CropSense — CNN Encoder (Spatial Feature Extractor)
models/cnn_encoder.py

Takes a single time-step satellite patch (C, H, W) and extracts
a rich spatial feature vector. Uses a lightweight ResNet-style
architecture adapted for multi-spectral input (16 bands).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Standard residual block with BatchNorm and ReLU."""

    def __init__(self, channels: int, dropout: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.block(x))


class CNNEncoder(nn.Module):
    """
    Multi-spectral CNN Encoder.

    Architecture:
        Stem conv → Stage1 (32ch) → Stage2 (64ch) → Stage3 (128ch)
        → Global Average Pooling → Feature vector (feature_dim,)

    Input:  (B, C, H, W)  — B=batch, C=16 bands, H=W=64
    Output: (B, feature_dim)
    """

    def __init__(
        self, in_channels: int = 16, feature_dim: int = 256, dropout: float = 0.1
    ):
        super().__init__()

        self.feature_dim = feature_dim

        # ── Stem: adapt multi-spectral input ──────────────────
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        # ── Stage 1: 32 channels ──────────────────────────────
        self.stage1 = nn.Sequential(
            ResidualBlock(32, dropout),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # ── Stage 2: 64 channels ──────────────────────────────
        self.stage2 = nn.Sequential(
            ResidualBlock(64, dropout),
            ResidualBlock(64, dropout),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        # ── Stage 3: 128 channels ─────────────────────────────
        self.stage3 = nn.Sequential(
            ResidualBlock(128, dropout),
            ResidualBlock(128, dropout),
        )

        # ── Global Average Pool + Project ─────────────────────
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.project = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) — single time-step patch
        Returns:
            features: (B, feature_dim)
        """
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.gap(x)
        x = self.project(x)
        return x


class TemporalCNNEncoder(nn.Module):
    """
    Applies CNNEncoder to each time step independently.
    Shares weights across time steps (parameter efficient).

    Input:  (B, T, C, H, W)
    Output: (B, T, feature_dim)
    """

    def __init__(
        self, in_channels: int = 16, feature_dim: int = 256, dropout: float = 0.1
    ):
        super().__init__()
        self.encoder = CNNEncoder(in_channels, feature_dim, dropout)
        self.feature_dim = feature_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, C, H, W)
        Returns:
            (B, T, feature_dim)
        """
        B, T, C, H, W = x.shape
        x_flat = x.view(B * T, C, H, W)  # (B*T, C, H, W)
        feats = self.encoder(x_flat)  # (B*T, feature_dim)
        return feats.view(B, T, self.feature_dim)  # (B, T, feature_dim)


# ─── Quick Sanity Check ───────────────────────────────────────

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Testing CNNEncoder on {device}...")

    # Single time step
    model = CNNEncoder(in_channels=16, feature_dim=256).to(device)
    x = torch.randn(4, 16, 64, 64).to(device)
    out = model(x)
    print(f"CNNEncoder     | Input: {tuple(x.shape)} → Output: {tuple(out.shape)}")

    # Temporal (all time steps)
    t_model = TemporalCNNEncoder(in_channels=16, feature_dim=256).to(device)
    x_t = torch.randn(4, 12, 16, 64, 64).to(device)
    out_t = t_model(x_t)
    print(f"TemporalCNNEnc | Input: {tuple(x_t.shape)} → Output: {tuple(out_t.shape)}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"CNN Parameters : {total_params:,}")
    print("CNN Encoder OK ✅")
