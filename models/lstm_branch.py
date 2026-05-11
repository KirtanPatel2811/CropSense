"""
CropSense — LSTM Branch (Temporal Feature Processor)
models/lstm_branch.py

Processes TWO temporal streams:
    1. CNN features     : (B, T, 256)  — from TemporalCNNEncoder
    2. Weather sequence : (B, T, W, V) — windowed weather per time step

Both are passed through Bi-LSTM layers and fused into a
single temporal context vector per sample.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── Weather Encoder ──────────────────────────────────────────


class WeatherEncoder(nn.Module):
    """
    Encodes a rolling weather window into a fixed vector per time step.

    Input:  (B, T, W_days, n_vars) — W_days=30, n_vars=15
    Output: (B, T, weather_dim)

    Strategy:
        For each time step, flatten the W_days × n_vars window
        and pass through a small MLP to get a compact weather vector.
        Then a Bi-LSTM captures temporal dependencies across T steps.
    """

    def __init__(
        self,
        window_days: int = 30,
        n_vars: int = 15,
        hidden_dim: int = 64,
        weather_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.window_days = window_days
        self.n_vars = n_vars
        input_size = window_days * n_vars

        # Per-timestep MLP to compress window
        self.window_mlp = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, hidden_dim),
            nn.ReLU(inplace=True),
        )

        # Bi-LSTM across time steps
        self.bilstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=weather_dim // 2,  # //2 because bidirectional
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        self.norm = nn.LayerNorm(weather_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, W_days, n_vars)
        Returns:
            (B, T, weather_dim)
        """
        B, T, W, V = x.shape

        # Flatten window for each time step
        x_flat = x.view(B, T, W * V)  # (B, T, W*V)

        # Compress each window independently (apply MLP over T)
        x_mlp = self.window_mlp(x_flat.view(B * T, W * V)).view(
            B, T, -1
        )  # (B, T, hidden_dim)

        # Bi-LSTM across time
        out, _ = self.bilstm(x_mlp)  # (B, T, weather_dim)
        return self.norm(out)


# ─── Satellite Temporal Encoder ───────────────────────────────


class SatelliteTemporalEncoder(nn.Module):
    """
    Applies Bi-LSTM to CNN feature sequence to capture
    temporal crop dynamics across satellite revisits.

    Input:  (B, T, cnn_feature_dim)   — e.g. (B, 12, 256)
    Output: (B, T, sat_temporal_dim)
    """

    def __init__(
        self,
        cnn_feature_dim: int = 256,
        sat_temporal_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.bilstm = nn.LSTM(
            input_size=cnn_feature_dim,
            hidden_size=sat_temporal_dim // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.norm = nn.LayerNorm(sat_temporal_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, cnn_feature_dim)
        Returns:
            (B, T, sat_temporal_dim)
        """
        out, _ = self.bilstm(x)
        return self.norm(out)


# ─── Temporal Attention ───────────────────────────────────────


class TemporalAttention(nn.Module):
    """
    Learns which time steps are most important for crop health prediction.
    Critical for early warning: model should attend to stress onset steps.

    Input:  (B, T, dim)
    Output: (B, dim)  — weighted sum over T
    """

    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            context:  (B, dim)    — attended feature vector
            weights:  (B, T)      — attention weights (interpretable!)
        """
        scores = self.attn(x).squeeze(-1)  # (B, T)
        weights = F.softmax(scores, dim=-1)  # (B, T)
        context = (weights.unsqueeze(-1) * x).sum(dim=1)  # (B, dim)
        return context, weights


# ─── Full LSTM Branch ─────────────────────────────────────────


class LSTMBranch(nn.Module):
    """
    Complete temporal processing branch combining:
        - Satellite Bi-LSTM (processes CNN feature sequence)
        - Weather Bi-LSTM   (processes weather windows)
        - Temporal Attention on both streams
        - Cross-modal interaction layer

    Input:
        sat_feats : (B, T, cnn_feature_dim)    from TemporalCNNEncoder
        weather   : (B, T, W_days, n_vars)     raw weather windows

    Output:
        temporal_context : (B, lstm_out_dim)   — fused temporal vector
        sat_weights      : (B, T)              — satellite attention weights
        weather_weights  : (B, T)              — weather attention weights
    """

    def __init__(
        self,
        cnn_feature_dim: int = 256,
        sat_temporal_dim: int = 256,
        weather_dim: int = 128,
        window_days: int = 30,
        n_vars: int = 15,
        lstm_out_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.lstm_out_dim = lstm_out_dim

        # ── Satellite temporal encoder ────────────────────────
        self.sat_encoder = SatelliteTemporalEncoder(
            cnn_feature_dim=cnn_feature_dim,
            sat_temporal_dim=sat_temporal_dim,
            dropout=dropout,
        )

        # ── Weather encoder ───────────────────────────────────
        self.weather_encoder = WeatherEncoder(
            window_days=window_days,
            n_vars=n_vars,
            weather_dim=weather_dim,
            dropout=dropout,
        )

        # ── Temporal attention for each stream ────────────────
        self.sat_attention = TemporalAttention(sat_temporal_dim)
        self.weather_attention = TemporalAttention(weather_dim)

        # ── Cross-modal fusion MLP ────────────────────────────
        fused_dim = sat_temporal_dim + weather_dim
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, lstm_out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.LayerNorm(lstm_out_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, sat_feats: torch.Tensor, weather: torch.Tensor) -> tuple:
        """
        Args:
            sat_feats : (B, T, cnn_feature_dim)
            weather   : (B, T, W_days, n_vars)

        Returns:
            temporal_context : (B, lstm_out_dim)
            sat_weights      : (B, T)
            weather_weights  : (B, T)
        """
        # ── Encode temporal streams ───────────────────────────
        sat_out = self.sat_encoder(sat_feats)  # (B, T, sat_dim)
        weather_out = self.weather_encoder(weather)  # (B, T, weather_dim)

        # ── Attend over time ──────────────────────────────────
        sat_ctx, sat_w = self.sat_attention(sat_out)  # (B, sat_dim)
        wea_ctx, wea_w = self.weather_attention(weather_out)  # (B, weather_dim)

        # ── Fuse both contexts ────────────────────────────────
        combined = torch.cat([sat_ctx, wea_ctx], dim=-1)  # (B, sat+wea)
        output = self.fusion(combined)  # (B, lstm_out_dim)

        return output, sat_w, wea_w


# ─── Quick Sanity Check ───────────────────────────────────────

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Testing LSTMBranch on {device}...")

    B, T = 4, 12
    C_feat = 256  # CNN feature dim
    W_days = 30
    n_vars = 15

    model = LSTMBranch(
        cnn_feature_dim=C_feat,
        sat_temporal_dim=256,
        weather_dim=128,
        window_days=W_days,
        n_vars=n_vars,
        lstm_out_dim=256,
    ).to(device)

    sat_feats = torch.randn(B, T, C_feat).to(device)
    weather = torch.randn(B, T, W_days, n_vars).to(device)

    ctx, sat_w, wea_w = model(sat_feats, weather)

    print(f"sat_feats input : {tuple(sat_feats.shape)}")
    print(f"weather   input : {tuple(weather.shape)}")
    print(f"temporal context: {tuple(ctx.shape)}")
    print(f"sat  attn weights: {tuple(sat_w.shape)}  (sum={sat_w.sum(-1).mean():.3f})")
    print(f"wea  attn weights: {tuple(wea_w.shape)}  (sum={wea_w.sum(-1).mean():.3f})")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"LSTM Parameters  : {total_params:,}")
    print("LSTM Branch OK ✅")
