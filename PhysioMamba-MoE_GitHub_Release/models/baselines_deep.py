"""
Modern Deep Sequence Baselines on the Unified Multimodal 5-Second Stream:
  1. CausalTCN          (Amelard et al., npj Digit. Med. 2021 style dilated causal TCN)
  2. CausalResNet1D     (Multi-scale dilated 1D ResNet)
  3. CausalPatchTST     (Causal Patch Transformer, Nie et al., ICLR 2023)
  4. ConvTransformerFiLM(Dual-branch hybrid Conv-Transformer + Demographic FiLM, Xiong et al., BSPC 2026)
  5. VanillaMamba2      (Standard single-scale Mamba-2 + concat head without Kalman gate / MoE / Weir head)
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from config import CARDIO_DIM, IMU_SPEC_DIM, NUM_SITES, AUX_DIM, DEMO_DIM


def flatten_multimodal_tick(batch: dict) -> torch.Tensor:
    """Flattens [cardio(14), site_spec(4*24=96), site_mask(4), aux(6)] -> [B, H, 120]."""
    c = batch["cardio"]
    B, H, _ = c.shape
    sp = batch["imu_spec"].reshape(B, H, NUM_SITES * IMU_SPEC_DIM)
    sm = batch["site_mask"].float()
    ax = batch["aux"]
    return torch.cat([c, sp, sm, ax], dim=-1)


class TickLayerNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.transpose(1, 2)).transpose(1, 2)


class CausalConvBlock(nn.Module):
    def __init__(self, width: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(width, width, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(width, width, kernel_size, dilation=dilation)
        self.norm1 = TickLayerNorm(width)
        self.norm2 = TickLayerNorm(width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H]
        h = F.silu(self.norm1(self.conv1(F.pad(x, (self.pad, 0)))))
        h = self.drop(F.silu(self.norm2(self.conv2(F.pad(h, (self.pad, 0))))))
        return x + h


class CausalTCNBaseline(nn.Module):
    def __init__(self, in_dim: int = 120, width: int = 64):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(in_dim, width), nn.LayerNorm(width), nn.SiLU())
        self.blocks = nn.ModuleList([CausalConvBlock(width, 3, d) for d in (1, 2, 4, 8, 16)])
        self.head = nn.Sequential(
            nn.Linear(width * 3 + DEMO_DIM, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )

    def forward(self, batch: dict) -> dict:
        x = self.stem(flatten_multimodal_tick(batch)).transpose(1, 2)  # [B, C, H]
        for blk in self.blocks:
            x = blk(x)
        x = x.transpose(1, 2)  # [B, H, C]
        vs = batch["valid_step"].float().unsqueeze(-1)
        x = x * vs
        pooled = torch.cat([
            x[:, -1, :],
            x[:, -12:, :].mean(dim=1),
            (x * vs).sum(dim=1) / vs.sum(dim=1).clamp(min=1.0),
            batch["demo"],
        ], dim=-1)
        raw = self.head(pooled)
        return {"rate": F.softplus(raw[:, 0] + 2.5) + 0.4, "vo2": F.softplus(raw[:, 1])}


class CausalResNet1DBaseline(nn.Module):
    def __init__(self, in_dim: int = 120, width: int = 64):
        super().__init__()
        self.stem = nn.Conv1d(in_dim, width, kernel_size=1)
        self.blocks = nn.ModuleList([CausalConvBlock(width, 5, d, dropout=0.08) for d in (1, 3, 9, 18)])
        self.head = nn.Sequential(
            nn.Linear(width * 3 + DEMO_DIM, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )

    def forward(self, batch: dict) -> dict:
        x = self.stem(flatten_multimodal_tick(batch).transpose(1, 2))
        for blk in self.blocks:
            x = blk(x)
        x = x.transpose(1, 2)
        vs = batch["valid_step"].float().unsqueeze(-1)
        x = x * vs
        pooled = torch.cat([
            x[:, -1, :],
            x[:, -12:, :].mean(dim=1),
            x[:, -12:, :].amax(dim=1),
            batch["demo"],
        ], dim=-1)
        raw = self.head(pooled)
        return {"rate": F.softplus(raw[:, 0] + 2.5) + 0.4, "vo2": F.softplus(raw[:, 1])}


class CausalPatchTSTBaseline(nn.Module):
    """Causal Patch Transformer: 6-tick (30s) patches, stride 3 ticks (15s)."""

    def __init__(self, in_dim: int = 120, d_model: int = 64, n_heads: int = 4, n_layers: int = 3):
        super().__init__()
        self.patch_len = 6
        self.stride = 3
        self.patch_proj = nn.Sequential(nn.Linear(in_dim * self.patch_len, d_model), nn.LayerNorm(d_model))
        self.pos_emb = nn.Parameter(torch.randn(1, 32, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2 + DEMO_DIM, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    def forward(self, batch: dict) -> dict:
        x = flatten_multimodal_tick(batch) * batch["valid_step"].float().unsqueeze(-1)
        # Unfold along time [B, H, C] -> [B, N_p, C, patch_len]
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        B, Np, C, Pl = patches.shape
        tok = self.patch_proj(patches.reshape(B, Np, C * Pl)) + self.pos_emb[:, :Np, :]
        causal_mask = torch.triu(torch.ones((Np, Np), device=x.device, dtype=torch.bool), diagonal=1)
        h = self.encoder(tok, mask=causal_mask)
        pooled = torch.cat([h[:, -1, :], h[:, -4:, :].mean(dim=1), batch["demo"]], dim=-1)
        raw = self.head(pooled)
        return {"rate": F.softplus(raw[:, 0] + 2.5) + 0.4, "vo2": F.softplus(raw[:, 1])}


class ConvTransformerFiLMBaseline(nn.Module):
    """Dual-branch Conv + Causal Transformer modulated by Anthropometric FiLM (Xiong et al., 2026)."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.hr_stem = nn.Sequential(nn.Linear(CARDIO_DIM, width // 2), nn.SiLU())
        self.imu_stem = nn.Sequential(nn.Linear(NUM_SITES * IMU_SPEC_DIM + NUM_SITES, width // 2), nn.SiLU())
        self.conv = CausalConvBlock(width, kernel_size=5, dilation=2)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=width * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.trans = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.film = nn.Sequential(nn.Linear(DEMO_DIM, width * 2))
        self.head = nn.Sequential(nn.Linear(width * 2, 64), nn.SiLU(), nn.Linear(64, 2))

    def forward(self, batch: dict) -> dict:
        c = batch["cardio"]
        B, H, _ = c.shape
        imu_in = torch.cat([batch["imu_spec"].reshape(B, H, -1), batch["site_mask"].float()], dim=-1)
        x = torch.cat([self.hr_stem(c), self.imu_stem(imu_in)], dim=-1)
        x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        gamma, beta = self.film(batch["demo"]).chunk(2, dim=-1)
        x = x * (1.0 + 0.4 * torch.tanh(gamma[:, None, :])) + beta[:, None, :]
        causal_mask = torch.triu(torch.ones((H, H), device=x.device, dtype=torch.bool), diagonal=1)
        h = self.trans(x, mask=causal_mask)
        pooled = torch.cat([h[:, -1, :], h[:, -12:, :].mean(dim=1)], dim=-1)
        raw = self.head(pooled)
        return {"rate": F.softplus(raw[:, 0] + 2.5) + 0.4, "vo2": F.softplus(raw[:, 1])}


class SimpleMamba2Block(nn.Module):
    def __init__(self, width: int = 48, d_state: int = 8, head_dim: int = 8, expand: int = 2, kernel_size: int = 4):
        super().__init__()
        self.inner = width * expand
        self.heads = self.inner // head_dim
        self.head_dim = head_dim
        self.d_state = d_state
        self.kernel_size = kernel_size
        self.conv_width = self.inner + 2 * d_state
        self.norm_in = nn.LayerNorm(width)
        self.in_proj = nn.Linear(width, self.inner + self.conv_width + self.heads, bias=False)
        self.conv = nn.Conv1d(self.conv_width, self.conv_width, kernel_size, groups=self.conv_width)
        dt = torch.exp(torch.rand(self.heads) * math.log(10.0) + math.log(0.01))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.empty(self.heads).uniform_(0.5, 8.0).log())
        self.D = nn.Parameter(torch.ones(self.heads))
        self.norm_out = nn.LayerNorm(self.inner)
        self.out_proj = nn.Linear(self.inner, width, bias=False)

    def forward(self, u_in: torch.Tensor) -> torch.Tensor:
        u = self.norm_in(u_in)
        z, xbc, dt = self.in_proj(u).split((self.inner, self.conv_width, self.heads), dim=-1)
        dt = F.softplus(dt + self.dt_bias).clamp(max=4.0)
        causal = self.conv(F.pad(xbc.transpose(1, 2), (self.kernel_size - 1, 0))).transpose(1, 2)
        x, b, c = F.silu(causal).split((self.inner, self.d_state, self.d_state), dim=-1)
        B, L = u.shape[:2]
        x = x.reshape(B, L, self.heads, self.head_dim).transpose(1, 2)
        cum = torch.cumsum((dt * -self.A_log.exp().clamp(max=10.0)).clamp(min=-30.0), dim=1).transpose(1, 2)
        future = torch.ones((L, L), device=u.device, dtype=torch.bool).triu(1)
        log_decay = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(future, -1e9).clamp(min=-40.0, max=0.0)
        decay = torch.where(future[None, None], torch.zeros_like(log_decay), log_decay.exp())
        cb = torch.bmm(c, b.transpose(1, 2))
        prop = (decay * cb.unsqueeze(1)) @ (x * dt.transpose(1, 2).unsqueeze(-1))
        y = prop + x * self.D.view(1, self.heads, 1, 1)
        y = y.transpose(1, 2).reshape(B, L, self.inner)
        return u_in + self.out_proj(self.norm_out(y * F.silu(z)))


class VanillaMamba2Baseline(nn.Module):
    def __init__(self, in_dim: int = 120, width: int = 48):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, width)
        self.layers = nn.ModuleList([SimpleMamba2Block(width) for _ in range(2)])
        self.out_norm = nn.LayerNorm(width)
        self.head = nn.Sequential(nn.Linear(width * 3 + DEMO_DIM, 48), nn.SiLU(), nn.Linear(48, 2))

    def forward(self, batch: dict) -> dict:
        x = self.in_proj(flatten_multimodal_tick(batch) * batch["valid_step"].float().unsqueeze(-1))
        for lyr in self.layers:
            x = lyr(x)
        x = self.out_norm(x) * batch["valid_step"].float().unsqueeze(-1)
        vs = batch["valid_step"].float().unsqueeze(-1)
        pooled = torch.cat([
            x[:, -1, :],
            x[:, -12:, :].mean(dim=1),
            (x * vs).sum(dim=1) / vs.sum(dim=1).clamp(min=1.0),
            batch["demo"],
        ], dim=-1)
        raw = self.head(pooled)
        return {"rate": F.softplus(raw[:, 0] + 2.5) + 0.4, "vo2": F.softplus(raw[:, 1])}


DEEP_BASELINES = {
    "CausalTCN": CausalTCNBaseline,
    "CausalResNet1D": CausalResNet1DBaseline,
    "CausalPatchTST": CausalPatchTSTBaseline,
    "ConvTransFiLM": ConvTransformerFiLMBaseline,
    "VanillaMamba2": VanillaMamba2Baseline,
}
