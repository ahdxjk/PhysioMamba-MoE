"""Finalized PhysioMamba-MoE: gated physiological residual correction,
source-only threshold calibration, and quality-conditioned adaptive modality masking.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from models.physiomamba_moe import PhysioMambaMoE


def reliable_hr_mask(cardio: torch.Tensor, valid_step: torch.Tensor) -> torch.Tensor:
    """Return boolean mask of unflagged, quality-passing HR steps."""
    return (
        valid_step
        & (cardio[..., 1] > 0.5)
        & (cardio[..., 7] < 0.5)
        & ((cardio[..., 9] < 0.5) | (cardio[..., 8] >= 0.6))
    )


def hr_intensity_terms(cardio: torch.Tensor, valid_step: torch.Tensor, demo: torch.Tensor):
    """Compute trailing-minute mean reliable HR (bpm), Tanaka max HR, and reliability gate."""
    usable = reliable_hr_mask(cardio, valid_step)
    n_valid = usable.sum(dim=1)
    bpm = 110.0 + 35.0 * (cardio[..., 0] * usable).sum(dim=1) / n_valid.clamp_min(1)
    age = demo[:, 0] * 20.0 + 40.0
    hr_max = (208.0 - 0.7 * age).clamp(120.0, 215.0)
    reliable = (n_valid >= 9) & (demo[:, 1].abs() > 0.5)
    return bpm, hr_max, reliable


@torch.no_grad()
def calibrate_chest_threshold(store, train_ids: np.ndarray) -> tuple[float, dict[str, float]]:
    """Calibrate chest-only high-HR threshold theta strictly on source training windows."""
    parts = []
    for idx in np.array_split(train_ids, max(1, (len(train_ids) + 4095) // 4096)):
        ix = torch.as_tensor(idx, device=store.device)
        sid = store.win_sess[ix]
        pos = store.win_pos[ix, None] + torch.arange(-11, 1, device=store.device)
        valid = pos >= 0
        ticks = store.sess_offsets[sid, None] + pos.clamp_min(0)
        sites = ((store.site_idx[ticks] >= 0) & valid[..., None]).sum(dim=1) >= 6
        bpm, hr_max, ok = hr_intensity_terms(store.cardio[ticks], valid, store.sess_demos[sid])
        sel = ok & sites[:, 0] & (sites.sum(dim=1) == 1)
        parts.append(torch.where(sel, bpm / hr_max, float("nan")))
    ratios = torch.cat(parts).cpu().numpy()
    df = store.df.iloc[train_ids][["dataset", "uid"]].assign(ratio=ratios).dropna()
    grouped = df.groupby(["dataset", "uid"]).ratio
    p95_person = grouped.quantile(0.95)[grouped.size() >= 12]
    by_cohort = p95_person.groupby(level=0)
    tails = {str(k): float(v) for k, v in by_cohort.quantile(0.95)[by_cohort.size() >= 3].to_dict().items()}
    return max([0.70, *tails.values()]), tails


def cubic_hermite_gate(x: torch.Tensor) -> torch.Tensor:
    u = x.clamp(0.0, 1.0)
    return u.square() * (3.0 - 2.0 * u)


class PhysioMambaMoEFinal(PhysioMambaMoE):
    """Finalized PhysioMamba-MoE with Weir-consistent gated physiological residual correction.

    Preserves exact state_dict keys (delta.weight, delta.bias) for checkpoint compatibility.
    """

    def __init__(self, d_model: int = 48, cutoff: float = 0.70, ablation_cfg: dict | None = None):
        super().__init__(d_model=d_model, ablation_cfg=ablation_cfg)
        self.delta = nn.Linear(6, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        self.info: dict = {"cutoff": float(cutoff)}

    def readout(self, batch, h_hr, h_mot, hr_alpha, mot_int, filtered, online_hr_anchor=None):
        out = super().readout(batch, h_hr, h_mot, hr_alpha, mot_int, filtered, online_hr_anchor)
        self.apply_physiological_residual(out, batch)
        return out

    def apply_physiological_residual(self, out: dict, batch: dict) -> None:
        """Apply bounded learned residual and high-HR guardrail via joint gas rescaling.

        Multiplying (vo2, vco2, rate) by the same positive factor s in [0.5, 2.0] guarantees
        both exact non-protein Weir consistency and exact RER invariance.
        """
        demo = batch["demo"]
        bpm, hr_max, reliable = hr_intensity_terms(
            batch["cardio"][:, -12:], batch["valid_step"][:, -12:], demo
        )
        age = demo[:, 0] * 20.0 + 40.0
        male = (demo[:, 1] * 0.5 + 0.5).clamp(0.0, 1.0)
        mass = demo[:, 3] * 16.0 + 75.0
        prior = (
            male * (-55.0969 + 0.6309 * bpm + 0.1988 * mass + 0.2017 * age)
            + (1.0 - male) * (-20.4022 + 0.4472 * bpm - 0.1263 * mass + 0.074 * age)
        ) / 4.184

        sites = batch["site_mask"][:, -12:].sum(dim=1) >= 6
        chest_only = sites[:, 0] & (sites.sum(dim=1) == 1)
        hr_only = ~sites.any(dim=1)
        ratio = bpm / hr_max
        gate = cubic_hermite_gate((ratio - float(self.info["cutoff"])) / 0.06) * chest_only

        y0 = out["rate"]
        features = torch.stack(
            [
                (prior - y0.detach()).clamp(-6.0, 6.0) / 6.0,
                (ratio - 0.55) * 3.0,
                demo[:, 3],
                demo[:, 0],
                hr_only.float(),
                chest_only.float(),
            ],
            dim=1,
        )
        learned = 0.85 * self.delta(features).squeeze(1).tanh() * (hr_only | chest_only)
        correction = reliable * ((prior - y0).clamp(0.0, 4.0) * gate + learned * (1.0 - gate))
        scale = ((y0 + correction).clamp_min(0.25) / y0.clamp_min(1e-6)).clamp(0.50, 2.0)

        for key in ("vo2", "vco2", "rate", "pred_std"):
            out[key] = out[key] * scale
        out["expert_rates"] = out["expert_rates"] * scale[:, None]
        out["expert_logvar"] = out["expert_logvar"] + 2.0 * scale.log()[:, None]
        out["rer"] = out["vco2"] / out["vo2"].clamp_min(1e-6)


def adaptive_modality_mask(store, ids, generator: torch.Generator, augmentation: dict, step: int) -> dict:
    """Quality-conditioned adaptive modality masking schedule (4 of every 10 updates)."""
    saved_state = generator.get_state()
    raw = store.gather_windows(ids, rng=generator, **augmentation)
    mode = {1: "hr_demo", 2: "wrist_6ax_ppg", 3: "any_deploy", 4: "any_deploy"}.get(step % 10)
    if mode is None:
        return raw

    alt_rng = torch.Generator(device=store.device)
    alt_rng.set_state(saved_state)
    full = store.gather_windows(ids, rng=alt_rng, **{**augmentation, "topology_mode": "any_deploy"})
    c = full["cardio"][:, -12:]
    has_hr = reliable_hr_mask(c, full["valid_step"][:, -12:]).sum(dim=1) >= 9
    sites = full["site_mask"][:, -12:].sum(dim=1) >= 6

    if mode == "any_deploy":
        use = (sites.sum(dim=1) <= 1) | (~has_hr) if step % 10 == 4 else has_hr | sites.any(dim=1)
        alt = full
    else:
        alt_rng.set_state(saved_state)
        alt = store.gather_windows(ids, rng=alt_rng, **{**augmentation, "topology_mode": mode})
        if mode == "hr_demo":
            use = has_hr & (sites.sum(dim=1) <= 1)
        else:
            has_ppg = (c[..., 13] > 0.5).sum(dim=1) >= 6
            use = sites[:, 2] & (has_ppg | (~has_hr))

    if not use.any():
        return raw
    return {
        k: (torch.where(use.view(-1, *([1] * (v.ndim - 1))), alt[k], v) if torch.is_tensor(v) else v)
        for k, v in raw.items()
    }
