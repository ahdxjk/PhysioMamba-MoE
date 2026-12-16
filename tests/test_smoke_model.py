"""End-to-end synthetic-data verification for finalized PhysioMamba-MoE."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from config import AUX_DIM, CARDIO_DIM, DEMO_DIM, IMU_SPEC_DIM, IMU_WAVE_CHANNELS, IMU_WAVE_LEN, NUM_SITES
from evaluation.gas_and_uncertainty import check_weir_and_rer_invariants
from models.residual_and_masking import PhysioMambaMoEFinal


def make_synthetic_batch(B: int = 8, H: int = 72, device: str = "cpu") -> dict:
    g = torch.Generator(device=device).manual_seed(42)
    valid_step = torch.ones(B, H, dtype=torch.bool, device=device)
    cardio = torch.randn(B, H, CARDIO_DIM, generator=g, device=device) * 0.5
    cardio[:, :, 1] = 1.0
    cardio[:, :, 7] = 0.0
    cardio[:, :, 8] = 0.9
    cardio[:, :, 9] = 1.0
    cardio[:, :, 13] = 0.0
    site_mask = torch.zeros(B, H, NUM_SITES, dtype=torch.bool, device=device)
    site_mask[:, :, 0] = True
    site_mask[: B // 2, :, 2] = True
    imu_spec = torch.randn(B, H, NUM_SITES, IMU_SPEC_DIM, generator=g, device=device) * site_mask[..., None]
    imu_wave = torch.randn(B, H, NUM_SITES, IMU_WAVE_LEN, IMU_WAVE_CHANNELS, generator=g, device=device) * site_mask[..., None, None]
    aux = torch.zeros(B, H, AUX_DIM, device=device)
    demo = torch.zeros(B, DEMO_DIM, device=device)
    demo[:, 1] = 1.0
    demo[:, 6] = 1.2
    return {
        "valid_step": valid_step,
        "cardio": cardio,
        "site_mask": site_mask,
        "imu_spec": imu_spec,
        "imu_wave": imu_wave,
        "aux": aux,
        "demo": demo,
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PhysioMambaMoEFinal(cutoff=0.70).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    ssl_params = sum(
        p.numel()
        for name, p in model.named_parameters()
        if name.startswith(("ssl_dhr_head", "ssl_proj_imu", "ssl_proj_hr"))
    )
    infer_params = total_params - ssl_params
    print(f"Device={device} | total_params={total_params:,} | inference_params={infer_params:,}")

    batch = make_synthetic_batch(B=8, H=72, device=device)
    batch["cardio"][4:, -12:, 0] = 1.8
    model.eval()
    with torch.inference_mode():
        out = model(batch)
    inv = check_weir_and_rer_invariants(
        out["vo2"].cpu().numpy(), out["vco2"].cpu().numpy(), out["rate"].cpu().numpy()
    )
    assert inv["max_weir_err_W"] < 1e-3, inv
    assert inv["rer_in_bounds_pct"] == 100.0, inv
    print("Weir & RER invariants:", inv)

    b_no_hr = {**batch, "cardio": torch.zeros_like(batch["cardio"])}
    with torch.inference_mode():
        w_no_hr = model(b_no_hr)["expert_weights"]
    assert torch.allclose(w_no_hr[:, 1], torch.ones_like(w_no_hr[:, 1]), atol=1e-5)

    b_no_imu = {
        **batch,
        "site_mask": torch.zeros_like(batch["site_mask"]),
        "imu_spec": torch.zeros_like(batch["imu_spec"]),
        "imu_wave": torch.zeros_like(batch["imu_wave"]),
    }
    with torch.inference_mode():
        w_no_imu = model(b_no_imu)["expert_weights"]
    assert torch.allclose(w_no_imu[:, 0], torch.ones_like(w_no_imu[:, 0]), atol=1e-5)
    print("Hard eligibility fallback checks PASSED (no_cardio -> E1=1, no_motion -> E0=1)")

    model.train()
    out_tr = model(batch)
    loss = out_tr["rate"].mean() + out_tr["vo2"].mean() + out_tr["vco2"].mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    print("Forward + backward gradient check PASSED!")

    model.zero_grad(set_to_none=True)
    b24 = {k: v[:, -24:] if k in ("valid_step", "cardio", "imu_spec", "imu_wave", "site_mask", "aux") else v for k, v in batch.items()}
    ssl_rng = torch.Generator(device=device).manual_seed(123)
    pred_dhr, z_i, z_h = model.ssl_multisite(b24, ssl_rng)
    assert pred_dhr.shape == (8, 3) and z_i.shape == (8, 32) and z_h.shape == (8, 32)
    (pred_dhr.pow(2).mean() + (1.0 - (z_i * z_h).sum(dim=-1)).mean()).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    print("Multisite SSL (site dropout + slot permutation) check PASSED!")


if __name__ == "__main__":
    main()
