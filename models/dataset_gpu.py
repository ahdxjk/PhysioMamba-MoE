"""
100% GPU-Resident Multi-Center, Any-Topology Sequence Store & Batch Sampler.
Supports:
  - Fixed-horizon or Prefix-Truncated Causal Sequence Extraction (up to H_max=72 ticks = 360s = 6 min,
    eliminating the CPET elapsed-time shortcut while preserving full 5-6 min physiological kinetics!)
  - Arbitrary Sensor Topology Masking (`HR-only`, `Chest`, `Thigh-3ax`, `Thigh-6ax`, `Wrist`, `Ankle`, `Full`)
  - Dual-View Privileged Teacher -> Masked Student Co-Distillation batches!
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from config import (
    CACHE_DIR,
    NUM_SITES,
    SITE_CHEST,
    SITE_THIGH,
    SITE_WRIST,
    SITE_ANKLE,
    CARDIO_DIM,
    IMU_SPEC_DIM,
    AUX_DIM,
    DEMO_DIM,
)


class GPUMultimodalStore:
    """Loads the compact sparse unified store directly into GPU VRAM (< 200 MB)."""

    def __init__(self, npz_path: Path = None, csv_path: Path = None, device: str = "cuda", max_ticks: int = 72):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.max_ticks = max_ticks  # 72 ticks = 360s (6 minutes) bounded causal horizon!
        npz_path = npz_path or (CACHE_DIR / "unified_dev_store.npz")
        csv_path = csv_path or (CACHE_DIR / "unified_windows.csv.gz")

        self.df = pd.read_csv(csv_path, low_memory=False,dtype={"visit":str,"subject":str,"uid":str,"dataset":str})
        with np.load(npz_path) as z:
            self.cardio = torch.as_tensor(z["cardio"], dtype=torch.float32, device=self.device)
            self.aux = torch.as_tensor(z["aux"], dtype=torch.float32, device=self.device)
            self.site_idx = torch.as_tensor(z["site_idx"], dtype=torch.long, device=self.device)
            # Prepend 1 zero row at index 0 so missing site_idx (-1) maps cleanly to index 0 after +1!
            spec_np = z["imu_spec"]
            wave_np = z["imu_wave"]
            zero_spec = np.zeros((1, IMU_SPEC_DIM), dtype=np.float16)
            zero_wave = np.zeros((1, 50, 4), dtype=np.float16)
            self.imu_spec = torch.as_tensor(
                np.concatenate([zero_spec, spec_np], axis=0), dtype=torch.float16, device=self.device
            )
            self.imu_wave = torch.as_tensor(
                np.concatenate([zero_wave, wave_np], axis=0), dtype=torch.float16, device=self.device
            )
            self.sess_offsets = torch.as_tensor(z["sess_offsets"], dtype=torch.long, device=self.device)
            self.sess_demos = torch.as_tensor(z["sess_demos"], dtype=torch.float32, device=self.device)

        # Window-level index tensors on GPU for O(1) vectorized batch gathering!
        self.win_sess = torch.as_tensor(self.df["session_id"].to_numpy(dtype=np.int64), device=self.device)
        self.win_pos = torch.as_tensor(self.df["tick_pos"].to_numpy(dtype=np.int64), device=self.device)
        self.win_rate = torch.as_tensor(
            self.df["rate_kcal_min"].fillna(-1.0).to_numpy(dtype=np.float32), device=self.device
        )
        self.win_vo2 = torch.as_tensor(
            self.df["vo2_l_min"].fillna(-1.0).to_numpy(dtype=np.float32), device=self.device
        )
        self.win_vco2 = torch.as_tensor(
            self.df["vco2_l_min"].fillna(-1.0).to_numpy(dtype=np.float32), device=self.device
        )
        self.win_rer = torch.as_tensor(
            self.df["rer"].fillna(-1.0).to_numpy(dtype=np.float32), device=self.device
        )

        # Also map immediate preceding 60s window_id (if contiguous in same visit) for ΔP derivative loss!
        if not np.array_equal(self.df.window_id, np.arange(len(self.df))):
            raise ValueError("window_id must equal the CSV row index")
        if self.df.duplicated(["session_id","end_s"]).any():
            raise ValueError("duplicate endpoint in a session")
        key_to_wid = dict(zip(zip(self.df.session_id, self.df.end_s), self.df.window_id))
        # Require the whole interval to consist of 5 s endpoints.
        minute = self.df.get("target_resolution",pd.Series("",index=self.df.index)).eq("reported_minute")
        prev_wids = [key_to_wid.get((s,t-60),-1)
                     if is_min or all((s,t-k) in key_to_wid for k in range(5,61,5)) else -1
                     for s,t,is_min in zip(self.df.session_id,self.df.end_s,minute)]
        self.win_prev_id = torch.as_tensor(prev_wids, dtype=torch.long, device=self.device)

    def gather_windows(
        self,
        win_ids: torch.Tensor,
        prefix_truncate_prob: float = 0.0,
        topology_mode: str = "full",
        rng: torch.Generator = None,
        corrupt_hr_prob: float = 0.0,
    ) -> dict:
        """
        Vectorized O(1) GPU gather of causal sequences [B, H, ...] ending at `win_pos[win_ids]`.
        Applies:
          - Prefix-truncation augmentation (`prefix_truncate_prob > 0`) to break CPET elapsed-time shortcuts!
          - Topology masking (`topology_mode`) for evaluating specific sensor tiers or training Student views!
        """
        B = win_ids.shape[0]
        H = self.max_ticks
        sess = self.win_sess[win_ids]          # [B]
        pos = self.win_pos[win_ids]            # [B]
        base = self.sess_offsets[sess]         # [B]
        demo = self.sess_demos[sess].clone()   # [B, 7]

        rel_offsets = torch.arange(-H + 1, 1, device=self.device)[None, :]  # [1, H], ending at 0
        seq_pos = pos[:, None] + rel_offsets   # [B, H]

        # Optional random causal prefix truncation (keep at least trailing 12..H ticks) to simulate cold-start & kill elapsed-time bias!
        if prefix_truncate_prob > 0.0:
            do_trunc = torch.rand((B,), device=self.device, generator=rng) < prefix_truncate_prob
            keep_len = torch.randint(12, H + 1, (B,), device=self.device, generator=rng)
            min_allowed_pos = torch.where(do_trunc, pos - keep_len + 1, torch.zeros_like(pos))
            valid_step = seq_pos >= torch.maximum(torch.zeros_like(pos), min_allowed_pos)[:, None]
        else:
            valid_step = seq_pos >= 0  # [B, H]

        safe_pos = seq_pos.clamp(min=0)
        global_ticks = base[:, None] + safe_pos  # [B, H]

        cardio = self.cardio[global_ticks] * valid_step[:, :, None].float()      # [B, H, 14]
        aux = self.aux[global_ticks] * valid_step[:, :, None].float()            # [B, H, 6]

        s_idx_raw = self.site_idx[global_ticks]                                   # [B, H, 4]
        s_present = (s_idx_raw >= 0) & valid_step[:, :, None]                     # [B, H, 4]
        s_lookup = torch.where(s_present, s_idx_raw + 1, torch.zeros_like(s_idx_raw))
        imu_spec = self.imu_spec[s_lookup].float()                                # [B, H, 4, 24]
        imu_wave = self.imu_wave[s_lookup].float()                                # [B, H, 4, 50, 4]

        # Synthetic HR spike/dropout injection during training for Kalman Quality Gate calibration!
        if corrupt_hr_prob > 0.0:
            do_corr = torch.rand((B,), device=self.device, generator=rng) < corrupt_hr_prob
            if do_corr.any():
                # Inject realistic +35..+65 bpm spike or flatline on last 6..18 ticks
                spike = (torch.randint(0, 2, (B, 1), device=self.device, generator=rng) * 2 - 1).float() * (
                    1.0 + torch.rand((B, 1), device=self.device, generator=rng) * 0.9
                )
                corr_mask = do_corr[:, None] & (rel_offsets >= -16)
                cardio[:, :, 0] = torch.where(corr_mask, cardio[:, :, 0] + spike, cardio[:, :, 0])
                # Recompute intrinsic jump/std flags on corrupted cardio[:, :, 0]
                d1_bpm = torch.zeros_like(cardio[:, :, 0])
                d1_bpm[:, 1:] = (cardio[:, 1:, 0] - cardio[:, :-1, 0]) * 35.0
                cardio[:, :, 3] = torch.where(corr_mask, (d1_bpm / 10.0).clamp(-4, 4), cardio[:, :, 3])
                cardio[:, :, 7] = torch.where(corr_mask, (d1_bpm.abs() > 18.0).float(), cardio[:, :, 7])
                # Hide vendor SQI on corrupted examples so model relies on intrinsic kinematics-HR coherence!
                cardio[:, :, 8] = torch.where(corr_mask, torch.full_like(cardio[:, :, 8], 0.5), cardio[:, :, 8])
                cardio[:, :, 9] = torch.where(corr_mask, torch.zeros_like(cardio[:, :, 9]), cardio[:, :, 9])

        # Apply deterministic or stochastic Topology Masking!
        cardio, imu_spec, imu_wave, aux, demo, s_present = apply_topology_mask(
            cardio, imu_spec, imu_wave, aux, demo, s_present, topology_mode, rng=rng
        )
        if topology_mode == "demo_only":
            # Demographics alone cannot reveal recording duration or preceding sensor availability.
            valid_step = torch.ones_like(valid_step)

        return {
            "win_ids": win_ids,
            "valid_step": valid_step,      # [B, H]
            "cardio": cardio,              # [B, H, 14]
            "imu_spec": imu_spec,          # [B, H, 4, 24]
            "imu_wave": imu_wave,          # [B, H, 4, 50, 4]
            "site_mask": s_present,        # [B, H, 4]
            "aux": aux,                    # [B, H, 6]
            "demo": demo,                  # [B, 7]
            "rate": self.win_rate[win_ids],
            "vo2": self.win_vo2[win_ids],
            "vco2": self.win_vco2[win_ids],
            "rer": self.win_rer[win_ids],
        }


def apply_topology_mask(cardio, imu_spec, imu_wave, aux, demo, s_present, mode: str, rng=None):
    """
    Masks features to match any deployment topology or stochastic training subset!
    Supported modes:
      - 'full' / 'teacher': keep all available sensors (including Resp/SkinT aux)
      - 'any_deploy': keep all wearable HR + IMU + Demo, mask privileged Resp (unless chest_3way)
      - 'hr_only': HR only, zero Demo, zero IMU, zero Aux
      - 'hr_weight': HR + Weight only (zero age/sex/height)
      - 'hr_demo': HR + 4 Demographics (Tier-1 Minimal Universal!)
      - 'imu_only': IMU + Demo only, zero HR/PPG
      - 'chest_acc_hr': Tier-2C Single Chest (HR + Chest 3-axis ACC + Demo, zero Gyro/Resp/other limbs)
      - 'chest_full': Tier-2C+ (HR + Chest ACC/Gyro + Chest Resp + Demo)
      - 'thigh_acc_hr': Tier-2T 3-axis (HR + Thigh 3-axis ACC + Demo, zero Gyro)
      - 'thigh_6ax_hr': Tier-2T 6-axis (HR + Thigh 6-axis ACC+Gyro + Demo)
      - 'wrist_acc_ppg': Tier-2W 3-axis (Wrist PPG/HR + Wrist 3-axis ACC + Demo, zero Gyro)
      - 'wrist_6ax_ppg': Tier-2W 6-axis (Wrist PPG/HR + Wrist 6-axis ACC+Gyro + Demo)
      - 'stochastic_student': per-sample random realistic deployment subset for Unified Any-Topology Training!
    """
    B = cardio.shape[0]
    dev = cardio.device

    if mode in ("full", "teacher"):
        return cardio, imu_spec, imu_wave, aux, demo, s_present

    cardio = cardio.clone()
    imu_spec = imu_spec.clone()
    imu_wave = imu_wave.clone()
    aux = aux.clone()
    demo = demo.clone()
    s_present = s_present.clone()

    def zero_gyro(site_keep_mask_bh4):
        # Zero gyro dims 15..21 & 23 in imu_spec, and channel 3 in imu_wave where gyro is masked
        m_spec = site_keep_mask_bh4.unsqueeze(-1)
        imu_spec[:, :, :, 15:22] = torch.where(m_spec, imu_spec[:, :, :, 15:22], torch.zeros_like(imu_spec[:, :, :, 15:22]))
        imu_spec[:, :, :, 23:24] = torch.where(m_spec, imu_spec[:, :, :, 23:24], torch.zeros_like(imu_spec[:, :, :, 23:24]))
        imu_wave[:, :, :, :, 3] = torch.where(site_keep_mask_bh4.unsqueeze(-1), imu_wave[:, :, :, :, 3], torch.zeros_like(imu_wave[:, :, :, :, 3]))

    if mode == "any_deploy":
        # Include all separately documented wearable signals.
        return cardio, imu_spec, imu_wave, aux, demo, s_present

    if mode in ("demo_only", "hr_only", "hr_weight", "hr_demo"):
        s_present.zero_()
        imu_spec.zero_()
        imu_wave.zero_()
        aux.zero_()
        cardio[:,:,10:] = 0
        if mode == "demo_only":
            cardio.zero_()
        if mode == "hr_only":
            demo.zero_()
            demo[:, 6] = 1.15
        elif mode == "hr_weight":
            demo[:, [0, 1, 2, 4, 5]] = 0.0
            demo[:, 6] = 1.15  # age/sex/height must not leak through BMR
        return cardio, imu_spec, imu_wave, aux, demo, s_present

    if mode == "imu_only":
        cardio.zero_()
        aux.zero_()
        demo.zero_()
        demo[:,6] = 1.15
        return cardio, imu_spec, imu_wave, aux, demo, s_present

    if mode in ("chest_acc_hr", "chest_resp", "chest_full", "ankle_hr", "thigh_6ax_demo"):
        keep_s = torch.zeros((1, 1, NUM_SITES), dtype=torch.bool, device=dev)
        keep_s[:, :, SITE_ANKLE if mode == "ankle_hr" else SITE_THIGH if mode == "thigh_6ax_demo" else SITE_CHEST] = True
        cardio[:,:,10:] = 0
        s_present = s_present & keep_s
        imu_spec = imu_spec * s_present.unsqueeze(-1).float()
        imu_wave = imu_wave * s_present.unsqueeze(-1).unsqueeze(-1).float()
        if mode in ("chest_acc_hr","chest_resp"):
            zero_gyro(torch.zeros_like(s_present))
        if mode in ("chest_acc_hr","ankle_hr","thigh_6ax_demo"):
            aux.zero_()
        else:
            aux[:,:,3:] = 0
        if mode == "thigh_6ax_demo":
            cardio.zero_()
        return cardio, imu_spec, imu_wave, aux, demo, s_present

    if mode in ("thigh_acc_hr", "thigh_6ax_hr"):
        cardio[:,:,10:] = 0
        keep_s = torch.zeros((1, 1, NUM_SITES), dtype=torch.bool, device=dev)
        keep_s[:, :, SITE_THIGH] = True
        s_present = s_present & keep_s
        imu_spec = imu_spec * s_present.unsqueeze(-1).float()
        imu_wave = imu_wave * s_present.unsqueeze(-1).unsqueeze(-1).float()
        aux.zero_()
        if mode == "thigh_acc_hr":
            zero_gyro(torch.zeros_like(s_present))
        return cardio, imu_spec, imu_wave, aux, demo, s_present

    if mode in ("wrist_acc_ppg", "wrist_6ax_ppg", "wrist_acc", "wrist_6ax", "wrist_hr"):
        keep_s = torch.zeros((1, 1, NUM_SITES), dtype=torch.bool, device=dev)
        keep_s[:, :, SITE_WRIST] = True
        s_present = s_present & keep_s
        imu_spec = imu_spec * s_present.unsqueeze(-1).float()
        imu_wave = imu_wave * s_present.unsqueeze(-1).unsqueeze(-1).float()
        aux.zero_()
        if mode in ("wrist_acc_ppg", "wrist_acc"):
            zero_gyro(torch.zeros_like(s_present))
        if mode in ("wrist_acc", "wrist_6ax"):
            cardio.zero_()
        if mode == "wrist_hr":
            cardio[:,:,10:] = 0
        return cardio, imu_spec, imu_wave, aux, demo, s_present

    if mode == "stochastic_student":
        # Per-sample stochastic topology routing so ONE network masters ALL sensor subsets!
        has_any_imu = s_present.any(dim=1)  # [B, 4]
        has_hr = (cardio[:, -12:, 1].mean(dim=1) >= 0.5) | (cardio[:, -12:, 13].mean(dim=1) >= 0.5)  # [B]
        u = torch.rand((B,), device=dev, generator=rng)

        # 22%: HR+Demo only (if HR present); 15%: IMU+Demo only (if IMU present);
        # 43%: Single random available IMU site + HR + Demo; 20%: All available sites + HR + Demo
        drop_all_imu = (u < 0.22) & has_hr
        drop_hr = (u >= 0.22) & (u < 0.37) & has_any_imu.any(dim=1)
        single_site_mode = (u >= 0.37) & (u < 0.80) & (has_any_imu.sum(dim=1) >= 1)

        # Pick one random active site when single_site_mode is True
        rand_scores = torch.rand((B, NUM_SITES), device=dev, generator=rng) + has_any_imu.float() * 10.0
        chosen_site = rand_scores.argmax(dim=1)  # [B]
        one_hot_site = torch.nn.functional.one_hot(chosen_site, NUM_SITES).bool()  # [B, 4]

        site_gate = torch.ones((B, NUM_SITES), dtype=torch.bool, device=dev)
        site_gate = torch.where(drop_all_imu[:, None], torch.zeros_like(site_gate), site_gate)
        site_gate = torch.where(single_site_mode[:, None], one_hot_site, site_gate)

        s_present = s_present & site_gate[:, None, :]
        imu_spec = imu_spec * s_present.unsqueeze(-1).float()
        imu_wave = imu_wave * s_present.unsqueeze(-1).unsqueeze(-1).float()

        # 30% chance to drop gyroscope (so 3-axis and 6-axis both work seamlessly!)
        keep_gyr = (torch.rand((B, 1, 1), device=dev, generator=rng) >= 0.30).expand_as(s_present)
        zero_gyro(keep_gyr)

        # Drop HR where drop_hr is True
        cardio = torch.where(drop_hr[:, None, None], torch.zeros_like(cardio), cardio)
        # Drop privileged Resp/Temp 75% of the time on Student view
        keep_aux = (torch.rand((B, 1, 1), device=dev, generator=rng) < 0.25)
        aux = torch.where(keep_aux, aux, torch.zeros_like(aux))
        # 10% chance to mask demographics (so HR-only / zero-demo also works!)
        keep_demo = (torch.rand((B, 1), device=dev, generator=rng) >= 0.10)
        demo_neutral = torch.zeros_like(demo)
        demo_neutral[:, 6] = 1.15
        demo = torch.where(keep_demo, demo, demo_neutral)

        return cardio, imu_spec, imu_wave, aux, demo, s_present

    raise ValueError(f"Unknown topology_mode: {mode}")
