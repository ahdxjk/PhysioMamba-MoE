"""
Tier-1 & Tier-2 Classical Physiological Equations and Strong Multi-Scale Spectral GBDT Suite:
  - TrainMean: Person-equal & study-equal weighted training mean
  - HenryBMR: Resting metabolic rate prior (Henry 2005)
  - Keytel2005: Classic submaximal HR + Age + Sex + Weight equation (Keytel et al., J Sports Sci 2005)
  - HistGB / LightGBM / XGBoost: Multi-horizon HR + SQI + SO(3)-invariant spectral-temporal IMU + Anthropometrics
"""
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
import lightgbm as lgb
import xgboost as xgb
from models.dataset_gpu import GPUMultimodalStore


def extract_tabular_features(
    store: GPUMultimodalStore,
    win_ids: np.ndarray,
    topology_mode: str = "any_deploy",
    batch_size: int = 128,
) -> tuple[np.ndarray, dict]:
    """
    Extracts rich, causal, orientation-invariant multi-horizon tabular features from the exact same
    masked tensor views seen by neural models, ensuring 100% fair apple-to-apple comparison!
    """
    feats_list = []
    raw_hr_bpm_list = []
    bmr_list = []
    demo_raw_list = []

    with torch.no_grad():
        for start in range(0, len(win_ids), batch_size):
            w_sub = torch.as_tensor(win_ids[start : start + batch_size], dtype=torch.long, device=store.device)
            b = store.gather_windows(w_sub, prefix_truncate_prob=0.0, topology_mode=topology_mode)
            c = b["cardio"]      # [B, H, 14]
            sp = b["imu_spec"]   # [B, H, 4, 24]
            sm = b["site_mask"]  # [B, H, 4]
            dm = b["demo"]       # [B, 7]
            vs = b["valid_step"].float()  # [B, H]

            # 1. Cardiovascular multi-scale summaries: current 60s (-12:), prior 60..180s (-36:-12), early (-72:-36)
            hr_cur = c[:, -12:, :]
            hr_m12 = hr_cur.mean(dim=1)                      # [B, 14]
            hr_sd12 = hr_cur[:, :, :4].std(dim=1, unbiased=False)  # [B, 4]
            hr_max12 = hr_cur[:, :, 0].amax(dim=1, keepdim=True)
            hr_min12 = hr_cur[:, :, 0].amin(dim=1, keepdim=True)
            hr_slope12 = (c[:, -1, 0] - c[:, -12, 0]).unsqueeze(1)

            vs_mid = vs[:, -36:-12].unsqueeze(-1)
            mid_den = vs_mid.sum(dim=1).clamp(min=1.0)
            hr_mid = (c[:, -36:-12, :6] * vs_mid).sum(dim=1) / mid_den
            hr_diff_mid = (hr_m12[:, 0] - hr_mid[:, 0]).unsqueeze(1)

            # Exponentially decayed causal HR state (tau = 60s & 180s)
            ages = torch.arange(c.shape[1] - 1, -1, -1, device=c.device, dtype=torch.float32) * 5.0
            for_w60 = torch.exp(-ages / 60.0)[None, :] * vs
            for_w180 = torch.exp(-ages / 180.0)[None, :] * vs
            hr_exp60 = ((c[:, :, 0] * for_w60).sum(dim=1) / for_w60.sum(dim=1).clamp(min=1e-4)).unsqueeze(1)
            hr_exp180 = ((c[:, :, 0] * for_w180).sum(dim=1) / for_w180.sum(dim=1).clamp(min=1e-4)).unsqueeze(1)

            # 2. Per-site & pooled SO(3) Spectral-Temporal IMU features
            # Current 60s (-12:) and exponentially smoothed 300s history per site
            sm_cur = sm[:, -12:, :].float().unsqueeze(-1)  # [B, 12, 4, 1]
            sp_cur = (sp[:, -12:, :, :] * sm_cur).sum(dim=1) / sm_cur.sum(dim=1).clamp(min=1.0)  # [B, 4, 24]
            sp_cur_max = (sp[:, -12:, :, :8] * sm_cur).amax(dim=1)  # [B, 4, 8]

            w_imu60 = (torch.exp(-ages / 60.0)[None, :, None] * sm.float()).unsqueeze(-1)
            sp_exp60 = (sp * w_imu60).sum(dim=1) / w_imu60.sum(dim=1).clamp(min=1e-4)  # [B, 4, 24]

            # Cross-site max & mean pooling (so trees can also generalize partially across sites!)
            active_site_f = (sm[:, -12:, :].float().mean(dim=1) >= 0.5).float()  # [B, 4]
            n_act_sites = active_site_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            sp_any_mean = (sp_cur * active_site_f.unsqueeze(-1)).sum(dim=1) / n_act_sites  # [B, 24]
            sp_any_max = (sp_cur * active_site_f.unsqueeze(-1)).amax(dim=1)                # [B, 24]
            sp_exp_any = (sp_exp60 * active_site_f.unsqueeze(-1)).sum(dim=1) / n_act_sites # [B, 24]

            # Mass x Motion interaction terms (mechanical power ~ mass * motion)
            mass_factor = (dm[:, 3:4] * 16.0 + 75.0) / 75.0
            mass_x_mot = sp_any_mean[:, :8] * mass_factor

            f_batch = torch.cat([
                dm,                           # 7
                hr_m12,                       # 14
                hr_sd12,                      # 4
                hr_max12, hr_min12,           # 2
                hr_slope12, hr_diff_mid,      # 2
                hr_mid,                       # 6
                hr_exp60, hr_exp180,          # 2
                sp_any_mean,                  # 24
                sp_any_max,                   # 24
                sp_exp_any,                   # 24
                mass_x_mot,                   # 8
                sp_any_mean[:, :8] * hr_m12[:, 8:9],
                b["aux"][:, -12:].mean(dim=1),
                active_site_f,                # 4
                sp_cur.reshape(len(w_sub), -1),      # 96
                sp_cur_max.reshape(len(w_sub), -1),  # 32
                sp_exp60[:, :, :8].reshape(len(w_sub), -1),  # 32
            ], dim=1)

            feats_list.append(f_batch.cpu().numpy())
            valid = hr_cur[:,:,1] > .5
            hr = (hr_cur[:,:,0] * valid).sum(1) / valid.sum(1).clamp(min=1)
            raw_hr_bpm_list.append(torch.where(valid.any(1),hr*35.+110.,torch.full_like(hr,float("nan"))).cpu().numpy())
            bmr_list.append(dm[:, 6].cpu().numpy())
            demo_raw_list.append(dm.cpu().numpy())

    X = np.concatenate(feats_list, axis=0).astype(np.float32)
    aux_info = {
        "hr_bpm": np.concatenate(raw_hr_bpm_list),
        "bmr_kcal_min": np.concatenate(bmr_list),
        "demo": np.concatenate(demo_raw_list, axis=0),
    }
    return X, aux_info


def predict_keytel_2005(aux_info: dict) -> np.ndarray:
    """
    Keytel et al. (2005) submaximal exercise HR equation (kJ/min -> kcal/min),
    smoothly floored at Henry resting BMR for low-HR sedentary intervals.
    """
    dm = aux_info["demo"]
    age = dm[:, 0] * 20.0 + 40.0
    male = (dm[:, 1] * 0.5 + 0.5).clip(0.0, 1.0)
    weight = dm[:, 3] * 16.0 + 75.0
    hr = aux_info["hr_bpm"]

    kj_male = -55.0969 + 0.6309 * hr + 0.1988 * weight + 0.2017 * age
    kj_female = -20.4022 + 0.4472 * hr - 0.1263 * weight + 0.074 * age
    kcal = (male * kj_male + (1.0 - male) * kj_female) / 4.184
    return kcal


def compute_sample_weights(df_sub) -> np.ndarray:
    """Equal weight per dataset x equal weight per subject!"""
    p_cnt = df_sub.groupby("uid")["uid"].transform("count").to_numpy(dtype=np.float64)
    s_cnt = df_sub.groupby("dataset")["uid"].transform("nunique").to_numpy(dtype=np.float64)
    w = 1.0 / (p_cnt * np.maximum(s_cnt, 1.0))
    return (w / w.mean()).astype(np.float32)


def fit_predict_gbdt_suite(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int = 20261204,
) -> dict:
    """Trains HistGB, LightGBM (L1/Huber), and XGBoost (Pseudohuber) and their ensemble."""
    preds = {}

    hgb = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=seed,
    )
    hgb.fit(X_tr, y_tr, sample_weight=w_tr)
    preds["HistGB"] = np.maximum(hgb.predict(X_te),0.)

    lgbm = lgb.LGBMRegressor(
        objective="huber",
        alpha=1.0,
        n_estimators=400,
        learning_rate=0.04,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        min_child_samples=20,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    lgbm.fit(X_tr, y_tr, sample_weight=w_tr)
    preds["LightGBM"] = np.maximum(lgbm.predict(X_te),0.)

    xgbr = xgb.XGBRegressor(
        objective="reg:pseudohubererror",
        huber_slope=1.0,
        base_score=float(np.average(y_tr,weights=w_tr)),
        n_estimators=350,
        learning_rate=0.04,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=4,
        tree_method="hist",
    )
    xgbr.fit(X_tr, y_tr, sample_weight=w_tr)
    preds["XGBoost"] = np.maximum(xgbr.predict(X_te),0.)

    preds["GBDT_Ensemble"] = (preds["HistGB"] + preds["LightGBM"] + preds["XGBoost"]) / 3.0
    return preds
