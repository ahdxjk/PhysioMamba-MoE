"""
Core GPU Training, Multi-Granularity Loss, Cross-Modal Physio-SSL, and Privileged LUPI Self-Distillation Engine.
"""
import copy
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from config import CACHE_DIR
from models.dataset_gpu import GPUMultimodalStore
from models.physiomamba_moe import PhysioMambaMoE


def make_balanced_weights(df_train) -> np.ndarray:
    """
    Study-equal x Person-equal x Mild Intensity-Stratum balanced sampling weights!
    Prevents Málaga (677p) from drowning smaller multi-sensor cohorts and ensures
    low-intensity (<2.8 kcal/min) & high-intensity (>11 kcal/min) regimes are well represented.
    """
    p_cnt = df_train.groupby("uid")["uid"].transform("count").to_numpy(dtype=np.float64)
    s_cnt = df_train.groupby("dataset")["uid"].transform("nunique").to_numpy(dtype=np.float64)
    w = 1.0 / (p_cnt * np.maximum(s_cnt, 1.0))

    rate = df_train["rate_kcal_min"].to_numpy(dtype=np.float64)
    low_mask = np.isfinite(rate) & (rate < 2.8)
    high_mask = np.isfinite(rate) & (rate > 11.0)
    w = np.where(low_mask, w * 1.25, w)
    w = np.where(high_mask, w * 1.15, w)
    return (w / w.sum()).astype(np.float64)


def split_inner_val_uids(df_train, val_frac: float = 0.15, seed: int = 20261204):
    """Splits 15% of training subjects per dataset for strictly leak-free early stopping / checkpoint selection."""
    rng = np.random.default_rng(seed)
    tr_uids, val_uids = [], []
    for _, g in df_train.groupby("dataset"):
        u = sorted(g["uid"].unique().tolist())
        if len(u) <= 3:
            tr_uids.extend(u)
            continue
        perm = rng.permutation(u).tolist()
        n_v = max(1, int(round(len(u) * val_frac)))
        val_uids.extend(perm[:n_v])
        tr_uids.extend(perm[n_v:])
    return set(tr_uids), set(val_uids)


def pretrain_physio_ssl(
    model: PhysioMambaMoE,
    allowed_but_pids: set,
    steps: int = 320,
    batch_size: int = 64,
    lr: float = 2e-3,
    seed: int = 20261204,
    device: torch.device = None,
):
    """
    Pretrains `site_enc`, `site_router`, `hr_gate`, and `MultiTimescaleMamba2` blocks on free-living
    BUT paired Chest IMU + HR data (`IMU + HR_hist -> future ΔHR_20s, ΔHR_60s, HR_lvl` + InfoNCE).
    Strictly excludes any `pid` belonging to held-out test subjects (or all BUT if BUT is held out!).
    """
    ssl_path = CACHE_DIR / "but_ssl_daily.npz"
    if not allowed_but_pids or not steps:
        return model
    if not ssl_path.exists():
        raise FileNotFoundError(ssl_path)

    with np.load(ssl_path) as z:
        pids = z["pid"].astype(str)
        keep = np.isin(pids, list(allowed_but_pids))
        if not keep.any():
            raise ValueError("nonempty SSL allowlist matched no records")
        dev = device or next(model.parameters()).device
        sp = torch.as_tensor(z["imu_spec"][keep], dtype=torch.float32, device=dev)
        wv = torch.as_tensor(z["imu_wave"][keep], dtype=torch.float32, device=dev)
        hr = torch.as_tensor(z["hr_hist"][keep], dtype=torch.float32, device=dev)
        tg = torch.as_tensor(z["target_dhr"][keep], dtype=torch.float32, device=dev)

    torch.manual_seed(seed)
    rng = torch.Generator(device=dev).manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)

    model.train()
    N = sp.shape[0]
    for _ in range(steps):
        idx = torch.randint(0, N, (batch_size,), device=dev, generator=rng)
        pred_dhr, z_i, z_h = model.forward_ssl(sp[idx], wv[idx], hr[idx])
        loss_reg = F.smooth_l1_loss(pred_dhr, tg[idx], beta=0.25)
        # Symmetric InfoNCE contrastive alignment between IMU kinematics and HR response
        logits = (z_i @ z_h.T) / 0.12
        labels = torch.arange(batch_size, device=dev)
        loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        loss = loss_reg + 0.25 * loss_nce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
    return model


def multisite_examples(store: GPUMultimodalStore, ids: np.ndarray) -> pd.DataFrame:
    """Select causal 60-s paired source windows (same visit, >=75% HR & IMU coverage) for multisite SSL."""
    g = store.df.iloc[ids]
    site_cols = ["chest_cov_60s", "thigh_cov_60s", "wrist_cov_60s", "ankle_cov_60s"]
    x = g[g["hr_cov_60s"].ge(0.75) & g[site_cols].max(axis=1).ge(0.75)]
    nxt = x[["session_id", "end_s", "window_id"]].rename(columns={"window_id": "future"}).copy()
    nxt["end_s"] -= 60
    paired = x.merge(nxt, on=["session_id", "end_s"], validate="one_to_one")
    if paired.empty:
        raise RuntimeError("No eligible paired multisite source segments for SSL.")
    return paired


def pretrain_multisite(
    model: PhysioMambaMoE,
    store: GPUMultimodalStore,
    examples: pd.DataFrame,
    steps: int,
    seed: int = 20261204,
    batch_size: int = 64,
    lr: float = 2e-3,
) -> dict[str, int]:
    """
    Pretrain the dual-stream encoder on causal 120-s multisite source segments using future HR
    forecasting (+20s, +60s changes and next-minute mean HR) and symmetric InfoNCE alignment
    under random site dropout and site-slot permutation.
    """
    if steps <= 0:
        return {}
    rng = np.random.default_rng(seed)
    tg = torch.Generator(device=store.device).manual_seed(seed + 18)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    weights = make_balanced_weights(examples)
    ds_counts: dict[str, int] = {}

    model.train()
    off = torch.arange(-11, 1, device=store.device)
    for _ in range(steps):
        rows = examples.iloc[rng.choice(len(examples), size=batch_size, replace=True, p=weights)]
        for ds, cnt in rows["dataset"].value_counts().items():
            ds_counts[str(ds)] = ds_counts.get(str(ds), 0) + int(cnt)
        ids = torch.as_tensor(rows["window_id"].to_numpy(), device=store.device)
        future = torch.as_tensor(rows["future"].to_numpy(), device=store.device)

        b = store.gather_windows(ids, topology_mode="any_deploy")
        b = {
            k: v[:, -24:] if k in ("valid_step", "cardio", "imu_spec", "imu_wave", "site_mask", "aux") else v
            for k, v in b.items()
        }
        j = store.sess_offsets[store.win_sess[future]] + store.win_pos[future]
        y = store.cardio[j[:, None] + off]
        last = b["cardio"][:, -1, 0]

        def _mean_hr(k_steps: int) -> torch.Tensor:
            v = y[:, :k_steps, 1]
            return (y[:, :k_steps, 0] * v).sum(dim=1) / v.sum(dim=1).clamp_min(1.0)

        v20 = _mean_hr(4)
        v60 = _mean_hr(12)
        target = torch.stack([(v20 - last) * 35.0 / 15.0, (v60 - last) * 35.0 / 20.0, v60], dim=1)
        ok = (b["cardio"][:, -1, 1] > 0.5) & y[:, :4, 1].sum(dim=1).ge(3) & y[:, :, 1].sum(dim=1).ge(9)
        if ok.sum() < 3:
            continue
        b = {k: v[ok] for k, v in b.items()}

        pred_dhr, z_i, z_h = model.ssl_multisite(b, tg)
        logits = (z_i @ z_h.T) / 0.12
        labels = torch.arange(len(pred_dhr), device=logits.device)
        loss_reg = F.smooth_l1_loss(pred_dhr, target[ok], beta=0.25)
        loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        loss = loss_reg + 0.25 * loss_nce

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
    return ds_counts


def compute_multigranular_loss(
    out: dict,
    batch: dict,
    out_prev: dict = None,
    batch_prev: dict = None,
    teacher_out: dict = None,
    gas_scale: float = 1., delta_weight: float = .25, lupi_weight: float = .2,
) -> torch.Tensor:
    """
    Physics-consistent multi-granularity objective:
      1. Gross Weir metabolic rate Huber loss (where dual-gas / direct power available)
      2. Explicit VO2 & VCO2 physical supervision (seamlessly activates VO2-only cohorts like WEEE!)
      3. Adjacent-minute kinetic change loss ΔP = P_t - P_{t-60s}
      4. Individual active expert supervision (prevents expert collapse!)
      5. Privileged Teacher -> Masked Student LUPI self-distillation loss
    """
    pred_rate = out["rate"]
    true_rate = batch["rate"]
    has_rate = true_rate > 0.0

    loss = pred_rate.new_tensor(0.0)
    if has_rate.any():
        loss = loss + F.smooth_l1_loss(pred_rate[has_rate], true_rate[has_rate], beta=0.45)
        if "expert_rates" in out:
            # Keep every eligible expert accurate on its own modality subspace
            exp_r = out["expert_rates"][has_rate]               # [M, 4]
            exp_w = out["expert_weights"][has_rate].detach()    # [M, 4]
            elig = (exp_w > 1e-4).float()
            err_exp = F.smooth_l1_loss(exp_r, true_rate[has_rate, None].expand_as(exp_r), reduction="none", beta=0.5)
            loss = loss + 0.18 * (err_exp * elig).sum() / elig.sum().clamp(min=1.0)
            if "expert_logvar" in out:
                lv = out["expert_logvar"][has_rate]
                err2 = (exp_r - true_rate[has_rate,None]).square()
                loss = loss + .04 * ((err2 * (-lv).exp() + lv) * elig).sum() / elig.sum().clamp(min=1.)

    if "vo2" in out:
        has_vo2 = batch["vo2"] > 0.0
        if has_vo2.any():
            # Scale VO2 (L/min * 4.85 ~ kcal/min) so gradient magnitude matches rate loss!
            loss = loss + gas_scale * 0.35 * F.smooth_l1_loss(out["vo2"][has_vo2] * 4.85, batch["vo2"][has_vo2] * 4.85, beta=0.35)
        has_vco2 = batch["vco2"] > 0.0
        if "vco2" in out and has_vco2.any():
            loss = loss + gas_scale * 0.20 * F.smooth_l1_loss(out["vco2"][has_vco2] * 4.85, batch["vco2"][has_vco2] * 4.85, beta=0.35)

    # Kinetic derivative loss on contiguous 60s pairs
    if out_prev is not None and batch_prev is not None:
        both_rate = (batch["rate"] > 0.0) & (batch_prev["rate"] > 0.0)
        if both_rate.any():
            d_pred = out["rate"][both_rate] - out_prev["rate"][both_rate]
            d_true = batch["rate"][both_rate] - batch_prev["rate"][both_rate]
            loss = loss + delta_weight * F.smooth_l1_loss(d_pred, d_true, beta=0.30)

    # Privileged Multi-Sensor Teacher -> Masked Deployment Student Self-Distillation (LUPI)
    if teacher_out is not None:
        t_rate = teacher_out["rate"].detach()
        loss = loss + lupi_weight * F.smooth_l1_loss(pred_rate, t_rate, beta=0.35)
        if "latent" in out and "latent" in teacher_out:
            z_s = F.normalize(out["latent"], dim=-1)
            z_t = F.normalize(teacher_out["latent"].detach(), dim=-1)
            loss = loss + .75 * lupi_weight * (1.0 - (z_s * z_t).sum(dim=-1)).mean()

    return loss


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    store: GPUMultimodalStore,
    win_ids: np.ndarray,
    topology_mode: str = "any_deploy",
    batch_size: int = 96,
    online_hr_anchors: torch.Tensor = None,
    return_extras: bool = False,
):
    model.eval()
    preds_rate, preds_vo2, latents, weights_l, alphas_l, exp_l, clean_l = [], [], [], [], [], [], []
    for start in range(0, len(win_ids), batch_size):
        sl = slice(start, start + batch_size)
        w_sub = torch.as_tensor(win_ids[sl], dtype=torch.long, device=store.device)
        b = store.gather_windows(w_sub, prefix_truncate_prob=0.0, topology_mode=topology_mode)
        anch = torch.as_tensor(online_hr_anchors[sl],device=store.device,dtype=torch.float32).reshape(-1,1) if online_hr_anchors is not None else None
        out = model(b, online_hr_anchor=anch) if isinstance(model, PhysioMambaMoE) else model(b)
        preds_rate.append(out["rate"].cpu().numpy())
        if "vo2" in out:
            preds_vo2.append(out["vo2"].cpu().numpy())
        if return_extras:
            if "latent" in out:
                latents.append(out["latent"].cpu().numpy())
            if "expert_weights" in out:
                weights_l.append(out["expert_weights"].cpu().numpy())
                exp_l.append(out["expert_rates"].cpu().numpy())
                clean_l.append(out["filtered_hr"].cpu().numpy())
            if "hr_alpha" in out:
                alphas_l.append(out["hr_alpha"].cpu().numpy())

    rate_arr = np.concatenate(preds_rate, axis=0)
    if not return_extras:
        return rate_arr
    return {
        "rate": rate_arr,
        "vo2": np.concatenate(preds_vo2, axis=0) if preds_vo2 else None,
        "expert_rates": np.concatenate(exp_l) if exp_l else None,
        "filtered_hr": np.concatenate(clean_l) if clean_l else None,
        "latent": np.concatenate(latents, axis=0) if latents else None,
        "expert_weights": np.concatenate(weights_l, axis=0) if weights_l else None,
        "hr_alpha": np.concatenate(alphas_l, axis=0) if alphas_l else None,
    }


def train_deep_model(
    model: nn.Module,
    store: GPUMultimodalStore,
    train_win_ids: np.ndarray,
    steps: int = 900,
    batch_size: int = 128,
    lr: float = 1.6e-3,
    weight_decay: float = 8e-3,
    train_topology: str = "stochastic_student",
    val_topology: str = "any_deploy",
    enable_lupi: bool = True,
    prefix_trunc_prob: float = 0.35,
    corrupt_hr_prob: float = 0.18,
    seed: int = 20261204,
    val_win_ids=None, gas_scale=1., delta_weight=.25, lupi_weight=.2,
) -> nn.Module:
    """
    Trains any sequence model or `PhysioMambaMoE` with inner subject-disjoint validation early selection!
    """
    dev = store.device
    model = model.to(dev)
    df_tr_all = store.df.iloc[train_win_ids].copy()

    if val_win_ids is None:
        tr_u, val_u = split_inner_val_uids(df_tr_all, val_frac=0.14, seed=seed)
        is_val = df_tr_all["uid"].isin(val_u).to_numpy()
        tr_ids = train_win_ids[~is_val]
        val_ids = train_win_ids[is_val]
    else:
        tr_ids, val_ids = train_win_ids, np.asarray(val_win_ids, dtype=np.int64)
    if set(store.df.iloc[tr_ids].uid) & set(store.df.iloc[val_ids].uid):
        raise ValueError("inner train/validation overlap")
    tr_mask = torch.zeros(len(store.df),device=dev,dtype=torch.bool)
    tr_mask[torch.as_tensor(tr_ids,device=dev)] = True

    df_tr = store.df.iloc[tr_ids]
    probs = make_balanced_weights(df_tr)

    rng_np = np.random.default_rng(seed)
    torch.manual_seed(seed)
    rng_gpu = torch.Generator(device=dev).manual_seed(seed + 7)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)

    best_state = None
    best_val_mae = float("inf")
    eval_every = max(120, steps // 6)
    is_physio = isinstance(model, PhysioMambaMoE)

    for step in range(1, steps + 1):
        model.train()
        pick = rng_np.choice(len(tr_ids), size=min(batch_size, len(tr_ids)), replace=True, p=probs)
        w_batch = torch.as_tensor(tr_ids[pick], dtype=torch.long, device=dev)

        rng_state = rng_gpu.get_state()
        b_stu = store.gather_windows(
            w_batch,
            prefix_truncate_prob=prefix_trunc_prob,
            topology_mode=train_topology,
            rng=rng_gpu,
            corrupt_hr_prob=corrupt_hr_prob if is_physio else 0.0,
        )
        out_stu = model(b_stu)

        # Privileged Teacher forward on full clean sensors (LUPI)
        t_out = None
        if enable_lupi and is_physio and train_topology == "stochastic_student":
            b_tea = store.gather_windows(w_batch, prefix_truncate_prob=0.0, topology_mode="full")
            t_out = model(b_tea)

        # Contiguous previous-60s derivative pair on 50% of steps for speed & curve sharpness!
        out_prev, b_prev = None, None
        if step % 2 == 0:
            prev_ids = store.win_prev_id[w_batch]
            has_p = (prev_ids >= 0) & tr_mask[torch.where(prev_ids>=0,prev_ids,w_batch)]
            if has_p.sum() >= 8:
                pair_rng = torch.Generator(device=dev)
                pair_rng.set_state(rng_state)
                b_prev = store.gather_windows(
                    torch.where(has_p,prev_ids,w_batch),
                    prefix_truncate_prob=prefix_trunc_prob,
                    topology_mode=train_topology,
                    rng=pair_rng, corrupt_hr_prob=corrupt_hr_prob if is_physio else 0.,
                )
                # Mask out invalid prev entries
                b_prev["rate"] = torch.where(has_p, b_prev["rate"], torch.full_like(b_prev["rate"], -1.0))
                out_prev = model(b_prev)

        loss = compute_multigranular_loss(out_stu, b_stu, out_prev, b_prev, t_out,
                                         gas_scale,delta_weight,lupi_weight)
        if t_out is not None:
            loss = loss + .35 * compute_multigranular_loss(t_out,b_tea,gas_scale=gas_scale)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite training loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()

        if len(val_ids) and (step % eval_every == 0 or step == steps):
            val_df = store.df.iloc[val_ids]
            target = "rate_kcal_min" if val_df.rate_kcal_min.notna().any() else "vo2_l_min"
            has_r = val_df[target].notna().to_numpy()
            if has_r.any():
                if target == "rate_kcal_min":
                    vp = predict_dataset(model,store,val_ids[has_r],topology_mode=val_topology)
                else:
                    vp = predict_dataset(model,store,val_ids[has_r],topology_mode=val_topology,return_extras=True)["vo2"]
                if vp is None:
                    raise ValueError("VO2 validation requires a real trained VO2 head")
                v = val_df.loc[has_r,["dataset","uid",target]].copy()
                v["err"] = np.abs(vp - v[target].to_numpy())
                v_mae = v.groupby(["dataset","uid"]).err.mean().groupby("dataset").mean().mean()
                if v_mae < best_val_mae:
                    best_val_mae = v_mae
                    best_state = {k:x.detach().cpu().clone() for k,x in model.state_dict().items()}
                    model.best_step = step

    if best_state is not None:
        model.load_state_dict(best_state)
    model.validation_error = float(best_val_mae)
    model.eval()
    return model
