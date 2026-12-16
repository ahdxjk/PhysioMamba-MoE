"""Clean training entrypoint for PhysioMamba-MoE (LODO or Joint 5-fold CV)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from config import CACHE_DIR, CKPT_DIR, SEEDS, SPLIT_DIR
from data_pipeline.make_splits import allowed_ssl_mask
from models.dataset_gpu import GPUMultimodalStore
from models.residual_and_masking import (
    PhysioMambaMoEFinal,
    adaptive_modality_mask,
    calibrate_chest_threshold,
)
from training.trainer_core import (
    compute_multigranular_loss,
    make_balanced_weights,
    multisite_examples,
    pretrain_multisite,
    pretrain_physio_ssl,
    split_inner_val_uids,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def evaluate_macro_mae(model, store: GPUMultimodalStore, val_df: pd.DataFrame, batch_size: int = 128) -> float:
    model.eval()
    ids = val_df["window_id"].to_numpy(dtype=np.int64)
    preds = np.empty(len(ids), dtype=np.float64)
    for start in range(0, len(ids), batch_size):
        sl = slice(start, min(start + batch_size, len(ids)))
        b = store.gather_windows(torch.as_tensor(ids[sl], device=store.device), topology_mode="any_deploy")
        preds[sl] = model(b)["rate"].reshape(-1).cpu().numpy()
    err = np.abs(preds - val_df["rate_kcal_min"].to_numpy(dtype=np.float64))
    per_person = val_df[["dataset", "uid"]].assign(err=err).groupby(["dataset", "uid"])["err"].mean()
    return float(per_person.groupby(level=0).mean().mean())


def fit_fold(
    store: GPUMultimodalStore,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    test_ids: np.ndarray,
    holdout_but: bool,
    seed: int,
    steps: int = 900,
    ssl_steps: int = 320,
    batch_size: int = 96,
):
    set_seed(seed)
    df = store.df
    train_df = df.iloc[train_ids]
    val_df = df.iloc[val_ids]
    val_df = val_df[val_df["rate_kcal_min"].notna()]

    train_uids = set(train_df["uid"])
    excluded_uids = set(df.iloc[np.r_[val_ids, test_ids]]["uid"])
    if train_uids & excluded_uids:
        raise ValueError("Participant overlap detected between train and validation/test sets.")

    cutoff, source_tails = calibrate_chest_threshold(store, train_ids)
    model = PhysioMambaMoEFinal(cutoff=cutoff).to(store.device)
    model.info["source_tails"] = source_tails

    native_steps = 0
    multisite_draws: dict[str, int] = {}
    if ssl_steps > 0:
        ssl_pids: set[str] = set()
        ssl_cache = CACHE_DIR / "but_ssl_daily.npz"
        if ssl_cache.exists():
            with np.load(ssl_cache, allow_pickle=False) as f_ssl:
                pids = f_ssl["pid"].astype(str)
            use = allowed_ssl_mask(pids, train_uids, set(df["uid"]) | excluded_uids, holdout_but=holdout_but)
            ssl_pids = set(map(str, pids[use]))
        # Split SSL updates equally between unlabeled BUT daily segments and multisite source
        # segments, drawing strictly from source cohorts whenever BUT is held out.
        native_steps = ssl_steps // 2 if ssl_pids else 0
        if native_steps > 0:
            pretrain_physio_ssl(model, ssl_pids, steps=native_steps, device=store.device, seed=seed)
        multisite_steps = ssl_steps - native_steps
        if multisite_steps > 0:
            multisite_draws = pretrain_multisite(
                model, store, multisite_examples(store, train_ids), steps=multisite_steps, seed=seed
            )

    probs = make_balanced_weights(train_df)
    rng = np.random.default_rng(seed)
    tg = torch.Generator(device=store.device).manual_seed(seed + 7)
    opt = torch.optim.AdamW(model.parameters(), lr=1.6e-3, weight_decay=8e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)

    membership = torch.zeros(len(df), device=store.device, dtype=torch.bool)
    membership[torch.as_tensor(train_ids, device=store.device)] = True

    best_state, best_val, best_step = None, float("inf"), 0
    aug_kw = dict(prefix_truncate_prob=0.35, topology_mode="stochastic_student", corrupt_hr_prob=0.18)

    for step in range(1, steps + 1):
        model.train()
        pick = rng.choice(len(train_ids), size=min(batch_size, len(train_ids)), replace=True, p=probs)
        ids = torch.as_tensor(train_ids[pick], device=store.device)

        rng_state = tg.get_state()
        b_student = adaptive_modality_mask(store, ids, tg, aug_kw, step)
        b_teacher = store.gather_windows(ids, topology_mode="full")

        p_student = model(b_student)
        p_teacher = model(b_teacher)

        p_prev, b_prev = None, None
        prev_ids = store.win_prev_id[ids]
        if step % 2 == 0:
            mask = prev_ids.ge(0) & membership[torch.where(prev_ids >= 0, prev_ids, ids)]
            if mask.sum() >= 8:
                prev_rng = torch.Generator(device=store.device)
                prev_rng.set_state(rng_state)
                b_prev = adaptive_modality_mask(
                    store, torch.where(mask, prev_ids, ids), prev_rng, aug_kw, step
                )
                b_prev["rate"] = b_prev["rate"].masked_fill(~mask, -1.0)
                p_prev = model(b_prev)

        loss = compute_multigranular_loss(p_student, b_student, p_prev, b_prev, p_teacher) + 0.35 * compute_multigranular_loss(
            p_teacher, b_teacher
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        scheduler.step()

        if step % 150 == 0 or step == steps:
            val_err = evaluate_macro_mae(model, store, val_df)
            if val_err < best_val:
                best_val, best_step = val_err, step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, {
        "best_step": best_step,
        "val_macro_mae_kcal_min": best_val,
        "cutoff": cutoff,
        "parameters": sum(p.numel() for p in model.parameters()),
        "raw_but_ssl_steps": native_steps,
        "multisite_ssl_steps": ssl_steps - native_steps,
        "multisite_ssl_source_draws": multisite_draws,
    }


def resolve_split_uids(manifest: dict, task: str, fold: str) -> tuple[set[str], set[str], bool]:
    """Resolve participant-disjoint train/test UIDs from master_splits.json."""
    if task == "lodo":
        folds = manifest["task2_lodo"]
        if fold not in folds:
            raise ValueError(f"Unknown LODO cohort {fold!r}; valid cohorts: {sorted(folds)}")
        entry = folds[fold]
        return set(entry["train_uids"]), set(entry["test_uids"]), (fold == "but")
    fold_idx = int(fold)
    uid_to_fold = manifest["task1_joint_multicenter_5fold"]["uid_to_fold"]
    if fold_idx not in set(uid_to_fold.values()):
        raise ValueError(f"Unknown joint CV fold {fold!r}; expected 0..4")
    train_uids = {u for u, f in uid_to_fold.items() if f != fold_idx}
    test_uids = {u for u, f in uid_to_fold.items() if f == fold_idx}
    return train_uids, test_uids, False


def main():
    parser = argparse.ArgumentParser(description="Train finalized PhysioMamba-MoE on a LODO or Joint CV fold.")
    parser.add_argument("--task", choices=["lodo", "joint"], default="lodo")
    parser.add_argument("--fold", type=str, required=True, help="Cohort name for LODO (e.g., agh) or fold index 0-4.")
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--ssl-steps", type=int, default=320)
    parser.add_argument("--out", type=Path, default=CKPT_DIR)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    store = GPUMultimodalStore(device=device)
    manifest = json.loads((SPLIT_DIR / "master_splits.json").read_text(encoding="utf-8"))

    outer_train_uids, test_uids, holdout_but = resolve_split_uids(manifest, args.task, args.fold)
    df = store.df
    outer_train_df = df[df["uid"].isin(outer_train_uids)]
    tr_uids, val_uids = split_inner_val_uids(outer_train_df, val_frac=0.14, seed=args.seed)

    train_ids = df.index[df["uid"].isin(tr_uids)].to_numpy(dtype=np.int64)
    val_ids = df.index[df["uid"].isin(val_uids)].to_numpy(dtype=np.int64)
    test_ids = df.index[df["uid"].isin(test_uids)].to_numpy(dtype=np.int64)

    model, meta = fit_fold(
        store, train_ids, val_ids, test_ids,
        holdout_but=holdout_but, seed=args.seed, steps=args.steps, ssl_steps=args.ssl_steps
    )
    args.out.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out / f"physiomamba_{args.task}_{args.fold}_seed{args.seed}.pt"
    torch.save({"state_dict": model.state_dict(), "info": model.info, "meta": meta}, ckpt_path)
    print(f"Saved checkpoint to {ckpt_path} | meta={meta}")


if __name__ == "__main__":
    main()
