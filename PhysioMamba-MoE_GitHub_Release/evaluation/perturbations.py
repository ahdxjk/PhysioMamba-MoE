"""Paired sensing interventions at evaluation, with no access to external test data.

Views are pre-aligned arrays, not scores. Average only PREDICTIONS across the
same seeds before summarize_views. Keep all metadata unchanged. Units on disk
are kcal/min, reported errors and error differences are in W.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

W = 4184.0 / 60.0
GAPS = {"gap15": 3, "gap30": 6, "gap60": 12}
IMU_GAPS = {"imu15": 3, "imu30": 6, "imu60": 12}
DUAL = ("no_cardio", "no_motion", *GAPS, *IMU_GAPS)
PERTURBATIONS = (*DUAL, "one_site")
PREDICTIONS = ("clean", *PERTURBATIONS)
METADATA = ("window_id", "availability", "eligible", "multisite")
INPUTS = ("valid_step", "cardio", "site_mask", "imu_spec", "imu_wave", "demo", "aux")


def _availability(b):
    """Mirror the physical gates before any forced cardiac fallback."""
    valid = b["valid_step"][:, -12:]
    c = b["cardio"][:, -12:]
    sm = b["site_mask"][:, -12:] & valid.unsqueeze(-1)
    heart = torch.maximum((c[:, :, 1] * valid).sum(1), (c[:, :, 13] * valid).sum(1)) >= 3
    motion = sm.any(-1).sum(1) >= 3
    multisite = (sm.sum(1) >= 3).sum(1) >= 2
    return heart.to(torch.int8) + 2 * motion.to(torch.int8), multisite


def _mask(b, key):
    """Return fresh changed tensors. Preserve demographics, respiration and temperatures.

    no_motion only removes IMU data, retaining PPG. no_cardio removes every HR
    and PPG feature, including quality and validity. The initial input dictionary
    has no external HR anchor. Cardiac gaps remove the final 3/6/12 ticks,
    leaving only earlier cardiac history available to recompute the anchor.
    IMU gaps remove the final 3/6/12 ticks of motion from every site and
    preserve all cardiac inputs. These are modality-level interventions.
    """
    if key == "no_cardio":
        return {**b, "cardio": torch.zeros_like(b["cardio"])}
    if key in GAPS:
        c = b["cardio"].clone()
        c[:, -GAPS[key]:] = 0
        return {**b, "cardio": c}
    if key == "no_motion":
        return {**b, **{k: torch.zeros_like(b[k]) for k in ("site_mask", "imu_spec", "imu_wave")}}
    if key in IMU_GAPS:
        z = dict(b)
        for k in ("site_mask", "imu_spec", "imu_wave"):
            z[k] = b[k].clone()
            z[k][:, -IMU_GAPS[key]:] = 0
        return z
    if key == "one_site":
        # Select using only observed coverage through the endpoint. Ties in
        # site index order: chest, thigh, wrist, ankle. No activity/target cue.
        present = b["site_mask"] & b["valid_step"].unsqueeze(-1)
        choice = present[:, -12:].sum(1).argmax(1)
        keep = torch.arange(present.size(-1), device=present.device)[None, :] == choice[:, None]
        mask = present & keep[:, None, :]
        return {**b, "site_mask": mask,
                "imu_spec": b["imu_spec"].masked_fill(~mask[..., None], 0),
                "imu_wave": b["imu_wave"].masked_fill(~mask[..., None, None], 0)}
    raise KeyError(key)


@torch.inference_mode()
def predict_views(model, store, ids, batch_size=128):
    """Frozen endpoint replay. IDs and predictions retain the supplied order.

    availability encodes cardiac=1 and motion=2 as bits. eligible means both
    pass the 25% gate on the unperturbed trailing 60 s. All DUAL contrasts
    use this same subset. one_site requires at least two 25%-covered sites
    but does not require HR. Unscored perturbations are NaN. clean is the
    unmodified any_deploy prediction on every requested endpoint.
    """
    if isinstance(ids, torch.Tensor):
        ids = ids.detach().cpu().numpy()
    ids = np.asarray(ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu") or batch_size <= 0:
        raise ValueError("Expected integer window IDs and a positive batch size")
    ids = ids.astype(np.int64, copy=False)
    if ids.size and (ids.min() < 0 or ids.max() >= len(store.df)):
        raise IndexError("Window IDs outside the store")
    pred = {k: torch.full((len(ids),), float("nan"), dtype=torch.float32, device=store.device)
            for k in PREDICTIONS}
    bits = torch.empty(len(ids), dtype=torch.int8, device=store.device)
    multi = torch.empty_like(bits)
    mode = model.training
    model.eval()
    try:
        for start in range(0, len(ids), batch_size):
            sl = slice(start, start + batch_size)
            ix = torch.as_tensor(ids[sl], device=store.device)
            source = store.gather_windows(ix, topology_mode="any_deploy")
            # Pass only observable model inputs. No outcome, cohort or stored HR anchor.
            b = {k: source[k] for k in INPUTS}
            status, many = _availability(b)
            bits[sl] = status
            multi[sl] = many
            pred["clean"][sl] = model(b)["rate"].reshape(-1)
            for select, keys in ((status == 3, DUAL), (many, ("one_site",))):
                rows = torch.nonzero(select).flatten()
                if rows.numel() == 0:
                    continue
                block = (b if rows.numel() == ix.numel() else
                         {k: v.index_select(0, rows) for k, v in b.items()})
                for key in keys:
                    rate = model(_mask(block, key))["rate"].reshape(-1)
                    pred[key][sl][rows] = rate
    finally:
        model.train(mode)
    result = {k: v.cpu().numpy() for k, v in pred.items()}
    status = bits.cpu().numpy()
    result.update(window_id=ids.copy(), availability=status, eligible=(status == 3).astype(np.int8),
                  multisite=multi.cpu().numpy())
    _check(ids, result)
    return result


def _check(ids, v):
    if any(np.shape(v[k]) != ids.shape for k in (*METADATA, *PREDICTIONS)):
        raise ValueError("Endpoint array shape mismatch")
    if not np.array_equal(v["window_id"], ids):
        raise ValueError("Endpoint IDs do not match or are out of order")
    if not np.isin(v["availability"], [0, 1, 2, 3]).all():
        raise ValueError("Unknown sensor-coverage bit")
    if not np.array_equal(v["eligible"], np.asarray(v["availability"]) == 3):
        raise ValueError("Dual coverage and eligibility differ")
    if not np.isin(v["multisite"], [0, 1]).all():
        raise ValueError("Invalid multi-site flag")
    if not np.isfinite(v["clean"]).all():
        raise ValueError("Non-finite baseline prediction")
    for key in PERTURBATIONS:
        ok = np.asarray(v["multisite" if key == "one_site" else "eligible"], bool)
        z = np.asarray(v[key])
        if not np.isfinite(z[ok]).all() or not np.isnan(z[~ok]).all():
            raise ValueError("Missing or off-protocol " + key + " prediction")


def _draw(delta, rng, n_boot):
    # delta has columns [increase, optional reference increase, optional excess].
    out = np.empty((n_boot, delta.shape[1]))
    for start in range(0, n_boot, 256):
        count = min(256, n_boot - start)
        pick = rng.integers(0, len(delta), size=(count, len(delta)))
        out[start:start+count] = delta[pick].mean(1)
    return out


def _pack(means, draws):
    intervals = np.quantile(draws, [0.025, 0.975], axis=0).T.tolist()
    info = dict(clean_W=float(means[0]), perturbed_W=float(means[1]),
                increase_W=float(means[2]), ci95_W=intervals[0])
    if len(means) == 7:
        info.update(reference_clean_W=float(means[3]), reference_perturbed_W=float(means[4]),
                    reference_increase_W=float(means[5]), reference_ci95_W=intervals[1],
                    excess_increase_W=float(means[6]), excess_ci95_W=intervals[2])
    return info


def _counts(keys):
    return dict(n_people=int(keys.drop_duplicates().shape[0]), n_windows=len(keys),
                n_cohorts=int(keys.dataset.nunique()))


def summarize_views(df, views, *, n_boot=10000, reference=None):
    """Paired endpoint differences after ensembling, with participant bootstrap CIs.

    df must match views['window_id'] in order. Optional reference is the same
    views mapping for the comparator. Positive increase = error under masking
    minus unmodified error. Negative excess = smaller increase than reference.
    95% CIs condition on fixed fits, cohorts and subsets. No multiplicity adjustment.
    """
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError("n_boot must be positive")
    ids = df["window_id"].to_numpy()
    if df["window_id"].duplicated().any() or df[["dataset", "uid", "window_id"]].isna().any().any():
        raise ValueError("Expected unique window IDs and nonmissing participant and cohort IDs")
    _check(ids, views)
    if reference is not None:
        _check(ids, reference)
        if any(not np.array_equal(views[k], reference[k]) for k in METADATA):
            raise ValueError("Reference eligibility or endpoint identity differs")
    y = df.rate_kcal_min.to_numpy(dtype=float)
    scored = np.isfinite(y) & (y > 0)
    if not np.array_equal(scored, ~np.isnan(y)):
        raise ValueError("Invalid metabolic rate label")
    keys = df[["dataset", "uid"]].reset_index(drop=True)
    status = np.asarray(views["availability"])
    cover = {"all": _counts(keys[scored])}
    groups = dict(neither=status == 0, cardio_only=status == 1, motion_only=status == 2,
                  eligible=status == 3, multisite=np.asarray(views["multisite"], bool))
    for label, mask in groups.items():
        keep = scored & mask
        data = keys[keep]
        stats = _counts(data)
        if len(data):
            err = (views["clean"][keep] - y[keep]) * W
            each = data.assign(mae=np.abs(err), bias=err).groupby(["dataset", "uid"], sort=True).mean()
            stats.update(person_clean_W=float(each.mae.mean()), person_bias_W=float(each.bias.mean()),
                         study_clean_W=float(each.mae.groupby(level=0).mean().mean()))
        cover[label] = stats
    seed = 20260516
    output = dict(coverage=cover, n_boot=int(n_boot), seed=seed, views={},
                  definition="increase = masked - clean MAE. excess = model increase - reference increase. Units W.",
                  protocol="25% coverage on 12 trailing ticks. Cardiac = HR or PPG. gap15/30/60 remove the last 15/30/60 seconds of cardiac data. imu15/30/60 remove the corresponding motion data at every site. Auxiliary inputs and demographics held fixed. One IMU site chosen by target-minute coverage, ties chest, thigh, wrist, ankle.")
    for key in PERTURBATIONS:
        keep = scored & groups["multisite" if key == "one_site" else "eligible"]
        data = keys[keep]
        entry = dict(**_counts(data), person_equal=None, study_macro=None, by_cohort={})
        output["views"][key] = entry
        if not len(data):
            continue
        target = y[keep]
        a = np.abs(views["clean"][keep] - target) * W
        b = np.abs(views[key][keep] - target) * W
        values = dict(clean=a, masked=b, increase=b-a)
        cols = [2]
        if reference is not None:
            ra = np.abs(reference["clean"][keep] - target) * W
            rb = np.abs(reference[key][keep] - target) * W
            values.update(ref_clean=ra, ref_masked=rb, ref_increase=rb-ra, excess=(b-a)-(rb-ra))
            cols += [5, 6]
        people = data.assign(**values).groupby(["dataset", "uid"], sort=True).mean()
        rng = np.random.default_rng(seed)
        counts = data.groupby("dataset").size()
        means, draws = [], []
        for study, members in people.groupby(level=0, sort=True):
            x = members.to_numpy()
            means.append(x.mean(0))
            draws.append(_draw(x[:, cols], rng, n_boot))
            entry["by_cohort"][str(study)] = dict(n_people=len(x), n_windows=int(counts[study]),
                                                  **_pack(means[-1], draws[-1]))
        x = people.to_numpy()
        entry["person_equal"] = _pack(x.mean(0), _draw(x[:, cols], rng, n_boot))
        entry["study_macro"] = _pack(np.mean(means, axis=0), np.mean(draws, axis=0))
    return output

