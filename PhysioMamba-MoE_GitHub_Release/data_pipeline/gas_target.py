"""Causal, time-weighted calorimetry over right-closed 60-second windows."""
import numpy as np
import pandas as pd
from config import WEIR_O2_KCAL_PER_L, WEIR_CO2_KCAL_PER_L, KCAL_MIN_TO_WATTS, MIN_GAS_COVERAGE_S, TICK_SECONDS


def weir_kcal_min(vo2_l_min, vco2_l_min):
    return WEIR_O2_KCAL_PER_L * vo2_l_min + WEIR_CO2_KCAL_PER_L * vco2_l_min


def integrate_gas_windows(times_s, vo2_l_min, vco2_l_min=None, direct_kcal_min=None,
                          candidate_ends_s=None, max_gap_s=10., min_cov_s=MIN_GAS_COVERAGE_S):
    """Use completed breath intervals only. Each breath describes the preceding interval.

    An invalid observation breaks interval support. A known interbreath gap exceeding
    max_gap_s invalidates every overlapping window ending after the gap. The unfinished
    interval at the window end contributes no coverage or gas.
    """
    columns = ["end_s", "coverage_s", "vo2_l_min", "vco2_l_min", "rer", "rate_kcal_min", "power_W"]
    empty = pd.DataFrame(columns=columns)
    t = np.asarray(times_s, dtype=float)
    fields = {k: np.asarray(v, dtype=float) for k, v in
              (("vo2", vo2_l_min), ("vco2", vco2_l_min), ("direct", direct_kcal_min)) if v is not None}
    if not fields:
        raise ValueError("a gas stream or a directly measured power stream is required")
    frame = pd.DataFrame(fields, index=t)
    frame = frame.loc[np.isfinite(t) & (t >= 0)].where(lambda x: np.isfinite(x) & (x > 0))
    frame = frame.groupby(level=0).median().sort_index()
    ts = frame.index.to_numpy(float)
    if len(ts) < 2:
        return empty
    values = frame.to_numpy(float)
    dt = np.diff(ts)
    ok_observation = np.isfinite(values).all(axis=1)
    ok = (dt <= max_gap_s) & ok_observation[1:] & ok_observation[:-1]
    a, b, v = ts[:-1][ok], ts[1:][ok], values[1:][ok]
    if len(a) == 0:
        return empty
    ends = (np.arange(60, int(np.floor(ts[-1])) + 1, TICK_SECONDS, dtype="int64")
            if candidate_ends_s is None else np.asarray(candidate_ends_s, dtype="int64"))
    starts = ends - 60.
    lo, hi = np.searchsorted(b, starts, side="right"), np.searchsorted(b, ends, side="right")
    ix = np.minimum(lo, len(a)-1)
    cut = np.where(hi > lo, np.maximum(0., starts - a[ix]), 0.)
    width = b-a
    total = np.r_[0., np.cumsum(width)]
    cov = total[hi] - total[lo] - cut
    # With dropout (including invalid gas observations), use distances between
    # consecutive valid observations, explicitly rejecting long internal gaps.
    measured = ts[ok_observation]
    gaps = np.diff(measured) > max_gap_s
    gap_a, gap_b = measured[:-1][gaps], measured[1:][gaps]
    crossed = np.searchsorted(gap_b, starts, side="right") < np.searchsorted(gap_b, ends, side="right")
    j = np.searchsorted(measured, ends, side="right") - 1
    eligible = ((ends >= 60) & (hi > lo) & (cov >= min_cov_s-1e-8) & ~crossed
                & (j >= 0) & (ends - measured[j.clip(min=0)] <= max_gap_s))
    if not eligible.any():
        return empty
    sums = np.vstack((np.zeros((1,v.shape[1])), np.cumsum(width[:,None]*v, axis=0)))
    avg = ((sums[hi[eligible]] - sums[lo[eligible]] - cut[eligible,None] * v[ix[eligible]])
           / cov[eligible,None])
    vals = dict(zip(frame.columns, avg.T))
    o, c = vals.get("vo2", np.nan), vals.get("vco2", np.nan)
    kcal = weir_kcal_min(o, c) if "vco2" in vals and "vo2" in vals else vals.get("direct", np.nan)
    return pd.DataFrame(dict(end_s=ends[eligible], coverage_s=cov[eligible], vo2_l_min=o,
                             vco2_l_min=c, rer=c/o, rate_kcal_min=kcal, power_W=kcal*KCAL_MIN_TO_WATTS),
                        columns=columns)
