"""Zero-shot gas-exchange (VO2, VCO2, RER), Weir identity, and 90% PI / CRPS evaluation utilities."""
from __future__ import annotations

import math
import numpy as np
from scipy.stats import norm

from config import KCAL_MIN_TO_WATTS, WEIR_CO2_KCAL_PER_L, WEIR_O2_KCAL_PER_L


def gaussian_crps_and_pi90(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray):
    """Exact Gaussian analytical CRPS and nominal 90% prediction interval coverage/width."""
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-6)
    z = (np.asarray(y_true, dtype=np.float64) - np.asarray(mu, dtype=np.float64)) / sigma
    crps = sigma * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / math.sqrt(math.pi))
    z90 = norm.ppf(0.95)
    cover90 = (np.abs(z) <= z90).astype(np.float64)
    width90 = 2.0 * z90 * sigma
    return crps, cover90, width90


def ensemble_total_variance(seed_means: np.ndarray, seed_stds: np.ndarray):
    """Combine per-seed means and predictive standard deviations via the law of total variance."""
    mu = np.mean(seed_means, axis=0)
    sigma = np.sqrt(np.mean(seed_stds ** 2, axis=0) + np.var(seed_means, axis=0))
    return mu, sigma


def check_weir_and_rer_invariants(vo2: np.ndarray, vco2: np.ndarray, rate_kcal_min: np.ndarray) -> dict[str, float]:
    """Verify non-protein Weir consistency and physiological RER bounds [0.68, 1.30]."""
    weir_W = (WEIR_O2_KCAL_PER_L * vo2 + WEIR_CO2_KCAL_PER_L * vco2) * KCAL_MIN_TO_WATTS
    pred_W = rate_kcal_min * KCAL_MIN_TO_WATTS
    rer = vco2 / np.maximum(vo2, 1e-6)
    return {
        "max_weir_err_W": float(np.max(np.abs(weir_W - pred_W))),
        "rer_in_bounds_pct": float(((rer >= 0.68 - 1e-5) & (rer <= 1.30 + 1e-5)).mean() * 100.0),
    }
