"""SO(3)-invariant spectral-temporal IMU kinematics, cardiovascular SQI, and anthropometric priors."""
import numpy as np
from config import CARDIO_DIM, IMU_SPEC_DIM, DEMO_DIM


def compute_anthropometrics(age: float, male: float, height_cm: float, weight_kg: float) -> np.ndarray:
    """
    Returns 7-dim standardized static anthropometric vector with physical scales + Henry 2005 BMR prior.
    Handles missing demographics gracefully (using neutral population defaults if NaN, e.g., Ingraham).
    """
    has_demo = np.isfinite([age, male, height_cm, weight_kg]).all() and weight_kg > 15 and height_cm > 80
    if not has_demo:
        # Neutral adult reference when dataset lacks individual static table
        a, m, h, w = 30.0, 0.5, 172.0, 72.0
    else:
        a, m, h, w = float(age), float(male), float(height_cm), float(weight_kg)

    bmi = w / ((h / 100.0) ** 2)
    # DuBois BSA (m^2)
    bsa = 0.007184 * (w ** 0.425) * (h ** 0.725)

    # Henry 2005 BMR (kcal/day -> kcal/min)
    grp = int(np.searchsorted([18.0, 30.0, 60.0], a, side="right"))
    coeffs_f = [[9.40, 249.0, 462.0], [10.4, 615.0, -282.0], [8.18, 502.0, -11.6], [8.52, 421.0, 10.7]]
    coeffs_m = [[15.6, 266.0, 299.0], [14.4, 313.0, 113.0], [11.4, 541.0, -137.0], [11.4, 541.0, -256.0]]
    cf = coeffs_f[grp]
    cm = coeffs_m[grp]
    bmr_f = cf[0] * w + cf[1] * (h / 100.0) + cf[2]
    bmr_m = cm[0] * w + cm[1] * (h / 100.0) + cm[2]
    bmr_day = m * bmr_m + (1.0 - m) * bmr_f
    bmr_kcal_min = bmr_day / 1440.0

    return np.array([
        (a - 40.0) / 20.0,
        (m - 0.5) / 0.5 if has_demo else 0.0,
        (h - 170.0) / 12.0 if has_demo else 0.0,
        (w - 75.0) / 16.0 if has_demo else 0.0,
        (bmi - 24.5) / 4.5 if has_demo else 0.0,
        (bsa - 1.85) / 0.22 if has_demo else 0.0,
        bmr_kcal_min if has_demo else 1.15,
    ], dtype=np.float32)


def build_cardio_ticks(
    ticks_s: np.ndarray,
    hr_times_s: np.ndarray = None,
    hr_vals_bpm: np.ndarray = None,
    vendor_sqi_5s: np.ndarray = None,
    ppg_feats_5s: np.ndarray = None,
    max_hold_s: float = 10.0,
) -> np.ndarray:
    """
    Builds causal 14-dim cardiovascular + intrinsic SQI vector at every right-closed 5s tick.
    Columns:
      0: hr_norm ((bpm - 110) / 35), causal forward-held across gaps for smooth state continuity
      1: hr_valid (1.0 if fresh valid HR within max_hold_s, else 0.0)
      2: staleness (seconds since last valid HR / 15.0, clipped to [0, 2])
      3: dhr_5s ((hr_t - hr_{t-1}) / 10.0)
      4: dhr_30s ((hr_t - hr_{t-6}) / 25.0)
      5: hr_std_30s (trailing 6-tick std / 15.0)
      6: hr_flat_rate (fraction of |dhr| < 0.05 in trailing 6 ticks -> frozen artifact detector)
      7: hr_jump_flag (1.0 if |dhr_5s| > 18 bpm or bpm < 38 or bpm > 215 -> spike detector)
      8: vendor_sqi ([0, 1], 0.5 when unavailable)
      9: has_vendor_sqi (1.0 if available else 0.0)
      10..13: optical PPG spectral features (peak_hz_norm, concentration, band_frac, has_ppg)
    """
    n = len(ticks_s)
    out = np.zeros((n, CARDIO_DIM), dtype=np.float32)
    out[:, 8] = 0.5

    raw_bpm = np.full(n, np.nan, dtype=np.float32)
    staleness = np.full(n, 30.0, dtype=np.float32)

    if hr_times_s is not None and hr_vals_bpm is not None and len(hr_times_s) > 0:
        ht = np.asarray(hr_times_s, dtype=np.float64)
        hv = np.asarray(hr_vals_bpm, dtype=np.float64)
        ok = np.isfinite(ht) & np.isfinite(hv) & (hv >= 30.0) & (hv <= 240.0)
        if ok.any():
            ht = ht[ok]
            hv = hv[ok]
            order = np.argsort(ht, kind="mergesort")
            ht, hv = ht[order], hv[order]
            for i, tk in enumerate(ticks_s):
                a = np.searchsorted(ht, tk - 5.0, side="right")
                b = np.searchsorted(ht, tk, side="right")
                if b > a:
                    raw_bpm[i] = float(np.median(hv[a:b]))
                    staleness[i] = float(max(0.0, tk - ht[b - 1]))
                elif b > 0 and (tk - ht[b - 1]) <= max_hold_s:
                    raw_bpm[i] = float(hv[b - 1])
                    staleness[i] = float(tk - ht[b - 1])
                elif b > 0:
                    staleness[i] = float(min(30.0, tk - ht[b - 1]))

    valid = np.isfinite(raw_bpm)
    # Causal forward-hold with 90s exponential relaxation toward 85 bpm when missing
    held = np.empty(n, dtype=np.float32)
    cur = 85.0
    for i in range(n):
        if valid[i]:
            cur = float(raw_bpm[i])
        else:
            cur = 85.0 + (cur - 85.0) * np.exp(-5.0 / 90.0)
        held[i] = cur

    out[:, 0] = (held - 110.0) / 35.0
    out[:, 1] = valid.astype(np.float32)
    out[:, 2] = np.clip(staleness / 15.0, 0.0, 2.0)

    d1 = np.zeros(n, dtype=np.float32)
    d1[1:] = held[1:] - held[:-1]
    d6 = np.zeros(n, dtype=np.float32)
    for i in range(n):
        j = max(0, i - 6)
        d6[i] = held[i] - held[j]
        seg = held[j : i + 1]
        out[i, 5] = float(np.std(seg)) / 15.0
        if len(seg) >= 3:
            out[i, 6] = float(np.mean(np.abs(np.diff(seg)) < 0.05))

    out[:, 3] = np.clip(d1 / 10.0, -4.0, 4.0)
    out[:, 4] = np.clip(d6 / 25.0, -4.0, 4.0)
    out[:, 7] = ((np.abs(d1) > 18.0) | (held < 38.0) | (held > 215.0)).astype(np.float32)

    if vendor_sqi_5s is not None:
        v = np.asarray(vendor_sqi_5s, dtype=np.float32)
        vm = np.isfinite(v)
        out[vm, 8] = np.clip(v[vm] / 100.0, 0.0, 1.0)
        out[vm, 9] = 1.0

    if ppg_feats_5s is not None:
        p = np.asarray(ppg_feats_5s, dtype=np.float32)
        pm = np.isfinite(p).all(axis=1)
        out[pm, 10:13] = p[pm, :3]
        out[pm, 13] = 1.0
        # Also populate HR norm if numerical HR is absent and PPG peak is clean!
        no_hr = (~valid) & pm & (p[:, 1] >= 0.25)
        if no_hr.any():
            ppg_bpm = p[no_hr, 0] * 60.0
            out[no_hr, 0] = (ppg_bpm - 110.0) / 35.0

    return out


def bin_imu_to_25hz_and_extract(
    times_s: np.ndarray,
    acc_g: np.ndarray,
    ticks_s: np.ndarray,
    gyro_rads: np.ndarray = None,
):
    """
    Vectorized, orientation-invariant (SO(3)) 25Hz spectral-temporal + 10Hz micro-waveform extractor!
    Input:
      times_s: [M] float64 seconds
      acc_g: [M, 3] float32 in units of g
      ticks_s: [T] int64/float64 right-closed 5s endpoints
      gyro_rads: optional [M, 3] float32 in units of rad/s (or [M, 1] single-axis trunk gyro)
    Returns:
      active_mask: bool[T] (True where >= 70% of 5s bin has valid IMU)
      spec_feats: float16[N_active, 24] exact SO(3)-invariant temporal + rFFT spectral features
      wave_10hz: float16[N_active, 50, 4] 10Hz SO(3)-invariant waveform [enmo, dyn_norm, vert_proj, gyro_norm]
    """
    n_ticks = len(ticks_s)
    if times_s is None or len(times_s) < 25:
        return np.zeros(n_ticks, dtype=bool), np.empty((0, IMU_SPEC_DIM), dtype=np.float16), np.empty((0, 50, 4), dtype=np.float16)

    t = np.asarray(times_s, dtype=np.float64)
    acc = np.asarray(acc_g, dtype=np.float32)
    acc_norm = np.linalg.norm(acc, axis=1)
    ok = np.isfinite(t) & np.isfinite(acc).all(axis=1) & (acc_norm >= 0.05) & (acc_norm <= 12.0)

    has_gyro = gyro_rads is not None
    if has_gyro:
        gyr = np.asarray(gyro_rads, dtype=np.float32)
        if gyr.ndim == 1:
            gyr = gyr[:, None]
        ok &= np.isfinite(gyr).all(axis=1) & (np.linalg.norm(gyr, axis=1) <= 45.0)
    else:
        gyr = None

    if ok.sum() < 25:
        return np.zeros(n_ticks, dtype=bool), np.empty((0, IMU_SPEC_DIM), dtype=np.float16), np.empty((0, 50, 4), dtype=np.float16)

    t = t[ok]
    acc = acc[ok]
    gyr = gyr[ok] if has_gyro else None

    # Bin onto uniform 25 Hz right-closed grid (40 ms bins) covering [ticks_s[0]-5, ticks_s[-1]]
    t0 = float(ticks_s[0] - 5.0)
    t1 = float(ticks_s[-1])
    keep_range = (t > t0) & (t <= t1)
    if keep_range.sum() < 25:
        return np.zeros(n_ticks, dtype=bool), np.empty((0, IMU_SPEC_DIM), dtype=np.float16), np.empty((0, 50, 4), dtype=np.float16)

    t = t[keep_range]
    acc = acc[keep_range]
    if has_gyro:
        gyr = gyr[keep_range]

    total_25hz = int(round((t1 - t0) * 25.0))
    idx25 = np.clip(np.ceil((t - t0) * 25.0).astype(np.int64) - 1, 0, total_25hz - 1)
    counts = np.bincount(idx25, minlength=total_25hz)
    bin_ok = counts > 0

    acc25 = np.zeros((total_25hz, 3), dtype=np.float32)
    denom = np.maximum(counts, 1).astype(np.float32)
    for c in range(3):
        acc25[:, c] = np.bincount(idx25, weights=acc[:, c], minlength=total_25hz) / denom

    if has_gyro:
        g_dim = gyr.shape[1]
        gyr25 = np.zeros((total_25hz, g_dim), dtype=np.float32)
        for c in range(g_dim):
            gyr25[:, c] = np.bincount(idx25, weights=gyr[:, c], minlength=total_25hz) / denom
    else:
        gyr25 = None

    # Preserve the observed-bin mask for the 70% coverage test. Missing bins
    # are imputed within the same completed tick below; no later tick can leak.
    # Slice into [n_ticks, 125, ...] using tick offsets
    tick_starts = np.round((ticks_s - 5.0 - t0) * 25.0).astype(np.int64)
    in_bounds = (tick_starts >= 0) & (tick_starts + 125 <= total_25hz)
    active_mask = np.zeros(n_ticks, dtype=bool)
    if not in_bounds.any():
        return active_mask, np.empty((0, IMU_SPEC_DIM), dtype=np.float16), np.empty((0, 50, 4), dtype=np.float16)

    cand_rows = np.flatnonzero(in_bounds)
    gather = tick_starts[cand_rows, None] + np.arange(125)[None, :]
    w_ok = bin_ok[gather]
    cov_ok = w_ok.mean(axis=1) >= 0.70
    act_rows = cand_rows[cov_ok]
    active_mask[act_rows] = True
    n_act = len(act_rows)
    if n_act == 0:
        return active_mask, np.empty((0, IMU_SPEC_DIM), dtype=np.float16), np.empty((0, 50, 4), dtype=np.float16)

    gather = tick_starts[act_rows, None] + np.arange(125)[None, :]
    a_win = acc25[gather]  # [N, 125, 3]
    m_win = bin_ok[gather]  # [N, 125]

    # Replace any remaining missing slots inside valid windows with window mean so FFT is artifact-free
    w_denom = np.maximum(m_win.sum(axis=1, keepdims=True), 1.0)[:, :, None]
    a_mean = (a_win * m_win[:, :, None]).sum(axis=1, keepdims=True) / w_denom
    a_win = np.where(m_win[:, :, None], a_win, a_mean)

    # Exact SO(3) Orientation-Invariant Decomposition
    mag = np.linalg.norm(a_win, axis=2)  # [N, 125]
    enmo = np.maximum(mag - 1.0, 0.0)
    a_centered = a_win - a_mean
    dyn_norm = np.linalg.norm(a_centered, axis=2)

    g_norm = np.maximum(np.linalg.norm(a_mean[:, 0, :], axis=1, keepdims=True), 1e-4)
    g_hat = a_mean[:, 0, :] / g_norm  # [N, 3] local gravity unit vector
    vert_proj = np.einsum("nti,ni->nt", a_centered, g_hat)  # [N, 125]
    horiz_vec = a_centered - vert_proj[:, :, None] * g_hat[:, None, :]
    horiz_norm = np.linalg.norm(horiz_vec, axis=2)

    da = np.diff(a_win, axis=1) * 25.0  # jerk in g/s
    jerk_norm = np.linalg.norm(da, axis=2)

    # Postural tilt change between consecutive active ticks
    tilt_change = np.zeros(n_act, dtype=np.float32)
    if n_act > 1:
        consec = (act_rows[1:] - act_rows[:-1]) == 1
        dots = np.clip((g_hat[1:] * g_hat[:-1]).sum(axis=1), -1.0, 1.0)
        tilt_change[1:][consec] = 1.0 - dots[consec]

    # rFFT over 125 samples at 25 Hz (df = 0.2 Hz, freqs = 0..12.4 Hz, length 63)
    mag_zero = mag - mag.mean(axis=1, keepdims=True)
    fft_power = (np.abs(np.fft.rfft(mag_zero, axis=1)) ** 2) / 125.0  # [N, 63]
    freqs = np.fft.rfftfreq(125, d=1.0 / 25.0)
    b_low = (freqs >= 0.4) & (freqs < 2.0)
    b_mid = (freqs >= 2.0) & (freqs < 5.0)
    b_high = (freqs >= 5.0) & (freqs <= 12.0)
    b_gait = (freqs >= 0.4) & (freqs <= 6.0)

    p_low = fft_power[:, b_low].sum(axis=1)
    p_mid = fft_power[:, b_mid].sum(axis=1)
    p_high = fft_power[:, b_high].sum(axis=1)
    gait_sub = fft_power[:, b_gait]
    gait_sum = np.maximum(gait_sub.sum(axis=1, keepdims=True), 1e-8)
    prob = gait_sub / gait_sum
    spec_ent = -(prob * np.log(np.maximum(prob, 1e-8))).sum(axis=1) / np.log(prob.shape[1])
    dom_freq = freqs[b_gait][np.argmax(gait_sub, axis=1)] / 6.0

    spec = np.zeros((n_act, IMU_SPEC_DIM), dtype=np.float32)
    # Nonlinear soft log compression log1p(k * x) keeps heavy-tailed impacts bounded and smooth
    spec[:, 0] = np.log1p(8.0 * enmo.mean(axis=1))
    spec[:, 1] = np.log1p(8.0 * np.abs(mag - mag.mean(axis=1, keepdims=True)).mean(axis=1))  # MAD
    spec[:, 2] = np.log1p(8.0 * mag.std(axis=1))
    q25, q75, q90 = np.quantile(mag, [0.25, 0.75, 0.90], axis=1)
    spec[:, 3] = np.log1p(8.0 * (q75 - q25))
    spec[:, 4] = np.log1p(6.0 * np.maximum(q90 - 1.0, 0.0))
    spec[:, 5] = np.log1p(8.0 * np.sqrt(np.mean(dyn_norm ** 2, axis=1)))
    spec[:, 6] = np.log1p(0.5 * np.sqrt(np.mean(jerk_norm ** 2, axis=1)))
    spec[:, 7] = np.log1p(8.0 * np.sqrt(np.mean(vert_proj ** 2, axis=1)))
    spec[:, 8] = np.log1p(8.0 * np.sqrt(np.mean(horiz_norm ** 2, axis=1)))
    spec[:, 9] = np.log1p(10.0 * tilt_change)
    spec[:, 10] = np.log1p(20.0 * p_low)
    spec[:, 11] = np.log1p(20.0 * p_mid)
    spec[:, 12] = np.log1p(20.0 * p_high)
    spec[:, 13] = dom_freq
    spec[:, 14] = spec_ent
    spec[:, 22] = 1.0  # has_acc

    if has_gyro:
        g_win = gyr25[gather]
        g_mean = (g_win * m_win[:, :, None]).sum(axis=1, keepdims=True) / w_denom
        g_win = np.where(m_win[:, :, None], g_win, g_mean)
        gnorm = np.linalg.norm(g_win, axis=2)  # [N, 125] in rad/s
        dg = np.linalg.norm(np.diff(g_win, axis=1) * 25.0, axis=2)
        gq25, gq75, gq90 = np.quantile(gnorm, [0.25, 0.75, 0.90], axis=1)

        g_zero = gnorm - gnorm.mean(axis=1, keepdims=True)
        g_fft = (np.abs(np.fft.rfft(g_zero, axis=1)) ** 2) / 125.0
        gp_low = g_fft[:, b_low].sum(axis=1)
        gp_mid = g_fft[:, (freqs >= 2.0) & (freqs <= 6.0)].sum(axis=1)
        g_dom = freqs[b_gait][np.argmax(g_fft[:, b_gait], axis=1)] / 6.0

        spec[:, 15] = np.log1p(1.5 * np.sqrt(np.mean(gnorm ** 2, axis=1)))
        spec[:, 16] = np.log1p(1.5 * gq90)
        spec[:, 17] = np.log1p(1.5 * (gq75 - gq25))
        spec[:, 18] = np.log1p(0.15 * np.sqrt(np.mean(dg ** 2, axis=1)))
        spec[:, 19] = np.log1p(2.0 * gp_low)
        spec[:, 20] = np.log1p(2.0 * gp_mid)
        spec[:, 21] = g_dom
        spec[:, 23] = 1.0  # has_gyro
    else:
        gnorm = np.zeros_like(enmo)

    # Downsample 125 samples (25 Hz) -> 50 samples (10 Hz) via anti-aliased linear interpolation for 1D ConvStem
    x25 = np.linspace(0.0, 1.0, 125, dtype=np.float32)
    x10 = np.linspace(0.0, 1.0, 50, dtype=np.float32)
    raw4_25 = np.stack([
        np.log1p(8.0 * enmo),
        np.log1p(8.0 * dyn_norm),
        np.sign(vert_proj) * np.log1p(8.0 * np.abs(vert_proj)),
        np.log1p(1.5 * gnorm),
    ], axis=2)  # [N, 125, 4]

    # Fast matrix interpolation [50, 125] @ [N, 125, 4]
    idx_hi = np.clip(np.searchsorted(x25, x10, side="right"), 1, 124)
    idx_lo = idx_hi - 1
    alpha = ((x10 - x25[idx_lo]) / (x25[idx_hi] - x25[idx_lo]))[None, :, None]
    wave10 = (1.0 - alpha) * raw4_25[:, idx_lo, :] + alpha * raw4_25[:, idx_hi, :]

    return active_mask, spec.astype(np.float16), wave10.astype(np.float16)
