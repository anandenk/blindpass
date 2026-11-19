#!/usr/bin/env python3
"""
Spacecraft Attitude Spin & Tumbling Dynamics Extractor (`spin_dynamics.py`).
Extracts mechanical rotation/tumbling rates (RPM / deg/s) from uneven or continuous RF pass
envelopes and carrier-frequency residuals using Lomb-Scargle periodograms (`scipy.signal.lombscargle`)
gated by a 500x block-permutation False Alarm Probability (`p_fap < 0.01`) test.

Physical Basis:
  A spinning or tumbling spacecraft with a linearly polarized whip/turnstile or patch antenna
  modulates received carrier power at `f_spin` (patch/asymmetric pattern) and `2 * f_spin`
  (dipole polarization nulls + Faraday rotation), and induces micro-Doppler `(omega x r_ant) . rho_hat`.
  Because packetized CubeSats transmit discrete bursts (uneven temporal sampling), standard FFTs
  fail whereas normalized Lomb-Scargle periodograms recover spin periods cleanly across gaps.
"""
import math
import numpy as np
from scipy import signal


def analyze_spin_modulation(
    t_samples,
    power_db_samples,
    min_period_sec=0.5,
    max_period_sec=120.0,
    n_freqs=2000,
    n_perm=500,
    seed=2026,
):
    """
    Compute normalized Lomb-Scargle periodogram on detrended burst/carrier power (dB) over
    unevenly sampled timestamps `t_samples`, returning rotation rate (Hz, RPM, deg/s) and
    empirical permutation p-value.
    """
    t = np.asarray(t_samples, dtype=np.float64).ravel()
    y_raw = np.asarray(power_db_samples, dtype=np.float64).ravel()
    if len(t) < 12 or (t[-1] - t[0]) < 2.0 * min_period_sec:
        return {"detected": False, "reason": "insufficient_samples_or_span"}

    # Remove slow pass-elevation path-loss parabola (2nd-order polynomial detrend)
    t_centered = t - np.mean(t)
    poly = np.polyfit(t_centered, y_raw, deg=min(2, len(t) - 2))
    y = y_raw - np.polyval(poly, t_centered)
    std_y = float(np.std(y))
    if std_y < 1e-6:
        return {"detected": False, "reason": "flat_envelope"}
    y = y / std_y

    f_min = 1.0 / min(max_period_sec, 0.75 * (t[-1] - t[0]))
    f_max = 1.0 / max(min_period_sec, 2.2 * float(np.median(np.diff(t))))
    if f_max <= f_min:
        return {"detected": False, "reason": "nyquist_window_empty"}

    freqs_hz = np.linspace(f_min, f_max, n_freqs)
    ang_freqs = 2.0 * np.pi * freqs_hz

    pgram = signal.lombscargle(t, y, ang_freqs, normalize=True)
    pk_idx = int(np.argmax(pgram))
    pk_power = float(pgram[pk_idx])
    f_peak_hz = float(freqs_hz[pk_idx])

    # 500x permutation null test preserving exact uneven sampling timestamps `t`
    rng = np.random.default_rng(seed)
    null_maxima = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        y_perm = rng.permutation(y)
        null_maxima[k] = float(np.max(signal.lombscargle(t, y_perm, ang_freqs, normalize=True)))

    exceed = int(np.sum(null_maxima >= pk_power))
    p_val = (exceed + 1.0) / (n_perm + 1.0)

    # Pre-whiten dominant harmonic `f_peak_hz` before testing `f_peak_hz / 2` (prevents dominant 2f
    # variance from depressing 1f normalized Lomb-Scargle power on dipole double-null modulation!)
    A_dom = np.column_stack([np.cos(2.0 * np.pi * f_peak_hz * t), np.sin(2.0 * np.pi * f_peak_hz * t), np.ones_like(t)])
    c_dom, _, _, _ = np.linalg.lstsq(A_dom, y, rcond=None)
    y_prewhitened = y - (A_dom @ c_dom)
    y_pw_std = float(np.std(y_prewhitened))

    half_f = 0.5 * f_peak_hz
    dipole_2f_likely = False
    fundamental_hz = f_peak_hz
    if half_f >= f_min and y_pw_std > 1e-6:
        y_pw_norm = y_prewhitened / y_pw_std
        sub_mask = np.abs(freqs_hz - half_f) <= (0.04 * half_f)
        if np.any(sub_mask):
            pw_sub = np.atleast_1d(signal.lombscargle(t, y_pw_norm, ang_freqs[sub_mask], normalize=True))
            best_sub_i = int(np.argmax(pw_sub))
            # Compare against single-frequency F-test / exponential false-alarm threshold at target f/2 (> 0.28 for N>=20 => p < 0.005!)
            if float(pw_sub[best_sub_i]) > max(0.28, 12.0 / len(t)):
                fundamental_hz = float(freqs_hz[sub_mask][best_sub_i])
                dipole_2f_likely = True

    period_s = 1.0 / fundamental_hz
    rpm = fundamental_hz * 60.0
    deg_per_sec = fundamental_hz * 360.0

    # Peak-to-peak modulation depth in dB (sinusoidal fit amplitude at f_peak_hz)
    A_mat = np.column_stack([np.cos(2.0 * np.pi * f_peak_hz * t), np.sin(2.0 * np.pi * f_peak_hz * t), np.ones_like(t)])
    coef, _, _, _ = np.linalg.lstsq(A_mat, y_raw - np.polyval(poly, t_centered), rcond=None)
    mod_p2p_db = 2.0 * float(math.hypot(coef[0], coef[1]))

    return {
        "detected": bool(p_val < 0.01 and mod_p2p_db >= 1.0),
        "dominant_modulation_freq_hz": round(f_peak_hz, 5),
        "inferred_spin_freq_hz": round(fundamental_hz, 5),
        "dipole_double_null_harmonic": dipole_2f_likely,
        "spin_period_sec": round(period_s, 3),
        "spin_rate_rpm": round(rpm, 3),
        "spin_rate_deg_per_sec": round(deg_per_sec, 2),
        "modulation_depth_p2p_db": round(mod_p2p_db, 2),
        "lomb_scargle_norm_power": round(pk_power, 4),
        "permutation_p_value": round(p_val, 5),
    }
