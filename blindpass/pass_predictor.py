#!/usr/bin/env python3
"""
Autonomous Blind Next-Pass Predictor, Covariance Propagator & RTL-SDR Acquisition Bridge (`pass_predictor.py`).

Closes the autonomous orbital tracking loop:
  Anonymous RF Passes (Day 1)
    -> Blind Perturbed J2+e+drag Orbit Inversion (`astrodynamics.py`)
    -> Forward State & Monte-Carlo/Sigma-Point Uncertainty Propagation (24-72h ahead)
    -> Next-Pass AOS / TCA / LOS + Topocentric (Az, El) Pointing + 3-Sigma Doppler Search Box
    -> Executable RTL-SDR / SoapySDR Wideband Capture Plan (`rtl_sdr` / `rx_sdr`).
"""
import datetime
import math
import numpy as np
from .astrodynamics import (
    C_LIGHT,
    R_EARTH_EQ,
    FLAT_EARTH,
    OMEGA_EARTH,
    station_wgs84_eci,
    propagate_perturbed_leo,
)


def topocentric_az_el_range(r_sat_eci, v_sat_eci, t_arr, lat_deg, lon_deg, alt_m, gmst0_rad=0.0):
    """
    Compute exact WGS84 topocentric Azimuth [0..360 deg CW from North], Elevation [-90..+90 deg],
    Slant Range [km], and Range-Rate [m/s] in the station's local East-North-Up (ENU) frame.
    """
    r_sta, v_sta = station_wgs84_eci(t_arr, lat_deg, lon_deg, alt_m, gmst0_rad=gmst0_rad)
    dr = r_sat_eci - r_sta
    dv = v_sat_eci - v_sta
    rho = np.linalg.norm(dr, axis=-1)
    rho_dot = np.sum((dr / rho[:, None]) * dv, axis=-1)

    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sl, cl = math.sin(lat), math.cos(lat)
    th = gmst0_rad + lon + OMEGA_EARTH * t_arr
    ct, st = np.cos(th), np.sin(th)

    # Local ENU unit vectors in ECI
    e_hat = np.stack([-st, ct, np.zeros_like(t_arr)], axis=-1)
    n_hat = np.stack([-sl * ct, -sl * st, np.full_like(t_arr, cl)], axis=-1)
    u_hat = np.stack([cl * ct, cl * st, np.full_like(t_arr, sl)], axis=-1)

    u_dr = dr / rho[:, None]
    east = np.sum(u_dr * e_hat, axis=-1)
    north = np.sum(u_dr * n_hat, axis=-1)
    up = np.sum(u_dr * u_hat, axis=-1)

    el_deg = np.degrees(np.arcsin(np.clip(up, -1.0, 1.0)))
    az_deg = np.degrees(np.arctan2(east, north)) % 360.0
    return az_deg, el_deg, rho / 1000.0, rho_dot


def predict_upcoming_passes(
    orbit_fit_dict,
    lat_deg,
    lon_deg,
    alt_m=0.0,
    f_tx_hz=437.5e6,
    t_start_sec=0.0,
    horizon_hours=24.0,
    min_max_el_deg=10.0,
    gmst0_rad=0.0,
    epoch_unix=None,
    n_mc_uncertainty=48,
    seed=20261118,
):
    """
    Propagate a blindly recovered `astrodynamics.fit_perturbed_multipass_orbit` solution forward over
    `horizon_hours`, returning every overhead pass (`max_el >= min_max_el_deg`) with:
      - Exact sub-second AOS, TCA (zero-Doppler closest approach), and LOS timestamps
      - Azimuth/Elevation antenna pointing angles
      - Propagated 1-sigma TCA timing uncertainty (sec) & Doppler uncertainty (Hz)
      - 5-second cadence Doppler tuning profile
    """
    h0 = float(orbit_fit_dict["mean_altitude_km"]["value"])
    inc0 = float(orbit_fit_dict["inclination_deg"]["value"])
    raan0 = float(orbit_fit_dict["raan0_deg_mod360"]["value"])
    u0 = float(orbit_fit_dict["u0_deg_mod360"]["value"])
    ex0 = float(orbit_fit_dict.get("ex", {}).get("value", 0.0)) if isinstance(orbit_fit_dict.get("ex"), dict) else float(orbit_fit_dict.get("ex", 0.0))
    ey0 = float(orbit_fit_dict.get("ey", {}).get("value", 0.0)) if isinstance(orbit_fit_dict.get("ey"), dict) else float(orbit_fit_dict.get("ey", 0.0))
    ndot0 = float(orbit_fit_dict.get("ndot_rev_day2", {}).get("value", 0.0)) if isinstance(orbit_fit_dict.get("ndot_rev_day2"), dict) else float(orbit_fit_dict.get("ndot_rev_day2", 0.0))

    sig_h = float(orbit_fit_dict["mean_altitude_km"].get("sigma_1", 0.05))
    sig_inc = float(orbit_fit_dict["inclination_deg"].get("sigma_1", 0.02))
    sig_raan = float(orbit_fit_dict["raan0_deg_mod360"].get("sigma_1", 0.05))
    sig_u0 = float(orbit_fit_dict["u0_deg_mod360"].get("sigma_1", 0.05))

    a0_km = (R_EARTH_EQ / 1000.0) + h0

    # Coarse 10-second scan across horizon_hours
    t_end = t_start_sec + horizon_hours * 3600.0
    n_coarse = int(math.ceil((t_end - t_start_sec) / 10.0)) + 1
    t_coarse = np.linspace(t_start_sec, t_end, n_coarse)
    rs_c, vs_c = propagate_perturbed_leo(t_coarse, a0_km, inc0, raan0, u0, ex=ex0, ey=ey0, ndot_rev_day2=ndot0)
    _, el_c, _, _ = topocentric_az_el_range(rs_c, vs_c, t_coarse, lat_deg, lon_deg, alt_m, gmst0_rad=gmst0_rad)

    vis = np.where(el_c > 0.0)[0]
    if len(vis) == 0:
        return []
    splits = np.where(np.diff(vis) > 3)[0] + 1
    groups = np.split(vis, splits)

    rng = np.random.default_rng(seed)
    mc_deltas = np.column_stack([
        rng.normal(0.0, sig_h, size=n_mc_uncertainty),
        rng.normal(0.0, sig_inc, size=n_mc_uncertainty),
        rng.normal(0.0, sig_raan, size=n_mc_uncertainty),
        rng.normal(0.0, sig_u0, size=n_mc_uncertainty),
    ])

    predicted_passes = []
    for grp in groups:
        if float(np.max(el_c[grp])) < min_max_el_deg:
            continue
        ta = max(t_start_sec, float(t_coarse[grp[0]]) - 15.0)
        tb = min(t_end, float(t_coarse[grp[-1]]) + 15.0)
        # Fine 0.5-second grid across pass
        t_fine = np.arange(ta, tb + 0.5, 0.5)
        rs_f, vs_f = propagate_perturbed_leo(t_fine, a0_km, inc0, raan0, u0, ex=ex0, ey=ey0, ndot_rev_day2=ndot0)
        az_f, el_f, rng_km_f, rdot_f = topocentric_az_el_range(rs_f, vs_f, t_fine, lat_deg, lon_deg, alt_m, gmst0_rad=gmst0_rad)
        abv = np.where(el_f >= 0.0)[0]
        if len(abv) < 4:
            continue

        aos_i, los_i = int(abv[0]), int(abv[-1])
        # TCA = minimum slant range (exact zero-Doppler crossover!)
        tca_rel = int(np.argmin(rng_km_f[abv]))
        tca_i = int(abv[tca_rel])
        doppler_f = -f_tx_hz * (rdot_f / C_LIGHT)

        # Propagate 1-sigma state covariance ensemble to TCA to quantify acquisition search box!
        mc_tca_sec = []
        mc_df_at_nom_tca = []
        t_win_mc = np.linspace(t_fine[tca_i] - 90.0, t_fine[tca_i] + 90.0, 361)
        for dh, di, dO, du in mc_deltas:
            rs_m, vs_m = propagate_perturbed_leo(
                t_win_mc, a0_km + dh, inc0 + di, raan0 + dO, u0 + du, ex=ex0, ey=ey0, ndot_rev_day2=ndot0
            )
            _, _, rk_m, rd_m = topocentric_az_el_range(rs_m, vs_m, t_win_mc, lat_deg, lon_deg, alt_m, gmst0_rad=gmst0_rad)
            mc_tca_sec.append(float(t_win_mc[int(np.argmin(rk_m))]))
            mc_df_at_nom_tca.append(float(-f_tx_hz * (rd_m[180] / C_LIGHT)))

        sig_tca_s = float(np.std(mc_tca_sec))
        sig_df_hz = float(np.std(mc_df_at_nom_tca))

        # 10-second cadence tuning table
        step_idx = abv[::20]
        schedule = [
            {
                "t_sec": round(float(t_fine[idx]), 1),
                "az_deg": round(float(az_f[idx]), 1),
                "el_deg": round(float(el_f[idx]), 1),
                "doppler_hz": round(float(doppler_f[idx]), 1),
                "rx_tune_hz": round(float(f_tx_hz + doppler_f[idx]), 1),
            }
            for idx in step_idx
        ]

        p_rec = {
            "aos_sec": round(float(t_fine[aos_i]), 2),
            "tca_sec": round(float(t_fine[tca_i]), 2),
            "los_sec": round(float(t_fine[los_i]), 2),
            "duration_sec": round(float(t_fine[los_i] - t_fine[aos_i]), 1),
            "max_elevation_deg": round(float(np.max(el_f[abv])), 2),
            "aos_azimuth_deg": round(float(az_f[aos_i]), 1),
            "tca_azimuth_deg": round(float(az_f[tca_i]), 1),
            "los_azimuth_deg": round(float(az_f[los_i]), 1),
            "min_slant_range_km": round(float(rng_km_f[tca_i]), 2),
            "tca_1sigma_uncertainty_sec": round(sig_tca_s, 2),
            "doppler_1sigma_at_tca_hz": round(sig_df_hz, 1),
            "recommended_3sigma_capture_pad_sec": round(max(15.0, 3.0 * sig_tca_s), 1),
            "recommended_3sigma_if_bw_hz": round(max(12000.0, 2.0 * (12000.0 + 3.0 * sig_df_hz)), 0),
            "tuning_schedule_10s": schedule,
        }
        if epoch_unix is not None:
            for k_s in ("aos", "tca", "los"):
                ut = epoch_unix + p_rec[f"{k_s}_sec"]
                p_rec[f"{k_s}_utc"] = datetime.datetime.fromtimestamp(ut, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        predicted_passes.append(p_rec)

    return predicted_passes


def generate_rtlsdr_capture_command(pass_dict, f_tx_hz, sample_rate_hz=1024000, gain_db=42.0, out_sigmf_stem="blindpass_capture"):
    """
    Generate an executable cross-platform `rtl_sdr` wideband IQ capture command with 3-sigma
    pre/post-AOS acquisition margins so an uncataloged spacecraft's next pass is captured automatically.
    """
    pad_s = pass_dict["recommended_3sigma_capture_pad_sec"]
    total_dur_s = int(math.ceil(pass_dict["duration_sec"] + 2.0 * pad_s))
    n_samples = total_dur_s * int(sample_rate_hz)
    # Offset center frequency by +250 kHz to avoid zero-IF DC spike on RTL-SDR R820T2/R860!
    lo_freq_hz = int(round(f_tx_hz - 250000.0))
    cmd = (
        f"rtl_sdr -f {lo_freq_hz} -s {int(sample_rate_hz)} -g {gain_db:.1f} "
        f"-n {n_samples} {out_sigmf_stem}.cu8"
    )
    return {
        "start_offset_sec": round(pass_dict["aos_sec"] - pad_s, 1),
        "capture_duration_sec": total_dur_s,
        "lo_center_freq_hz": lo_freq_hz,
        "dc_spike_offset_hz": +250000,
        "sample_rate_hz": int(sample_rate_hz),
        "rtl_sdr_command": cmd,
    }
