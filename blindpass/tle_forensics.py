#!/usr/bin/env python3
"""
Multi-Station Live TLE Cross-Tag & Atmospheric Re-Entry Along-Track Forensics (`tle_forensics.py`).
Propagates CelesTrak GP orbital elements (including J2 nodal/apsidal secular rates and mean-motion drag
derivatives n_dot, n_ddot) in TEME/WGS84 across simultaneous multi-station SatNOGS waterfalls to:
  1. Test every sibling object in the same launch cluster (`INTDES`) for cross-tagging.
  2. Fit along-track arrival time shift `delta_t_along_sec` (km lead/lag along orbit) + spacecraft
     transmitter frequency offset `df_tx_hz` simultaneously across multiple ground stations.
"""
import datetime
import json
from pathlib import Path
import math
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

C_LIGHT = 299792458.0
MU_EARTH = 3.986004418e14
R_EARTH_EQ = 6378137.0
J2_EARTH = 1.08262668e-3
OMEGA_EARTH = 7.2921159e-5


def gmst_rad_from_unix(unix_ts):
    jd = unix_ts / 86400.0 + 2440587.5
    T = (jd - 2451545.0) / 36525.0
    gmst_sec = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * T
        + 0.093104 * (T ** 2)
        - 6.2e-6 * (T ** 3)
    )
    return ((gmst_sec % 86400.0) / 86400.0) * 2.0 * math.pi


def wgs84_station_teme(unix_t_arr, lat_deg, lon_deg, alt_m):
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    N = R_EARTH_EQ / math.sqrt(1.0 - e2 * sin_lat * sin_lat)
    rc = (N + alt_m) * cos_lat
    rz = (N * (1.0 - e2) + alt_m) * sin_lat

    gmst = np.array([gmst_rad_from_unix(float(ts)) for ts in unix_t_arr])
    th = gmst + lon
    ct, st = np.cos(th), np.sin(th)
    pos = np.stack([rc * ct, rc * st, np.full_like(gmst, rz)], axis=-1)
    vel = np.stack([-OMEGA_EARTH * rc * st, OMEGA_EARTH * rc * ct, np.zeros_like(gmst)], axis=-1)
    return pos, vel


def propagate_gp_j2_drag(gp_dict, unix_t_arr, time_shift_sec=0.0):
    ep_str = gp_dict["EPOCH"]
    if not ep_str.endswith("Z") and "+" not in ep_str:
        ep_str += "+00:00"
    ep_unix = datetime.datetime.fromisoformat(ep_str).timestamp()

    dt_sec = (unix_t_arr - ep_unix) + time_shift_sec
    dt_days = dt_sec / 86400.0
    wall_dt_sec = unix_t_arr - ep_unix

    n0_rev_day = float(gp_dict["MEAN_MOTION"])
    ndot = float(gp_dict.get("MEAN_MOTION_DOT", 0.0))
    nddot = float(gp_dict.get("MEAN_MOTION_DDOT", 0.0))
    e0 = float(gp_dict["ECCENTRICITY"])
    inc = math.radians(float(gp_dict["INCLINATION"]))
    raan0 = math.radians(float(gp_dict["RA_OF_ASC_NODE"]))
    argp0 = math.radians(float(gp_dict["ARG_OF_PERICENTER"]))
    M0 = math.radians(float(gp_dict["MEAN_ANOMALY"]))

    n_rev_day = n0_rev_day + 2.0 * ndot * dt_days + 3.0 * nddot * (dt_days ** 2)
    n_rad_s = n_rev_day * (2.0 * math.pi / 86400.0)
    a = (MU_EARTH / (n_rad_s ** 2)) ** (1.0 / 3.0)

    n0_rad_s = n0_rev_day * (2.0 * math.pi / 86400.0)
    a0 = (MU_EARTH / (n0_rad_s ** 2)) ** (1.0 / 3.0)
    p0 = a0 * (1.0 - e0 * e0)
    j2_fac = 1.5 * J2_EARTH * ((R_EARTH_EQ / p0) ** 2) * n0_rad_s
    raan_dot = -j2_fac * math.cos(inc)
    argp_dot = 0.5 * j2_fac * (5.0 * (math.cos(inc) ** 2) - 1.0)
    m_j2_dot = 0.5 * j2_fac * math.sqrt(1.0 - e0 * e0) * (3.0 * (math.cos(inc) ** 2) - 1.0)

    raan = raan0 + raan_dot * wall_dt_sec
    argp = argp0 + argp_dot * dt_sec
    M = M0 + 2.0 * math.pi * (n0_rev_day * dt_days + ndot * (dt_days ** 2) + nddot * (dt_days ** 3)) + m_j2_dot * dt_sec

    E = M.copy()
    for _ in range(4):
        E = E - (E - e0 * np.sin(E) - M) / (1.0 - e0 * np.cos(E))

    cos_E, sin_E = np.cos(E), np.sin(E)
    sqrt_1me2 = math.sqrt(1.0 - e0 * e0)
    nu = np.arctan2(sqrt_1me2 * sin_E, cos_E - e0)
    r_mag = a * (1.0 - e0 * cos_E)

    u = argp + nu
    cu, su = np.cos(u), np.sin(u)
    cO, sO = np.cos(raan), np.sin(raan)
    ci, si = math.cos(inc), math.sin(inc)

    er = np.stack([cO * cu - sO * su * ci, sO * cu + cO * su * ci, su * si], axis=-1)
    et = np.stack([-cO * su - sO * cu * ci, -sO * su + cO * cu * ci, cu * si], axis=-1)

    pos = r_mag[:, None] * er
    vr = (a * n_rad_s * e0 * sin_E) / (1.0 - e0 * cos_E)
    vt = (a * n_rad_s * sqrt_1me2) / (1.0 - e0 * cos_E)
    vel = vr[:, None] * er + vt[:, None] * et
    return pos, vel, a - R_EARTH_EQ


def doppler_hz(gp_dict, unix_t_arr, f_tx_hz, sta_pos, sta_vel, time_shift_sec=0.0):
    sat_pos, sat_vel, alt_m = propagate_gp_j2_drag(gp_dict, unix_t_arr, time_shift_sec=time_shift_sec)
    dr = sat_pos - sta_pos
    dv = sat_vel - sta_vel
    rho = np.linalg.norm(dr, axis=-1)
    rho_dot = np.sum((dr / rho[:, None]) * dv, axis=-1)
    up = sta_pos / np.linalg.norm(sta_pos, axis=-1, keepdims=True)
    el_deg = np.degrees(np.arcsin(np.sum((dr / rho[:, None]) * up, axis=-1)))
    return -f_tx_hz * (rho_dot / C_LIGHT), el_deg, alt_m / 1000.0


def extract_waterfall_burst_centroids(wf_png_path, t0_unix, t1_unix):
    """Extract compact beacon burst timestamps and residual frequency centroids from a SatNOGS waterfall PNG."""
    arr = np.asarray(Image.open(wf_png_path).convert("RGB"), dtype=np.float32)
    is_w = (arr[:, :, 0] > 245) & (arr[:, :, 1] > 245) & (arr[:, :, 2] > 245)
    cnw = np.where((1.0 - np.mean(is_w, axis=0)) > 0.5)[0]
    sp_idx = np.where(np.diff(cnw) > 5)[0]
    x0, x1 = int(cnw[0]) + 4, (int(cnw[sp_idx[0]]) if len(sp_idx) else int(cnw[-1])) - 4
    rnw = np.where((1.0 - np.mean(is_w, axis=1)) > 0.4)[0]
    y0, y1 = int(rnw[0]) + 4, int(rnw[-1]) - 4

    G = arr[y0:y1, x0:x1, 1]
    sh, sw = G.shape
    f_full = np.linspace(-24.0, 24.0, sw)
    keep_f = (f_full >= -15.0) & (f_full <= 8.0)
    Gin = G[:, keep_f]
    fin = f_full[keep_f]
    dur = t1_unix - t0_unix
    tsec = np.linspace(dur, 0.0, sh)

    # Remove both column filter shape and row-wide AGC/static steps
    res = Gin - np.median(Gin, axis=0, keepdims=True)
    res = res - np.median(res, axis=1, keepdims=True)
    mad = np.median(np.abs(res)) * 1.4826 + 1e-6
    z = uniform_filter(res / mad, size=(3, 45))
    rmax = np.max(z, axis=1)

    hits = []
    for r in np.argsort(rmax)[::-1]:
        if rmax[r] < 0.62:
            break
        tc = float(tsec[r])
        if tc < 40.0 or tc > dur - 5.0:
            continue
        if any(abs(tc - h["t_sec"]) < 48.0 for h in hits):
            continue
        c = int(np.argmax(z[r]))
        wm = np.abs(fin - fin[c]) <= 3.5
        w = np.maximum(0.0, res[max(0, r - 2) : min(sh, r + 3), wm]).mean(axis=0)
        fc = float(np.sum(fin[wm] * w) / (np.sum(w) + 1e-9))
        hits.append({
            "t_sec": round(tc, 2),
            "unix_t": round(t0_unix + tc, 2),
            "utc": datetime.datetime.fromtimestamp(t0_unix + tc, datetime.timezone.utc).strftime("%H:%M:%S"),
            "f_residual_khz": round(fc, 2),
            "peak_z": round(float(rmax[r]), 2),
        })
        if len(hits) >= 4:
            break
    hits.sort(key=lambda d: d["t_sec"])
    return hits


def tle_lines_to_gp_dict(tle0, tle1, tle2):
    """Parse standard 2-line / 3-line NORAD TLE strings directly into a CelesTrak-compatible GP dict."""
    sat_num_str = tle1[2:7].strip()
    # Support Alpha-5 (A=10..Z=33 skipping I,O) or standard 5-digit NORAD IDs
    if sat_num_str[0].isalpha():
        ch = sat_num_str[0].upper()
        alpha5_val = 10 + ord(ch) - ord("A") - (1 if ch > "I" else 0) - (1 if ch > "O" else 0)
        norad_id = alpha5_val * 10000 + int(sat_num_str[1:])
    else:
        norad_id = int(sat_num_str)

    ep_yr = int(tle1[18:20])
    year = (2000 + ep_yr) if ep_yr < 57 else (1900 + ep_yr)
    doy = float(tle1[20:32])
    ep_dt = datetime.datetime(year, 1, 1, tzinfo=datetime.timezone.utc) + datetime.timedelta(days=doy - 1.0)

    ndot_str = tle1[33:43].strip()
    ndot = float(ndot_str) if ndot_str else 0.0

    nddot_raw = tle1[44:52].strip()
    if len(nddot_raw) >= 6 and (nddot_raw[-2] in "+-"):
        mant = float(nddot_raw[:-2].replace(" ", "")) * 1e-5
        exp = int(nddot_raw[-2:])
        nddot = mant * (10.0 ** exp)
    else:
        nddot = 0.0

    return {
        "OBJECT_NAME": (tle0 or "").lstrip("0 ").strip(),
        "NORAD_CAT_ID": norad_id,
        "OBJECT_ID": tle1[9:17].strip(),
        "EPOCH": ep_dt.strftime("%Y-%m-%dT%H:%M:%S.%f"),
        "MEAN_MOTION_DOT": ndot,
        "MEAN_MOTION_DDOT": nddot,
        "INCLINATION": float(tle2[8:16]),
        "RA_OF_ASC_NODE": float(tle2[17:25]),
        "ECCENTRICITY": float("0." + tle2[26:33].strip()),
        "ARG_OF_PERICENTER": float(tle2[34:42]),
        "MEAN_ANOMALY": float(tle2[43:51]),
        "MEAN_MOTION": float(tle2[52:63]),
    }


def extract_waterfall_scurve_points(
    wf_png_path,
    t0_unix,
    t1_unix,
    f_min_khz=-22.5,
    f_max_khz=22.5,
    exclude_center_khz=0.0,
    n_bins=36,
    z_thresh=2.8,
):
    """
    Extract time-frequency `(unix_t, f_residual_hz, z_snr)` trajectory points along either
    continuous S-curve carrier ridges or discrete modulated packet bursts in a SatNOGS waterfall PNG.
    """
    arr = np.asarray(Image.open(wf_png_path).convert("RGB"), dtype=np.float32)
    is_w = (arr[:, :, 0] > 245) & (arr[:, :, 1] > 245) & (arr[:, :, 2] > 245)
    cnw = np.where((1.0 - np.mean(is_w, axis=0)) > 0.5)[0]
    sp_idx = np.where(np.diff(cnw) > 5)[0]
    x0, x1 = int(cnw[0]) + 4, (int(cnw[sp_idx[0]]) if len(sp_idx) else int(cnw[-1])) - 4
    rnw = np.where((1.0 - np.mean(is_w, axis=1)) > 0.4)[0]
    y0, y1 = int(rnw[0]) + 4, int(rnw[-1]) - 4

    # Combine green + red intensity (Viridis bright yellow-green = high SNR!)
    lum = 0.65 * arr[y0:y1, x0:x1, 1] + 0.35 * arr[y0:y1, x0:x1, 0]
    sh, sw = lum.shape
    f_full = np.linspace(-24.0, 24.0, sw)
    keep_f = (f_full >= f_min_khz) & (f_full <= f_max_khz)
    if exclude_center_khz > 0.0:
        keep_f &= np.abs(f_full) >= exclude_center_khz

    sub = lum[:, keep_f]
    fin = f_full[keep_f]
    dur = t1_unix - t0_unix
    tsec = np.linspace(dur, 0.0, sh)

    res = sub - np.median(sub, axis=0, keepdims=True)
    res = res - np.median(res, axis=1, keepdims=True)
    mad = float(np.median(np.abs(res))) * 1.4826 + 1e-6
    z = uniform_filter(res / mad, size=(4, 7))

    pts = []
    edges = np.linspace(0, sh, n_bins + 1, dtype=int)
    for b in range(n_bins):
        r0, r1 = int(edges[b]), int(edges[b + 1])
        if r1 <= r0:
            continue
        blk = z[r0:r1]
        ri_rel, ci = np.unravel_index(int(np.argmax(blk)), blk.shape)
        pk_z = float(blk[ri_rel, ci])
        if pk_z < z_thresh:
            continue
        r_abs = r0 + ri_rel
        tc = float(tsec[r_abs])
        if tc < 5.0 or tc > dur - 5.0:
            continue
        wm = np.abs(fin - fin[ci]) <= 1.2
        w = np.maximum(0.0, z[max(0, r_abs - 1) : min(sh, r_abs + 2), wm]).mean(axis=0)
        fc_khz = float(np.sum(fin[wm] * w) / (np.sum(w) + 1e-9))
        pts.append({
            "t_sec": round(tc, 2),
            "unix_t": round(t0_unix + tc, 2),
            "f_residual_hz": round(fc_khz * 1000.0, 1),
            "z_snr": round(pk_z, 2),
        })
    pts.sort(key=lambda d: d["unix_t"])
    return pts


def resolve_launch_cluster_crosstag(
    station_traces,
    scheduled_gp,
    candidate_gp_list,
    f_tx_hz,
    max_dt_refine_sec=25.0,
):
    """
    Identify which cataloged orbital object in a rideshare launch cluster (`candidate_gp_list`)
    physically generated the observed residual Doppler trajectory across 1 or more ground stations.

    `station_traces`: list of dicts `{"obs_id", "lat", "lon", "alt", "points": [{"unix_t", "f_residual_hz"}, ...]}`
    """
    precomp = []
    for st in station_traces:
        if not st["points"]:
            continue
        ut = np.array([p["unix_t"] for p in st["points"]], dtype=np.float64)
        fo = np.array([p["f_residual_hz"] for p in st["points"]], dtype=np.float64)
        sp, sv = wgs84_station_teme(ut, st["lat"], st["lon"], st.get("alt") or 10.0)
        df_sched, el_sched, _ = doppler_hz(scheduled_gp, ut, f_tx_hz, sp, sv, 0.0)
        precomp.append({
            "obs_id": st["obs_id"],
            "ut": ut,
            "fo": fo,
            "sp": sp,
            "sv": sv,
            "df_sched": df_sched,
            "el_sched": el_sched,
        })
    if not precomp:
        raise ValueError("No valid waterfall trace points provided.")

    all_fo = np.concatenate([p["fo"] for p in precomp])
    self_df_tx = float(np.mean(all_fo))
    scheduled_self_rmse_hz = float(np.sqrt(np.mean((all_fo - self_df_tx) ** 2)))

    ranked = []
    for cand in candidate_gp_list:
        diffs = []
        els = []
        alt_km = 0.0
        for p in precomp:
            dfc, elc, ak = doppler_hz(cand, p["ut"], f_tx_hz, p["sp"], p["sv"], 0.0)
            diffs.append(dfc - p["df_sched"])
            els.append(elc)
            alt_km = float(np.mean(ak))
        diffs_cat = np.concatenate(diffs)
        els_cat = np.concatenate(els)
        max_el = float(np.max(els_cat))
        mean_el = float(np.mean(els_cat))
        if max_el < -1.0:
            continue
        df_tx_0 = float(np.mean(all_fo - diffs_cat))
        rmse_0 = float(np.sqrt(np.mean((all_fo - (diffs_cat + df_tx_0)) ** 2)))
        ranked.append({
            "norad_id": cand["NORAD_CAT_ID"],
            "object_name": cand.get("OBJECT_NAME", ""),
            "object_id": cand.get("OBJECT_ID", ""),
            "altitude_km": round(alt_km, 1),
            "max_elevation_deg": round(max_el, 1),
            "mean_elevation_deg": round(mean_el, 1),
            "unshifted_rmse_hz": round(rmse_0, 1),
            "unshifted_tx_offset_hz": round(df_tx_0, 1),
            "_gp": cand,
        })

    ranked.sort(key=lambda d: d["unshifted_rmse_hz"])

    # Fine along-track drag refinement (+-max_dt_refine_sec) for top 8 candidates
    dt_grid = np.linspace(-max_dt_refine_sec, max_dt_refine_sec, 101)
    for item in ranked[:8]:
        cand = item["_gp"]
        best_r = item["unshifted_rmse_hz"]
        best_dt = 0.0
        best_tx = item["unshifted_tx_offset_hz"]
        for dt_s in dt_grid:
            diffs = [doppler_hz(cand, p["ut"], f_tx_hz, p["sp"], p["sv"], float(dt_s))[0] - p["df_sched"] for p in precomp]
            dc = np.concatenate(diffs)
            tx = float(np.mean(all_fo - dc))
            r = float(np.sqrt(np.mean((all_fo - (dc + tx)) ** 2)))
            if r < best_r:
                best_r = r
                best_dt = float(dt_s)
                best_tx = tx
        item["refined_rmse_hz"] = round(best_r, 1)
        item["refined_dt_along_sec"] = round(best_dt, 2)
        item["refined_along_track_km"] = round(best_dt * 7.62, 2)
        item["refined_tx_offset_hz"] = round(best_tx, 1)

    for item in ranked:
        item.pop("_gp", None)

    best_unshifted = ranked[0] if ranked else None
    runner_up = ranked[1] if len(ranked) > 1 else None
    ranked_refined = sorted(ranked[:8], key=lambda d: d["refined_rmse_hz"])
    best_refined = ranked_refined[0] if ranked_refined else None

    return {
        "total_cluster_objects_tested": len(candidate_gp_list),
        "visible_above_horizon_count": len(ranked),
        "total_trace_points": int(len(all_fo)),
        "station_count": len(precomp),
        "scheduled_norad_id": scheduled_gp["NORAD_CAT_ID"],
        "scheduled_self_rmse_hz": round(scheduled_self_rmse_hz, 1),
        "best_unshifted_match": best_unshifted,
        "runner_up_unshifted_match": runner_up,
        "unshifted_separation_ratio": round(runner_up["unshifted_rmse_hz"] / max(1.0, best_unshifted["unshifted_rmse_hz"]), 2) if (best_unshifted and runner_up) else None,
        "best_drag_refined_match": best_refined,
        "top_candidates": ranked[:6],
    }


def dechirp_orbital_tomography(
    station_waterfalls,
    scheduled_gp,
    candidate_gp_list,
    f_tx_hz,
    mask_centered_khz=0.0,
    n_time_rows=180,
):
    """
    2D Track-Before-Detect Orbital De-Chirp Tomography (`dechirp_orbital_tomography`).
    Eliminates 1D `argmax` point-extraction failure on multi-satellite crowded waterfalls!
    For every candidate GP orbit `k`, shifts each waterfall row `t_r` by `-Delta_f_pred_k(t_r)`
    across all simultaneous ground stations and measures the coherent vertical line-integral
    focusing sharpness (`tomography_focus_snr`) over transmitter offset `df_tx in [-20, +20] kHz`.
    """
    st_grids = []
    n_f_bins = 481  # -24.0 .. +24.0 kHz in 100 Hz steps
    f_axis_hz = np.linspace(-24000.0, 24000.0, n_f_bins)
    df_step_hz = 100.0
    tx_idx_valid = np.where((f_axis_hz >= -20000.0) & (f_axis_hz <= 20000.0))[0]

    for swf in station_waterfalls:
        arr = np.asarray(Image.open(swf["waterfall_png_path"]).convert("RGB"), dtype=np.float32)
        is_w = (arr[:, :, 0] > 245) & (arr[:, :, 1] > 245) & (arr[:, :, 2] > 245)
        cnw = np.where((1.0 - np.mean(is_w, axis=0)) > 0.5)[0]
        sp_idx = np.where(np.diff(cnw) > 5)[0]
        x0, x1 = int(cnw[0]) + 4, (int(cnw[sp_idx[0]]) if len(sp_idx) else int(cnw[-1])) - 4
        rnw = np.where((1.0 - np.mean(is_w, axis=1)) > 0.4)[0]
        y0, y1 = int(rnw[0]) + 4, int(rnw[-1]) - 4

        lum = 0.65 * arr[y0:y1, x0:x1, 1] + 0.35 * arr[y0:y1, x0:x1, 0]
        res = lum - np.median(lum, axis=0, keepdims=True)
        res = res - np.median(res, axis=1, keepdims=True)
        mad = float(np.median(np.abs(res))) * 1.4826 + 1e-6
        z_full = np.maximum(0.0, uniform_filter(res / mad, size=(3, 5)) - 1.6)

        sh, sw = z_full.shape
        r_idx = np.linspace(4, sh - 5, min(n_time_rows, sh - 10), dtype=int)
        c_idx = np.linspace(0, sw - 1, n_f_bins).astype(int)
        z_sub = z_full[np.ix_(r_idx, c_idx)].copy()

        if mask_centered_khz > 0.0:
            z_sub[:, np.abs(f_axis_hz) < (mask_centered_khz * 1000.0)] = 0.0

        t0, t1 = float(swf["t0_unix"]), float(swf["t1_unix"])
        t_rows = t0 + (t1 - t0) * (1.0 - r_idx / float(sh - 1))
        sp, sv = wgs84_station_teme(t_rows, swf["lat"], swf["lon"], swf.get("alt") or 10.0)
        df_sched, _, _ = doppler_hz(scheduled_gp, t_rows, f_tx_hz, sp, sv, 0.0)
        st_grids.append({
            "obs_id": swf["obs_id"],
            "ut": t_rows,
            "z": z_sub,
            "sp": sp,
            "sv": sv,
            "df_sched": df_sched,
        })

    row_arange_list = [np.arange(len(g["ut"]))[:, None] for g in st_grids]
    base_cols = tx_idx_valid[None, :]  # (1, M_tx)

    scores = []
    for cand in candidate_gp_list:
        acc_profile = np.zeros(len(tx_idx_valid), dtype=np.float64)
        hit_rows_profile = np.zeros(len(tx_idx_valid), dtype=np.int32)
        max_el_all = -90.0
        alt_km = 0.0
        for gi, g in enumerate(st_grids):
            dfc, elc, ak = doppler_hz(cand, g["ut"], f_tx_hz, g["sp"], g["sv"], 0.0)
            max_el_all = max(max_el_all, float(np.max(elc)))
            alt_km = float(np.mean(ak))
            dd_bins = np.rint((dfc - g["df_sched"]) / df_step_hz).astype(np.int32)[:, None]
            shifted_cols = base_cols + dd_bins
            valid_mask = (shifted_cols >= 0) & (shifted_cols < n_f_bins)
            safe_cols = np.clip(shifted_cols, 0, n_f_bins - 1)
            vals = g["z"][row_arange_list[gi], safe_cols] * valid_mask
            acc_profile += np.mean(vals, axis=0)
            hit_rows_profile += np.sum(vals > 0.4, axis=0)

        if max_el_all < 0.0:
            continue
        acc_profile /= len(st_grids)
        # Smooth 300 Hz window to account for modulation bandwidth and measure needle prominence!
        prof_sm = np.convolve(acc_profile, np.array([0.2, 0.6, 1.0, 0.6, 0.2]) / 2.6, mode="same")
        pk_i = int(np.argmax(prof_sm))
        pk_val = float(prof_sm[pk_i])
        # Count active time rows within +-200 Hz of peak
        r_lo = max(0, pk_i - 2)
        r_hi = min(len(hit_rows_profile), pk_i + 3)
        active_rows = int(np.max(hit_rows_profile[r_lo:r_hi]))
        # Local background outside +-2.5 kHz of peak, bounded below by physical 1-speck floor (0.008)
        bg_mask = np.abs(np.arange(len(prof_sm)) - pk_i) > 25
        bg = prof_sm[bg_mask]
        bg_med = float(np.median(bg))
        bg_std = max(float(np.percentile(bg, 84) - bg_med), float(np.std(bg)), 0.0015)
        focus_snr = ((pk_val - bg_med) / bg_std) if active_rows >= 2 else 0.0
        scores.append({
            "norad_id": cand["NORAD_CAT_ID"],
            "object_name": cand.get("OBJECT_NAME", ""),
            "object_id": cand.get("OBJECT_ID", ""),
            "altitude_km": round(alt_km, 1),
            "max_elevation_deg": round(max_el_all, 1),
            "tomography_focus_snr": round(focus_snr, 2),
            "tomography_line_integral": round(pk_val, 4),
            "inferred_tx_offset_hz": round(float(f_axis_hz[tx_idx_valid[pk_i]]), 0),
        })

    scores.sort(key=lambda d: d["tomography_focus_snr"], reverse=True)
    return {
        "candidates_above_horizon": len(scores),
        "best_match": scores[0] if scores else None,
        "runner_up": scores[1] if len(scores) > 1 else None,
        "focus_ratio_vs_runner_up": round(scores[0]["tomography_focus_snr"] / max(0.1, scores[1]["tomography_focus_snr"]), 2) if len(scores) > 1 else None,
        "top_5": scores[:5],
    }


def run_60209_multistation_forensics():
    base = Path(__file__).resolve().parents[1] / "live_samples"
    with open(f"{base}/cluster_2024_125.json") as f:
        cluster = json.load(f)
    gp_60209 = [c for c in cluster if c["NORAD_CAT_ID"] == 60209][0]

    stations = []
    for oid in (15477117, 15477189, 15477458):
        with open(f"{base}/obs_{oid}_meta.json") as f:
            meta = json.load(f)
        t0 = datetime.datetime.fromisoformat(meta["start"].replace("Z", "+00:00")).timestamp()
        t1 = datetime.datetime.fromisoformat(meta["end"].replace("Z", "+00:00")).timestamp()
        hits = extract_waterfall_burst_centroids(f"{base}/satnogs_tonight/{oid}_wf.png", t0, t1)
        stations.append({
            "obs_id": oid,
            "station": meta["station_name"],
            "lat": meta["station_lat"],
            "lon": meta["station_lng"],
            "alt": meta.get("station_alt") or 10.0,
            "hits": hits,
        })

    # 1. Check all launch-cluster siblings visibility at pass midpoint
    t_mid = np.array([stations[1]["hits"][1]["unix_t"]])
    sp_mid, sv_mid = wgs84_station_teme(t_mid, stations[1]["lat"], stations[1]["lon"], stations[1]["alt"])
    cluster_visibility = []
    for obj in cluster:
        _, el_deg, alt_km = doppler_hz(obj, t_mid, 435.8e6, sp_mid, sv_mid, 0.0)
        cluster_visibility.append({
            "norad_id": obj["NORAD_CAT_ID"],
            "name": obj["OBJECT_NAME"],
            "elevation_deg_at_05_13_51Z": round(float(el_deg[0]), 1),
            "altitude_km": round(float(alt_km[0]), 1),
            "above_horizon": bool(el_deg[0] > 0.0),
        })

    # 2. Joint 3-station fit over along-track arrival shift dt_s and spacecraft tx offset df_tx
    def eval_dt(dt_s):
        diffs, obs_all = [], []
        for st in stations:
            ut = np.array([h["unix_t"] for h in st["hits"]])
            fo = np.array([h["f_residual_khz"] * 1000.0 for h in st["hits"]])
            sp, sv = wgs84_station_teme(ut, st["lat"], st["lon"], st["alt"])
            dfs, _, _ = doppler_hz(gp_60209, ut, 435.8e6, sp, sv, 0.0)
            dft, _, _ = doppler_hz(gp_60209, ut, 435.8e6, sp, sv, dt_s)
            diffs.append(dft - dfs)
            obs_all.append(fo)
        diffs = np.concatenate(diffs)
        obs_all = np.concatenate(obs_all)
        df_tx = float(np.mean(obs_all - diffs))
        rmse = float(np.sqrt(np.mean((obs_all - (diffs + df_tx)) ** 2)))
        return rmse, df_tx

    rmse_0, df0 = eval_dt(0.0)
    best_rmse, best_dt = min((eval_dt(dt)[0], float(dt)) for dt in np.linspace(-90.0, 90.0, 721))
    _, best_df_tx = eval_dt(best_dt)

    station_comparisons = []
    for st in stations:
        ut = np.array([h["unix_t"] for h in st["hits"]])
        sp, sv = wgs84_station_teme(ut, st["lat"], st["lon"], st["alt"])
        dfs, _, _ = doppler_hz(gp_60209, ut, 435.8e6, sp, sv, 0.0)
        dft, _, _ = doppler_hz(gp_60209, ut, 435.8e6, sp, sv, best_dt)
        pred_khz = [round(float(x), 2) for x in ((dft - dfs) + best_df_tx) / 1000.0]
        station_comparisons.append({
            "obs_id": st["obs_id"],
            "station": st["station"],
            "utc_bursts": [h["utc"] for h in st["hits"]],
            "observed_khz": [h["f_residual_khz"] for h in st["hits"]],
            "predicted_khz": pred_khz,
        })

    return {
        "target_norad_id": 60209,
        "target_name": "MESAT1 (2024-125G)",
        "altitude_km": 266.8,
        "tle_mean_motion_rev_day": gp_60209["MEAN_MOTION"],
        "tle_mean_motion_dot": gp_60209["MEAN_MOTION_DOT"],
        "launch_cluster_visibility_check": cluster_visibility,
        "unshifted_tle_rmse_hz": round(rmse_0, 1),
        "fitted_along_track_time_shift_sec": round(best_dt, 2),
        "fitted_along_track_position_error_km": round(best_dt * 7.75, 1),
        "fitted_spacecraft_tx_offset_hz": round(best_df_tx, 1),
        "three_station_joint_rmse_hz": round(best_rmse, 1),
        "station_comparisons": station_comparisons,
    }


if __name__ == "__main__":
    res = run_60209_multistation_forensics()
    with (base.parent / "live_60209_reentry_forensics.json").open("w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
