#!/usr/bin/env python3
"""
Perturbed LEO Orbit Determination Engine (`astrodynamics.py`).
Upgrades `orbit_inversion.py`'s idealized circular spherical-Earth model to full
WGS84 + Secular & First-Order Short-Periodic Osculating J2 + Non-Singular Eccentricity
(ex = e*cos(argp), ey = e*sin(argp)) + Ballistic Drag (ndot_rev_day2).

Why this matters physically:
  Over 12 hours (~7.5 revolutions in LEO), Earth's J2 oblateness shifts nodal period by ~50 seconds
  (~380 km along-track!), precesses RAAN by ~0.5-3.5 deg, and introduces ~1.2 km short-periodic radial
  oscillations (dr ~ J2 * R_E^2 / a * cos(2u)) that bias spherical-Earth Doppler fits by kilometers.
"""
import math
import numpy as np
from scipy.optimize import least_squares

C_LIGHT = 299792458.0
MU_EARTH = 3.986004418e14
R_EARTH_EQ = 6378137.0
FLAT_EARTH = 1.0 / 298.257223563
J2_EARTH = 1.08262668e-3
OMEGA_EARTH = 7.2921159e-5


def station_wgs84_eci(t_arr, lat_deg, lon_deg, alt_m, gmst0_rad=0.0):
    """Exact WGS84 oblate ellipsoid ground-station ECI position & velocity."""
    e2 = FLAT_EARTH * (2.0 - FLAT_EARTH)
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sl, cl = math.sin(lat), math.cos(lat)
    N = R_EARTH_EQ / math.sqrt(1.0 - e2 * sl * sl)
    rc = (N + alt_m) * cl
    rz = (N * (1.0 - e2) + alt_m) * sl

    th = gmst0_rad + lon + OMEGA_EARTH * t_arr
    ct, st = np.cos(th), np.sin(th)
    pos = np.stack([rc * ct, rc * st, np.full_like(t_arr, rz)], axis=-1)
    vel = np.stack([-OMEGA_EARTH * rc * st, OMEGA_EARTH * rc * ct, np.zeros_like(t_arr)], axis=-1)
    return pos, vel


def propagate_perturbed_leo(
    t_arr,
    a_mean_km,
    inc_deg,
    raan0_deg,
    u0_deg,
    ex=0.0,
    ey=0.0,
    ndot_rev_day2=0.0,
):
    """
    Propagate mean orbital elements `(a_mean_km, inc_deg, raan0_deg, u0_deg, ex, ey, ndot_rev_day2)`
    with secular J2 nodal/apsidal/mean-anomaly rates + ballistic drag + first-order Brouwer-Kozai
    short-periodic J2 osculating position & velocity corrections.
    Non-singular at e = 0 because eccentricity enters via `(ex = e cos w, ey = e sin w)` and mean
    argument of latitude `u = w + M`.
    """
    a0 = a_mean_km * 1000.0
    n0 = math.sqrt(MU_EARTH / (a0 ** 3))  # unperturbed Keplerian mean motion (rad/s)

    inc = math.radians(inc_deg)
    ci = math.cos(inc)
    si = math.sin(inc)
    ci2 = ci * ci
    si2 = si * si

    e2 = min(0.25, ex * ex + ey * ey)
    e = math.sqrt(e2)
    p0 = a0 * (1.0 - e2)
    j2_k = 1.5 * J2_EARTH * ((R_EARTH_EQ / p0) ** 2)

    # Secular J2 rates (rad/s)
    raan_dot = -j2_k * n0 * ci
    argp_dot = 0.5 * j2_k * n0 * (5.0 * ci2 - 1.0)
    m_dot_j2 = n0 * (1.0 + 0.5 * j2_k * math.sqrt(1.0 - e2) * (3.0 * ci2 - 1.0))

    # Drag acceleration in mean motion: M_drag = 2*pi * ndot_rev_day2 * (t / 86400)^2
    alpha_drag = 2.0 * math.pi * ndot_rev_day2 / (86400.0 ** 2)  # rad/s^2 in mean latitude
    n_eff = (m_dot_j2 + argp_dot) + 2.0 * alpha_drag * t_arr
    # Semi-major axis shrink from drag: da/a = -2/3 * dn/n
    a_t = a0 * ((m_dot_j2 + argp_dot) / np.maximum(n_eff, 1e-9)) ** (2.0 / 3.0)

    raan = math.radians(raan0_deg) + raan_dot * t_arr
    # Mean argument of latitude u_m(t) = u0 + (m_dot_j2 + argp_dot)*t + alpha_drag*t^2
    u_m = math.radians(u0_deg) + (m_dot_j2 + argp_dot) * t_arr + alpha_drag * (t_arr ** 2)

    # Rotate eccentricity vector (ex, ey) by secular perigee precession argp_dot * t
    dw = argp_dot * t_arr
    cdw, sdw = np.cos(dw), np.sin(dw)
    ex_t = ex * cdw - ey * sdw
    ey_t = ex * sdw + ey * cdw

    # Non-singular Kepler equation in argument of latitude: F = E + w, F - ex*sin(F) + ey*cos(F) = u_m
    F = u_m.copy()
    for _ in range(4):
        sF, cF = np.sin(F), np.cos(F)
        f_val = F - ex_t * sF + ey_t * cF - u_m
        fp_val = 1.0 - ex_t * cF - ey_t * sF
        F = F - f_val / fp_val

    sF, cF = np.sin(F), np.cos(F)
    beta = 1.0 / (1.0 + math.sqrt(1.0 - e2))
    r_kepl = a_t * (1.0 - ex_t * cF - ey_t * sF)

    # True argument of latitude u_k = w + nu (non-singular)
    sin_uk = ((1.0 - beta * (ex_t ** 2)) * sF + beta * ex_t * ey_t * cF - ey_t) * (a_t / r_kepl)
    cos_uk = ((1.0 - beta * (ey_t ** 2)) * cF + beta * ex_t * ey_t * sF - ex_t) * (a_t / r_kepl)
    u_kepl = np.arctan2(sin_uk, cos_uk)

    # First-order Kozai / Brouwer short-periodic J2 osculating corrections (crucial for sub-100m Doppler!)
    # dr_sp = -(J2 * R_E^2 / (4 * a)) * [ (3*cos^2(i) - 1) - sin^2(i) * cos(2*u) ] (circular/low-e leading order)
    sp_scale = 0.25 * J2_EARTH * (R_EARTH_EQ ** 2) / a_t
    cos_2u = np.cos(2.0 * u_kepl)
    sin_2u = np.sin(2.0 * u_kepl)

    dr_sp = sp_scale * (si2 * cos_2u)
    du_sp = -0.25 * J2_EARTH * ((R_EARTH_EQ / a_t) ** 2) * (0.5 * (7.0 * ci2 - 1.0) * sin_2u)
    di_sp = 0.375 * J2_EARTH * ((R_EARTH_EQ / a_t) ** 2) * si * ci * cos_2u
    dO_sp = 0.375 * J2_EARTH * ((R_EARTH_EQ / a_t) ** 2) * ci * sin_2u

    r_osc = r_kepl + dr_sp
    u_osc = u_kepl + du_sp
    i_osc = inc + di_sp
    O_osc = raan + dO_sp

    # Radial & transverse velocities including short-periodic derivatives!
    n_inst = np.sqrt(MU_EARTH / (a_t ** 3))
    vr_kepl = (a_t * n_inst / r_kepl) * a_t * (ex_t * sF - ey_t * cF)
    vt_kepl = (a_t * n_inst / r_kepl) * a_t * math.sqrt(1.0 - e2)

    dvr_sp = -2.0 * n_inst * sp_scale * si2 * sin_2u
    dvt_sp = n_inst * sp_scale * si2 * cos_2u  # from r*du_dot + dr*u_dot

    vr = vr_kepl + dvr_sp
    vt = vt_kepl + dvt_sp

    cu, su = np.cos(u_osc), np.sin(u_osc)
    cO, sO = np.cos(O_osc), np.sin(O_osc)
    ci_o, si_o = np.cos(i_osc), np.sin(i_osc)

    er = np.stack([cO * cu - sO * su * ci_o, sO * cu + cO * su * ci_o, su * si_o], axis=-1)
    et = np.stack([-cO * su - sO * cu * ci_o, -sO * su + cO * cu * ci_o, cu * si_o], axis=-1)

    pos = r_osc[:, None] * er
    vel = vr[:, None] * er + vt[:, None] * et
    return pos, vel


def fit_perturbed_multipass_orbit(
    passes,
    f_nom_hz,
    fit_eccentricity=True,
    fit_drag=False,
    prior_sigma_e=None,
    prior_sigma_ndot=None,
    obs_sigma_hz=35.0,
    n_starts=24,
    seed=2026,
):
    """
    Fit perturbed J2 (+ optional eccentricity ex, ey and drag ndot) LEO state across K passes
    from 1 or more WGS84 ground stations, with optional Bayesian MAP / Tikhonov physical priors
    (`prior_sigma_e`, `prior_sigma_ndot`) that prevent short-arc (<12h) overfitting on noisy waterfalls.
    Each pass dict in `passes`:
      {"t": np.ndarray, "df_obs": np.ndarray, "lat_deg": float, "lon_deg": float, "alt_m": float}
    """
    K = len(passes)
    sta_cache = [station_wgs84_eci(p["t"], p["lat_deg"], p["lon_deg"], p["alt_m"]) for p in passes]
    t_refs = [float(np.mean(p["t"])) for p in passes]

    # Parameter layout: [h_mean_km, inc_deg, raan0_deg, u0_deg, (ex, ey)?, (ndot)?, df0_0, drift_0, ...]
    n_orb = 4 + (2 if fit_eccentricity else 0) + (1 if fit_drag else 0)

    def unpack_orb(x):
        h_km, inc_d, raan_d, u0_d = x[0], x[1], x[2], x[3]
        idx = 4
        ex, ey = 0.0, 0.0
        if fit_eccentricity:
            ex, ey = x[idx], x[idx + 1]
            idx += 2
        ndot = 0.0
        if fit_drag:
            ndot = x[idx]
            idx += 1
        return (R_EARTH_EQ / 1000.0) + h_km, inc_d, raan_d, u0_d, ex, ey, ndot

    def data_residuals(x):
        a_km, inc_d, raan_d, u0_d, ex, ey, ndot = unpack_orb(x)
        out = []
        for k, p in enumerate(passes):
            t_arr = p["t"]
            r_sta, v_sta = sta_cache[k]
            r_sat, v_sat = propagate_perturbed_leo(t_arr, a_km, inc_d, raan_d, u0_d, ex=ex, ey=ey, ndot_rev_day2=ndot)
            dr = r_sat - r_sta
            dv = v_sat - v_sta
            rho = np.linalg.norm(dr, axis=-1)
            rho_dot = np.sum((dr / rho[:, None]) * dv, axis=-1)
            df0_k = x[n_orb + 2 * k]
            dr_k = x[n_orb + 2 * k + 1]
            df_pred = -f_nom_hz * (rho_dot / C_LIGHT) + df0_k + dr_k * (t_arr - t_refs[k])
            out.append(df_pred - p["df_obs"])
        return np.concatenate(out)

    def residuals(x):
        r_d = data_residuals(x)
        priors = []
        _, _, _, _, ex, ey, ndot = unpack_orb(x)
        if fit_eccentricity and prior_sigma_e is not None and prior_sigma_e > 0:
            w_e = float(obs_sigma_hz) / float(prior_sigma_e)
            priors.extend([ex * w_e, ey * w_e])
        if fit_drag and prior_sigma_ndot is not None and prior_sigma_ndot > 0:
            w_n = float(obs_sigma_hz) / float(prior_sigma_ndot)
            priors.append(ndot * w_n)
        if priors:
            return np.concatenate([r_d, np.array(priors, dtype=np.float64)])
        return r_d

    rng = np.random.default_rng(seed)
    lo = [220.0, 5.0, -360.0, -360.0]
    hi = [1600.0, 175.0, 360.0, 360.0]
    x_scale = [100.0, 10.0, 20.0, 20.0]
    if fit_eccentricity:
        lo.extend([-0.08, -0.08])
        hi.extend([+0.08, +0.08])
        x_scale.extend([1e-3, 1e-3])
    if fit_drag:
        lo.append(-0.02)
        hi.append(+0.05)
        x_scale.append(1e-4)
    for _ in range(K):
        lo.extend([-25000.0, -10.0])
        hi.extend([+25000.0, +10.0])
        x_scale.extend([1000.0, 0.1])

    best_sol = None
    best_cost = 1e30
    for _ in range(n_starts):
        x0 = [
            rng.uniform(350.0, 900.0),
            rng.uniform(30.0, 115.0),
            rng.uniform(-180.0, 180.0),
            rng.uniform(-180.0, 180.0),
        ]
        if fit_eccentricity:
            x0.extend([0.0, 0.0])
        if fit_drag:
            x0.append(0.0)
        for p in passes:
            x0.extend([float(np.median(p["df_obs"])), 0.0])

        sol = least_squares(
            residuals,
            x0=x0,
            jac="3-point",
            bounds=(lo, hi),
            x_scale=x_scale,
            ftol=1e-11,
            xtol=1e-11,
            gtol=1e-11,
            max_nfev=350,
        )
        if sol.cost < best_cost:
            best_cost = sol.cost
            best_sol = sol

    r_data = data_residuals(best_sol.x)
    r_fin = residuals(best_sol.x)
    dof = max(1, len(r_fin) - len(best_sol.x))
    s2 = float(np.sum(r_fin ** 2) / dof)
    _, S_vals, Vt = np.linalg.svd(best_sol.jac, full_matrices=False)
    cov = s2 * (Vt.T @ np.diag(1.0 / np.maximum(S_vals ** 2, 1e-24)) @ Vt)
    sig = np.sqrt(np.diag(cov))

    res_dict = {
        "rmse_hz": round(float(np.sqrt(np.mean(r_data ** 2))), 4),
        "mean_altitude_km": {"value": round(float(best_sol.x[0]), 4), "sigma_1": round(float(sig[0]), 4)},
        "inclination_deg": {"value": round(float(best_sol.x[1]), 4), "sigma_1": round(float(sig[1]), 4)},
        "raan0_deg_mod360": {"value": round(float(best_sol.x[2] % 360.0), 4), "sigma_1": round(float(sig[2]), 4)},
        "u0_deg_mod360": {"value": round(float(best_sol.x[3] % 360.0), 4), "sigma_1": round(float(sig[3]), 4)},
    }
    idx = 4
    if fit_eccentricity:
        ex_v, ey_v = float(best_sol.x[idx]), float(best_sol.x[idx + 1])
        res_dict["ex"] = {"value": round(ex_v, 6), "sigma_1": round(float(sig[idx]), 6)}
        res_dict["ey"] = {"value": round(ey_v, 6), "sigma_1": round(float(sig[idx + 1]), 6)}
        res_dict["eccentricity"] = round(math.hypot(ex_v, ey_v), 6)
        idx += 2
    if fit_drag:
        res_dict["ndot_rev_day2"] = {"value": round(float(best_sol.x[idx]), 6), "sigma_1": round(float(sig[idx]), 6)}
    return res_dict


def propagate_leo_with_impulse(
    t_arr,
    a_mean_km,
    inc_deg,
    raan0_deg,
    u0_deg,
    ex=0.0,
    ey=0.0,
    t_burn_sec=0.0,
    dv_intrack_m_s=0.0,
):
    """
    Propagate a perturbed J2+eccentricity LEO spacecraft undergoing an impulsive in-track thruster burn
    `dv_intrack_m_s` [m/s] at epoch `t_burn_sec`.
    By Gauss's variational equations for near-circular LEO:
      - Semi-major axis jump: `da_m = (2 * a0 / v0) * dv_intrack_m_s`
      - Eccentricity vector jump at burn latitude `u_b`: `dex = (2 / v0) * dv * cos(u_b)`, `dey = (2 / v0) * dv * sin(u_b)`
      - Continuous argument of latitude `u(t_burn^+ ) == u(t_burn^- )`, followed by post-burn mean motion `n_post`!
    """
    t_arr = np.asarray(t_arr, dtype=np.float64)
    if abs(dv_intrack_m_s) < 1e-9:
        return propagate_perturbed_leo(t_arr, a_mean_km, inc_deg, raan0_deg, u0_deg, ex=ex, ey=ey)

    pos = np.empty((len(t_arr), 3), dtype=np.float64)
    vel = np.empty((len(t_arr), 3), dtype=np.float64)
    pre_m = t_arr <= t_burn_sec
    if np.any(pre_m):
        pos[pre_m], vel[pre_m] = propagate_perturbed_leo(
            t_arr[pre_m], a_mean_km, inc_deg, raan0_deg, u0_deg, ex=ex, ey=ey
        )

    post_m = ~pre_m
    if np.any(post_m):
        a0 = a_mean_km * 1000.0
        n0 = math.sqrt(MU_EARTH / (a0 ** 3))
        v0 = math.sqrt(MU_EARTH / a0)
        inc = math.radians(inc_deg)
        ci2 = math.cos(inc) ** 2
        e2 = min(0.25, ex * ex + ey * ey)
        p0 = a0 * (1.0 - e2)
        j2_k = 1.5 * J2_EARTH * ((R_EARTH_EQ / p0) ** 2)
        raan_dot = -j2_k * n0 * math.cos(inc)
        argp_dot = 0.5 * j2_k * n0 * (5.0 * ci2 - 1.0)
        m_dot_j2 = n0 * (1.0 + 0.5 * j2_k * math.sqrt(1.0 - e2) * (3.0 * ci2 - 1.0))

        # State right at t_burn_sec
        raan_b_deg = (raan0_deg + math.degrees(raan_dot * t_burn_sec)) % 360.0
        u_b_rad = math.radians(u0_deg) + (m_dot_j2 + argp_dot) * t_burn_sec
        u_b_deg = math.degrees(u_b_rad) % 360.0
        dw_b = argp_dot * t_burn_sec
        ex_b = ex * math.cos(dw_b) - ey * math.sin(dw_b)
        ey_b = ex * math.sin(dw_b) + ey * math.cos(dw_b)

        # Gauss variational equations for tangential impulse dv_intrack_m_s at u_b_rad
        da_km = (2.0 * a0 / v0) * dv_intrack_m_s / 1000.0
        dex = (2.0 / v0) * dv_intrack_m_s * math.cos(u_b_rad)
        dey = (2.0 / v0) * dv_intrack_m_s * math.sin(u_b_rad)
        # Compensate mean anomaly for eccentricity jump so true latitude u(t_burn^+) is C^0 continuous:
        # u_true ~ u_m + 2*(ex*sin(u_m) - ey*cos(u_m)) => du_m = -2*(dex*sin(u_b) - dey*cos(u_b)) = 0 for tangential burn!
        dt_post = t_arr[post_m] - t_burn_sec
        pos[post_m], vel[post_m] = propagate_perturbed_leo(
            dt_post,
            a_mean_km + da_km,
            inc_deg,
            raan_b_deg,
            u_b_deg,
            ex=ex_b + dex,
            ey=ey_b + dey,
        )
        # Rotate ECI frame for Earth's GMST advance? Note: propagate_perturbed_leo works in inertial ECI directly!
    return pos, vel


def detect_propulsive_maneuver_glrt(
    passes,
    f_nom_hz,
    obs_sigma_hz=3.5,
    candidate_burn_times_sec=None,
    glrt_threshold=28.0,
    n_starts_h0=16,
):
    """
    Generalized Likelihood Ratio Test (`GLRT`) for Autonomous In-Orbit Thruster Maneuver Detection.
    Compares:
      - H0 (Ballistic J2+e coast across all passes, `dv_T = 0`) vs.
      - H1 (Impulsive in-track burn `dv_T != 0` at unknown epoch `t_burn_sec` between first and last pass).
    Returns GLRT statistic `delta_chi2`, detected flag (`delta_chi2 >= glrt_threshold`), estimated
    `dv_intrack_m_s` (with 1-sigma precision), semi-major axis change `da_meters`, and `t_burn_sec`.
    """
    K = len(passes)
    if K < 3:
        raise ValueError("Maneuver detection requires >= 3 passes spanning pre- and post-burn arcs")

    sta_cache = [station_wgs84_eci(p["t"], p["lat_deg"], p["lon_deg"], p["alt_m"]) for p in passes]
    t_refs = [float(np.mean(p["t"])) for p in passes]

    # 1. Fit pre-burn passes (first 2 passes) to obtain a rock-solid ballistic seed, then fit H0 on all K passes!
    h0_fit = fit_perturbed_multipass_orbit(passes, f_nom_hz, fit_eccentricity=True, fit_drag=False, n_starts=n_starts_h0)
    pre_seed = fit_perturbed_multipass_orbit(passes[:2], f_nom_hz, fit_eccentricity=True, fit_drag=False, n_starts=n_starts_h0)

    def build_x0_from_fit(fd):
        vec = [
            fd["mean_altitude_km"]["value"],
            fd["inclination_deg"]["value"],
            fd["raan0_deg_mod360"]["value"],
            fd["u0_deg_mod360"]["value"],
            fd["ex"]["value"],
            fd["ey"]["value"],
        ]
        for p in passes:
            vec.extend([float(np.median(p["df_obs"])), 0.0])
        return vec

    def res_maneuver(x, t_b):
        h_km, inc_d, raan_d, u0_d, ex, ey, dv_m_s = x[0], x[1], x[2], x[3], x[4], x[5], x[6]
        a_km = (R_EARTH_EQ / 1000.0) + h_km
        out = []
        for k, p in enumerate(passes):
            t_arr = p["t"]
            r_sta, v_sta = sta_cache[k]
            r_sat, v_sat = propagate_leo_with_impulse(
                t_arr, a_km, inc_d, raan_d, u0_d, ex=ex, ey=ey, t_burn_sec=t_b, dv_intrack_m_s=dv_m_s
            )
            dr = r_sat - r_sta
            dv = v_sat - v_sta
            rho = np.linalg.norm(dr, axis=-1)
            rho_dot = np.sum((dr / rho[:, None]) * dv, axis=-1)
            df0_k = x[7 + 2 * k]
            dr_k = x[7 + 2 * k + 1]
            df_pred = -f_nom_hz * (rho_dot / C_LIGHT) + df0_k + dr_k * (t_arr - t_refs[k])
            out.append(df_pred - p["df_obs"])
        return np.concatenate(out)

    # Evaluate exact H0 chi-square from both seeds (dv=0 fixed)
    lo_h0 = [220.0, 5.0, -720.0, -720.0, -0.08, -0.08] + [-25000.0, -10.0] * K
    hi_h0 = [1600.0, 175.0, 720.0, 720.0, 0.08, 0.08] + [25000.0, 10.0] * K
    sc_h0 = [100.0, 10.0, 20.0, 20.0, 1e-3, 1e-3] + [1000.0, 0.1] * K
    best_r0 = None
    for fd_s in (h0_fit, pre_seed):
        x0_6 = build_x0_from_fit(fd_s)
        s0 = least_squares(
            lambda z: res_maneuver(np.insert(z, 6, 0.0), 0.0),
            x0=x0_6, jac="3-point", bounds=(lo_h0, hi_h0), x_scale=sc_h0, max_nfev=250
        )
        if best_r0 is None or np.sum(s0.fun ** 2) < np.sum(best_r0 ** 2):
            best_r0 = s0.fun
    chi2_h0 = float(np.sum((best_r0 / obs_sigma_hz) ** 2))
    rmse_h0 = float(np.sqrt(np.mean(best_r0 ** 2)))

    # Candidate burn epochs spanning between Pass 0 end and Pass K-1 start
    if candidate_burn_times_sec is None:
        t_min_b = float(passes[0]["t"][-1]) + 300.0
        t_max_b = float(passes[-1]["t"][0]) - 300.0
        candidate_burn_times_sec = np.linspace(t_min_b, t_max_b, 14)

    lo_h1 = [220.0, 5.0, -720.0, -720.0, -0.08, -0.08, -25.0] + [-25000.0, -10.0] * K
    hi_h1 = [1600.0, 175.0, 720.0, 720.0, 0.08, 0.08, +25.0] + [25000.0, 10.0] * K
    sc_h1 = [100.0, 10.0, 20.0, 20.0, 1e-3, 1e-3, 0.2] + [1000.0, 0.1] * K

    best_h1_sol = None
    best_tb = None
    best_chi2_h1 = chi2_h0
    x_pre = build_x0_from_fit(pre_seed)
    x_h0_base = build_x0_from_fit(h0_fit)

    for tb in candidate_burn_times_sec:
        tb_f = float(tb)
        for base_6 in (x_pre, x_h0_base):
            x_init = base_6[:6] + [0.0] + base_6[6:]
            sol1 = least_squares(
                res_maneuver,
                x0=x_init,
                args=(tb_f,),
                jac="3-point",
                bounds=(lo_h1, hi_h1),
                x_scale=sc_h1,
                ftol=1e-10,
                xtol=1e-10,
                max_nfev=220,
            )
            c1 = float(np.sum((sol1.fun / obs_sigma_hz) ** 2))
            if c1 < best_chi2_h1:
                best_chi2_h1 = c1
                best_h1_sol = sol1
                best_tb = tb_f

    # Local golden/parabolic refinement on t_burn_sec around best_tb!
    if best_h1_sol is not None and len(candidate_burn_times_sec) >= 3:
        step_t = float(candidate_burn_times_sec[1] - candidate_burn_times_sec[0])
        for tb_fine in np.linspace(max(float(passes[0]["t"][-1]), best_tb - step_t), min(float(passes[-1]["t"][0]), best_tb + step_t), 9):
            sol_f = least_squares(
                res_maneuver, x0=best_h1_sol.x, args=(float(tb_fine),),
                jac="3-point", bounds=(lo_h1, hi_h1), x_scale=sc_h1, max_nfev=150
            )
            cf = float(np.sum((sol_f.fun / obs_sigma_hz) ** 2))
            if cf < best_chi2_h1:
                best_chi2_h1 = cf
                best_h1_sol = sol_f
                best_tb = float(tb_fine)

    delta_chi2 = max(0.0, chi2_h0 - best_chi2_h1)
    detected = bool(delta_chi2 >= glrt_threshold and best_h1_sol is not None)
    if not detected or best_h1_sol is None:
        return {
            "maneuver_detected": False,
            "glrt_delta_chi2": round(delta_chi2, 2),
            "h0_ballistic_rmse_hz": round(rmse_h0, 3),
            "estimated_dv_intrack_m_s": 0.0,
        }

    dof = max(1, len(best_h1_sol.fun) - len(best_h1_sol.x))
    s2 = float(np.sum(best_h1_sol.fun ** 2) / dof)
    _, S_v, Vt_v = np.linalg.svd(best_h1_sol.jac, full_matrices=False)
    cov_1 = s2 * (Vt_v.T @ np.diag(1.0 / np.maximum(S_v ** 2, 1e-24)) @ Vt_v)
    sig_dv = float(math.sqrt(cov_1[6, 6]))

    dv_est = float(best_h1_sol.x[6])
    a0_m = R_EARTH_EQ + float(best_h1_sol.x[0]) * 1000.0
    v0_m_s = math.sqrt(MU_EARTH / a0_m)
    da_meters = (2.0 * a0_m / v0_m_s) * dv_est

    return {
        "maneuver_detected": True,
        "glrt_delta_chi2": round(delta_chi2, 2),
        "h0_ballistic_rmse_hz": round(rmse_h0, 3),
        "h1_maneuver_rmse_hz": round(float(np.sqrt(np.mean(best_h1_sol.fun ** 2))), 3),
        "estimated_burn_time_sec": round(best_tb, 1),
        "estimated_dv_intrack_m_s": round(dv_est, 4),
        "dv_1sigma_m_s": round(sig_dv, 4),
        "semi_major_axis_change_meters": round(da_meters, 1),
        "pre_burn_altitude_km": round(float(best_h1_sol.x[0]), 4),
    }
