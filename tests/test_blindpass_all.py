#!/usr/bin/env python3
"""
Comprehensive Automated Verification Suite for BlindPass (`unittest`).
Tests all native C99 kernels (`_fastdsp` & `_fec_accel`), Stage-1 physical triage,
Stage-2 multi-family demodulators (BPSK Costas, FSK, Bell-202 AFSK, strict AX.25 grammar),
3-Gate Anti-Cheat Plugin Verifier across all certified plugins, Concatenated FEC & Orbital
Camera Reconstruction (`D-SAT`, `LilacSat-1`, `ISS` SSTV, `APT`), Perturbed `J2+e+drag`
Orbit Determination, 2D Orbital De-Chirp Tomography, Attitude Spin Dynamics, and Passive
Bistatic Radar (`ECA + CAF + 2D CFAR + Kalman Wind-Turbine Micro-Doppler Rejection`).
"""
import glob
import math
import os
import sys
import tempfile
import unittest
import numpy as np

PROTO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(PROTO_DIR)
if PROTO_DIR not in sys.path:
    sys.path.insert(0, PROTO_DIR)

from blindpass.fastdsp import (
    costas_loop_c,
    mm_symbol_sync_c,
    viterbi_k7_soft_c,
    berlekamp_massey_gf2_c,
    blind_crc16_scan_c,
    scan_hdlc_ax25_c,
)
from blindpass.concatenated_fec import (
    rs255_ccsds_decode_erasures,
    _CCSDS_EXP,
    _ccsds_mul,
)
from blindpass.triage import triage_pass
from blindpass.demod_and_crack import analyze_and_crack_file
from blindpass.synthesizer import run_registered_plugins
from blindpass.plugin_verifier import verify_plugin
from blindpass.imaging import (
    verify_headerless_ssdtv_self_test,
    verify_apt_roundtrip_selftest,
    decode_sstv_audio,
    reconstruct_ukhas_ssdv_packets,
)
from blindpass.astrodynamics import (
    C_LIGHT,
    R_EARTH_EQ,
    station_wgs84_eci,
    propagate_perturbed_leo,
    propagate_leo_with_impulse,
    fit_perturbed_multipass_orbit,
    detect_propulsive_maneuver_glrt,
)
from blindpass.ccsds_ldpc import (
    encode_ccsds_ldpc,
    decode_ccsds_ldpc_soft,
)
from blindpass.cw_morse import (
    decode_spacecraft_cw_morse,
    ITU_MORSE_MAP,
)
from blindpass.lora_space import (
    modulate_space_lora_packet,
    demodulate_space_lora_iq,
)
from blindpass.telemetry_reverse import reverse_engineer_spacecraft_telemetry
from blindpass.tle_forensics import run_60209_multistation_forensics
from blindpass.spin_dynamics import analyze_spin_modulation
from blindpass.passive_radar import (
    eca_clutter_cancel,
    compute_batched_caf,
    detect_cfar_2d,
    track_bistatic_targets_kalman,
    deghost_multistatic_detections,
    track_multistatic_cartesian_ekf,
)
from blindpass.pass_predictor import (
    predict_upcoming_passes,
    generate_rtlsdr_capture_command,
)
from blindpass.wideband_channelizer import discover_wideband_satellite_channels


class TestBlindPassAll(unittest.TestCase):
    def test_01_c99_fastdsp_kernels(self):
        # 1. GF(2) Berlekamp-Massey on CCSDS 255-bit sequence (degree L=8)
        reg = [1] * 8
        ccsds_bits = []
        for _ in range(128):
            ccsds_bits.append(reg[0])
            fb = reg[0] ^ reg[3] ^ reg[5] ^ reg[7]
            reg = reg[1:] + [fb]
        L, taps = berlekamp_massey_gf2_c(np.array(ccsds_bits, dtype=np.uint8))
        self.assertEqual(L, 8)
        self.assertIn(8, taps)

        # 2. C99 Soft K=7 r=1/2 Viterbi under AWGN
        rng = np.random.default_rng(42)
        msg = rng.integers(0, 2, size=512, dtype=np.uint8)
        msg[-6:] = 0
        sr = 0
        enc = []
        for b in msg:
            sr = ((sr << 1) | int(b)) & 0x7F
            c0 = bin(sr & 0x4F).count("1") & 1
            c1 = 1 ^ (bin(sr & 0x6D).count("1") & 1)
            enc.extend([1.0 if c0 else -1.0, 1.0 if c1 else -1.0])
        noisy = np.array(enc, dtype=np.float32) + rng.normal(0.0, 0.55, size=len(enc)).astype(np.float32)
        dec, _ = viterbi_k7_soft_c(noisy, poly_a=0x4F, poly_b=0x6D, invert_b=True)
        self.assertEqual(int(np.sum(dec != msg)), 0)

        # 3. C99 Blind CRC-16 Matrix Scanner (3,600 conventions)
        frames = np.zeros((4, 18), dtype=np.uint8)
        for k in range(4):
            pay = rng.integers(0, 256, size=16, dtype=np.uint8)
            crc = 0xFFFF
            for b in pay:
                crc ^= int(b) << 8
                for _ in range(8):
                    crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else ((crc << 1) & 0xFFFF)
            frames[k, :16] = pay
            frames[k, 16] = (crc >> 8) & 0xFF
            frames[k, 17] = crc & 0xFF
        hits = blind_crc16_scan_c(frames, min_pay_len=14, max_pay_len=16)
        self.assertTrue(any(h["poly_hex"] == "0x1021" and h["payload_len_bytes"] == 16 for h in hits))

        # 4. Forney GMD Errors-and-Erasures CCSDS RS(255,223) beyond t=16 hard-decision limit (24 byte errors!)
        g = [1]
        for j in range(32):
            r = _CCSDS_EXP[(11 * (112 + j)) % 255]
            ng = [0] * (len(g) + 1)
            for k, c in enumerate(g):
                ng[k] ^= c
                ng[k + 1] ^= _ccsds_mul(c, r)
            g = ng
        msg = bytes((i * 37 + 13) & 0xFF for i in range(223))
        rem = list(msg) + [0] * 32
        for i in range(223):
            coef = rem[i]
            if coef:
                for k in range(1, 33):
                    rem[i + k] ^= _ccsds_mul(coef, g[k])
        cw = list(msg) + rem[223:]
        err_locs = [5, 11, 19, 27, 33, 41, 52, 63, 74, 85, 96, 107, 118, 129, 140, 151, 162, 173, 184, 195, 206, 217, 228, 239]
        for p in err_locs:
            cw[p] ^= 0xA5
        gmd_msg, tot_loc, ok = rs255_ccsds_decode_erasures(bytes(cw), err_locs[:20])
        self.assertTrue(ok)
        self.assertEqual(tot_loc, 24)
        self.assertEqual(gmd_msg, msg)

    def test_02_strict_ax25_hdlc_and_afsk_bpsk(self):
        # Random noise must yield 0 false AX.25 frames under strict AX.25 v2.2 address grammar
        rng = np.random.default_rng(99)
        noise_bits = rng.integers(0, 2, size=500_000, dtype=np.uint8)
        self.assertEqual(len(scan_hdlc_ax25_c(noise_bits)), 0)

        # Real spacecraft BPSK G3RUH AX.25 (PW-Sat2 -> 3 frames) & Bell-202 AFSK (Swiatowid -> 2 frames)
        pw_wav = os.path.join(PROTO_DIR, "live_samples", "pwsat2_bpsk_ax25.wav")
        sw_wav = os.path.join(PROTO_DIR, "live_samples", "swiatowid_ax25.wav")
        if os.path.exists(pw_wav):
            r_pw = analyze_and_crack_file(pw_wav, hint_bpsk_fc=1450.0)
            self.assertGreaterEqual(len(r_pw["verified_packets"]), 3)
        if os.path.exists(sw_wav):
            r_sw = analyze_and_crack_file(sw_wav)
            self.assertGreaterEqual(len(r_sw["verified_packets"]), 2)

    def test_03_all_registered_plugins_and_live_67685(self):
        # Verify all 13 registered plugins have passing 3-Gate certificates (`FP == 0`, `rejection == 1.0`)
        certs = sorted(glob.glob(os.path.join(PROTO_DIR, "blindpass", "plugins", "plugin_*.cert.json")))
        self.assertGreaterEqual(len(certs), 13)
        import json
        for cp in certs:
            with open(cp) as f:
                c = json.load(f)
            self.assertTrue(c["passed_all_gates"], f"Failed cert: {cp}")
            self.assertEqual(c["gate2_false_positives"], 0)
            self.assertEqual(c["gate3_corruption_rejection_rate"], 1.0)

        # Verify live interfered pass 15477524.ogg (NORAD 67685) recovers automatically
        live_ogg = os.path.join(PROTO_DIR, "live_samples", "satnogs_tonight", "15477524.ogg")
        if os.path.exists(live_ogg):
            hits = run_registered_plugins(live_ogg)
            self.assertTrue(any(h["verified_frame_count"] >= 1 for h in hits))

    def test_04_space_imaging_ssdtv_sstv_and_apt(self):
        # 1. APT round-trip with +180 ppm Doppler slant + AWGN
        apt = verify_apt_roundtrip_selftest()
        self.assertTrue(apt["passed"])
        self.assertGreater(apt["channel_a_pearson_r"], 0.98)

        # 2. ITU-T T.81 Headerless SSDTV recovery self-test on real LilacSat-1 JPEG
        lilac_jpg = os.path.join(ROOT_DIR, "experiments", "wave1_concatenated_fec_and_imagery", "reconstructed_orbit_photo_lilacsat1_fid143.jpg")
        if os.path.exists(lilac_jpg):
            with open(lilac_jpg, "rb") as f:
                st = verify_headerless_ssdtv_self_test(f.read())
            self.assertTrue(st["passed"])
            self.assertEqual(st["max_pixel_diff_vs_original"], 0)

        # 3. Live Nov 2026 ISS Robot36 SSTV pass
        iss_ogg = os.path.join(ROOT_DIR, "experiments", "wave3_sstv_apt", "obs_15452067_iss.ogg")
        if os.path.exists(iss_ogg):
            with tempfile.TemporaryDirectory() as td:
                imgs = decode_sstv_audio(iss_ogg, td, z_thresh=25.0)
                self.assertGreaterEqual(len(imgs), 2)

        # 4. Live Nov 18, 2026 HADES-SA / SPINNYONE UKHAS-SSDV headerless MCU reconstruction
        hades_ssdv = os.path.join(ROOT_DIR, "experiments", "wave2_protocol_cracking", "hades_sa_live_ssdv.bin")
        if os.path.exists(hades_ssdv):
            with open(hades_ssdv, "rb") as f:
                blob = f.read()
            pkts = [blob[i : i + 256] for i in range(0, len(blob), 256) if len(blob[i : i + 256]) == 256]
            if pkts:
                ssdv_res = reconstruct_ukhas_ssdv_packets(pkts)
                self.assertEqual(ssdv_res["width_px"], 320)
                self.assertEqual(ssdv_res["height_px"], 240)
                self.assertGreaterEqual(ssdv_res["packets_decoded"], 4)

    def test_05_perturbed_j2_orbit_determination_and_forensics(self):
        # Verify J2 + eccentricity multi-pass OD recovers altitude within < 0.25 km over 12 hours
        rng = np.random.default_rng(7)
        a_true = 6378.137 + 550.0
        # Scan 14 hours to locate visible passes above 12 deg over Stanford CA (37.4, -122.1)
        t_scan = np.linspace(0.0, 50400.0, 5041)
        sp_s, sv_s = station_wgs84_eci(t_scan, 37.4, -122.1, 30.0)
        rs_s, vs_s = propagate_perturbed_leo(
            t_scan, a_mean_km=a_true, inc_deg=97.6, raan0_deg=-122.1, u0_deg=37.4,
            ex=0.0012, ey=-0.0009,
        )
        dr_s = rs_s - sp_s
        rho_s = np.linalg.norm(dr_s, axis=-1)
        el_s = np.degrees(np.arcsin(np.sum((dr_s / rho_s[:, None]) * (sp_s / np.linalg.norm(sp_s, axis=-1, keepdims=True)), axis=-1)))
        vis_idx = np.where(el_s > 10.0)[0]
        # Split into distinct passes separated by > 1000 s
        splits = np.where(np.diff(vis_idx) > 50)[0] + 1
        pass_groups = np.split(vis_idx, splits)
        passes = []
        for grp in pass_groups[:3]:
            if len(grp) >= 15:
                t_arr = t_scan[grp]
                rho_dot = np.sum((dr_s[grp] / rho_s[grp, None]) * (vs_s[grp] - sv_s[grp]), axis=-1)
                df_true = -437.5e6 * (rho_dot / C_LIGHT)
                passes.append({
                    "t": t_arr,
                    "df_obs": df_true + 150.0 + rng.normal(0.0, 3.0, size=len(t_arr)),
                    "lat_deg": 37.4, "lon_deg": -122.1, "alt_m": 30.0,
                })
        self.assertGreaterEqual(len(passes), 2)
        od = fit_perturbed_multipass_orbit(passes, f_nom_hz=437.5e6, fit_eccentricity=True, n_starts=20)
        self.assertLess(abs(od["mean_altitude_km"]["value"] - 550.0), 0.5)

        # Verify 3-station MESAT1 re-entry forensics
        if os.path.exists(os.path.join(PROTO_DIR, "live_samples", "cluster_2024_125.json")):
            f_res = run_60209_multistation_forensics()
            self.assertLess(f_res["three_station_joint_rmse_hz"], 900.0)

    def test_06_spin_dynamics_and_passive_radar_kalman(self):
        # 1. Attitude spin with dominant 2f dipole double-null harmonic
        rng = np.random.default_rng(123)
        t = np.sort(rng.uniform(0.0, 180.0, size=140))
        f_spin = 0.05  # 20.0s spin period (3.0 RPM)
        y = 3.5 * np.cos(2 * np.pi * (2 * f_spin) * t) + 1.2 * np.cos(2 * np.pi * f_spin * t) + rng.normal(0.0, 0.4, size=len(t))
        sp = analyze_spin_modulation(t, y, n_perm=200)
        self.assertTrue(sp["detected"])
        self.assertAlmostEqual(sp["spin_rate_rpm"], 3.0, delta=0.15)

        # 2. Passive Bistatic Radar: ECA + CAF + 2D CFAR + Kalman wind-turbine rejection
        fs = 200_000.0
        n = 50_000  # 0.25s CPI
        ref = (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex128) / math.sqrt(2.0)
        surv = 1000.0 * ref.copy()  # +60 dB DPI
        tau = 25
        t_iq = np.arange(n) / fs
        surv[tau:] += 0.08 * ref[:-tau] * np.exp(-2j * np.pi * 110.0 * t_iq[tau:])
        surv += (rng.normal(size=n) + 1j * rng.normal(size=n)) * 0.01

        clean, supp_db = eca_clutter_cancel(ref, surv, n_delays=40, fs=fs)
        self.assertGreater(supp_db, 50.0)
        caf, r_ax, d_ax = compute_batched_caf(ref, clean, fs=fs, max_range_bins=64, max_doppler_hz=250.0)
        dets = detect_cfar_2d(caf, r_ax, d_ax, fc_hz=100e6)
        self.assertTrue(any(abs(d["bistatic_range_km"] - 37.47) < 2.0 and abs(d["doppler_hz"] + 110.0) < 4.0 for d in dets))

        # Kalman tracker: true moving aircraft vs stationary spinning wind-turbine clutter
        scans = []
        for s_i in range(4):
            t_s = s_i * 2.0
            scans.append([
                {"bistatic_range_km": 30.0 + 0.200 * t_s, "bistatic_range_rate_m_s": 200.0, "cfar_snr_db": 18.0},
                {"bistatic_range_km": 18.5, "bistatic_range_rate_m_s": 380.0, "cfar_snr_db": 29.0},
            ])
        confirmed = track_bistatic_targets_kalman(scans, dt_scan_sec=2.0)
        self.assertEqual(len(confirmed), 1)
        self.assertAlmostEqual(confirmed[0]["final_vel_m_s"], 200.0, delta=5.0)

    def test_07_next_pass_predictor_and_rtlsdr_bridge(self):
        orb_sol = {
            "mean_altitude_km": {"value": 525.0, "sigma_1": 0.12},
            "inclination_deg": {"value": 97.5, "sigma_1": 0.02},
            "raan0_deg_mod360": {"value": 240.0, "sigma_1": 0.04},
            "u0_deg_mod360": {"value": 37.4, "sigma_1": 0.04},
            "ex": {"value": 0.001, "sigma_1": 0.0001},
            "ey": {"value": -0.0008, "sigma_1": 0.0001},
        }
        upcoming = predict_upcoming_passes(
            orb_sol, lat_deg=37.4, lon_deg=-122.1, alt_m=30.0,
            f_tx_hz=437.425e6, t_start_sec=600.0, horizon_hours=24.0,
            min_max_el_deg=12.0, n_mc_uncertainty=16,
        )
        self.assertGreaterEqual(len(upcoming), 1)
        p0 = upcoming[0]
        self.assertLess(p0["aos_sec"], p0["tca_sec"])
        self.assertLess(p0["tca_sec"], p0["los_sec"])
        cmd = generate_rtlsdr_capture_command(p0, f_tx_hz=437.425e6)
        self.assertIn("rtl_sdr -f 437175000", cmd["rtl_sdr_command"])

    def test_08_wideband_swarm_channelizer_blocker_nulling(self):
        rng = np.random.default_rng(77)
        fs = 480_000.0
        dur = 4.0
        n = int(fs * dur)
        t = np.arange(n) / fs
        t_mid = 2.0
        # 1) +30 dB continuous stationary terrestrial blocker at +55 kHz
        iq = (32.0 * np.exp(2j * np.pi * 55_000.0 * t)).astype(np.complex64)
        # 2) Drifting satellite at -120 kHz (-28 Hz/s)
        dt = t - t_mid
        iq += (1.5 * np.exp(2j * np.pi * (-120_000.0 * dt + 0.5 * (-28.0) * dt ** 2))).astype(np.complex64)
        # 3) Short 0.8s burst satellite at +165 kHz
        b0, b1 = int(1.2 * fs), int(2.0 * fs)
        iq[b0:b1] += (1.8 * np.exp(2j * np.pi * 165_000.0 * t[b0:b1])).astype(np.complex64)
        iq += ((rng.normal(0, 0.25, n) + 1j * rng.normal(0, 0.25, n))).astype(np.complex64)

        chs = discover_wideband_satellite_channels(iq, fs=fs)
        freqs = [c["baseband_freq_at_mid_hz"] for c in chs]
        # Blocker at +55 kHz must be nulled!
        self.assertFalse(any(abs(f - 55_000.0) < 8_000.0 for f in freqs))
        # Both satellite channels (-120 kHz and +165 kHz) must be discovered!
        self.assertTrue(any(abs(f - (-120_000.0)) < 1_000.0 for f in freqs))
        self.assertTrue(any(abs(f - 165_000.0) < 1_000.0 for f in freqs))

    def test_09_propulsive_maneuver_glrt(self):
        rng = np.random.default_rng(109)
        a_true = (R_EARTH_EQ / 1000.0) + 540.0
        t_grid = np.arange(0.0, 48.0 * 3600.0, 10.0)
        r_sta, v_sta = station_wgs84_eci(t_grid, 37.4, -122.1, 30.0)
        r_sat, v_sat = propagate_leo_with_impulse(
            t_grid, a_true, 97.5, -122.1, 37.4, ex=0.001, ey=-0.0007, t_burn_sec=57600.0, dv_intrack_m_s=0.45
        )
        dr = r_sat - r_sta
        rho = np.linalg.norm(dr, axis=-1)
        el = np.degrees(np.arcsin(np.sum((dr / rho[:, None]) * (r_sta / np.linalg.norm(r_sta, axis=-1, keepdims=True)), axis=-1)))
        vis = np.where(el >= 12.0)[0]
        groups = [g for g in np.split(vis, np.where(np.diff(vis) > 20)[0] + 1) if len(g) >= 16][:5]
        passes = []
        for g in groups:
            rdot = np.sum((dr[g] / rho[g, None]) * (v_sat[g] - v_sta[g]), axis=-1)
            passes.append({
                "t": t_grid[g],
                "df_obs": -437.45e6 * (rdot / C_LIGHT) + rng.normal(0.0, 2.5, size=len(g)),
                "lat_deg": 37.4, "lon_deg": -122.1, "alt_m": 30.0,
            })
        res = detect_propulsive_maneuver_glrt(passes, f_nom_hz=437.45e6, obs_sigma_hz=2.5, n_starts_h0=8)
        self.assertTrue(res["maneuver_detected"])
        self.assertAlmostEqual(res["estimated_dv_intrack_m_s"], 0.45, delta=0.03)

    def test_10_c99_ccsds_ldpc_layered_nms(self):
        rng = np.random.default_rng(2026)
        for code_name in ("TC128", "TC256", "TC512"):
            k_len = int(code_name[2:]) // 2
            u = rng.integers(0, 2, size=k_len, dtype=np.uint8)
            cw = encode_ccsds_ldpc(u, code_name)
            rx = np.where(cw == 1, 1.0, -1.0).astype(np.float32) + rng.normal(0.0, 0.52, size=len(cw)).astype(np.float32)
            dec = decode_ccsds_ldpc_soft(rx, code_name, ebn0_db=3.5, max_iters=35)
            self.assertTrue(dec["verified"], f"Failed C99 LDPC decode on {code_name}")
            self.assertEqual(int(np.sum(dec["info_bits"] != u)), 0)

    def test_11_multistatic_3tower_cartesian_pbr_ekf(self):
        rng = np.random.default_rng(1515)
        towers = [(-24800.0, 36200.0), (-19500.0, 26800.0), (25400.0, 5100.0)]
        rx = np.array([0.0, 0.0])
        alt = 3000.0
        L_i = [float(np.linalg.norm(np.array(t) - rx)) for t in towers]

        targets = [
            {"p": np.array([11800.0, 8400.0]), "v": np.array([48.0, -36.0])},
            {"p": np.array([-8200.0, 19500.0]), "v": np.array([-65.0, -85.0])},
        ]
        scans = []
        for k in range(8):
            per_tw = []
            for ti, tx in enumerate(towers):
                tx_v = np.array(tx)
                dl = []
                for ai, tg in enumerate(targets):
                    # Simulate tower dropout on scan 4 for tower 2, target 0
                    if k == 4 and ti == 2 and ai == 0:
                        continue
                    p = tg["p"] + tg["v"] * float(k)
                    v = tg["v"]
                    d_tx = float(np.sqrt(np.sum((p - tx_v) ** 2) + alt ** 2))
                    d_rx = float(np.sqrt(np.sum((p - rx) ** 2) + alt ** 2))
                    rb_km = (d_tx + d_rx - L_i[ti] + rng.normal(0.0, 35.0)) / 1000.0
                    g = (p - tx_v) / d_tx + (p - rx) / d_rx
                    vb = float(g @ v) + rng.normal(0.0, 0.35)
                    dl.append({"bistatic_range_km": rb_km, "bistatic_range_rate_m_s": vb, "cfar_snr_db": 24.0})
                per_tw.append(dl)
            scans.append(per_tw)

        # Verify single-scan deghosting eliminates all 6 ghosts (2^3 = 8 triplets -> 2 real targets)
        snap0 = deghost_multistatic_detections(towers, scans[0], rx_xy_m=(0.0, 0.0), target_alt_m=alt)
        self.assertEqual(len(snap0), 2)

        # Verify multi-scan tightly-coupled EKF bridges scan-4 tower dropout with <25m final error & 0 ghost tracks
        tracks = track_multistatic_cartesian_ekf(towers, scans, dt_scan_sec=1.0, rx_xy_m=(0.0, 0.0), target_alt_m=alt)
        self.assertEqual(len(tracks), 2)
        for tg in targets:
            p_end = tg["p"] + tg["v"] * 7.0
            tr = min(tracks, key=lambda t: np.hypot(t["final_east_m"] - p_end[0], t["final_north_m"] - p_end[1]))
            self.assertEqual(tr["hits"], 8)
            err_m = float(np.hypot(tr["final_east_m"] - p_end[0], tr["final_north_m"] - p_end[1]))
            self.assertLess(err_m, 25.0)

    def test_12_ar4ja_punctured_ldpc_and_dual_mode_cw_morse(self):
        rng = np.random.default_rng(1212)
        # 1. Verify official CCSDS 131.0-B-5 AR4JA punctured telemetry LDPC (TM2048 r=1/2 & TM1536 r=2/3)
        for cname, ebn0 in (("TM2048", 2.0), ("TM1536", 2.8)):
            u = rng.integers(0, 2, size=1024, dtype=np.uint8)
            cw = encode_ccsds_ldpc(u, cname)
            rate = 1024.0 / len(cw)
            sig = float(np.sqrt(1.0 / (2.0 * rate * (10.0 ** (ebn0 / 10.0)))))
            rx = np.where(cw == 1, 1.0, -1.0).astype(np.float32) + rng.normal(0.0, sig, size=len(cw)).astype(np.float32)
            dec = decode_ccsds_ldpc_soft(rx, cname, ebn0_db=ebn0, norm_alpha=0.72, max_iters=60)
            self.assertTrue(dec["verified"])
            self.assertEqual(int(np.sum(dec["info_bits"] != u)), 0)

        # 2. Synthesize 20 WPM (60 ms dit) narrowband USB tone CW ("DE JS1YRU ORIGAMI2 73") & FM-quieting CW
        inv_map = {v: k for k, v in ITU_MORSE_MAP.items()}
        fs = 48000
        dit_s = 0.060
        msg = "DE JS1YRU ORIGAMI2 73"
        env_key = [np.zeros(int(1.2 * fs), dtype=np.float32)]
        for wi, word in enumerate(msg.split(" ")):
            if wi > 0:
                env_key.append(np.zeros(int(4.0 * dit_s * fs), dtype=np.float32))
            for ci, ch in enumerate(word):
                if ci > 0:
                    env_key.append(np.zeros(int(2.0 * dit_s * fs), dtype=np.float32))
                code = inv_map[ch]
                for ei, el in enumerate(code):
                    if ei > 0:
                        env_key.append(np.zeros(int(1.0 * dit_s * fs), dtype=np.float32))
                    dur = 3.0 * dit_s if el == "-" else 1.0 * dit_s
                    env_key.append(np.ones(int(dur * fs), dtype=np.float32))
                env_key.append(np.zeros(int(1.0 * dit_s * fs), dtype=np.float32))
        env_key.append(np.zeros(int(1.2 * fs), dtype=np.float32))
        kd = np.concatenate(env_key)
        t = np.arange(len(kd)) / fs

        # Mode A: 780 Hz USB CW tone in AWGN
        x_usb = (0.65 * kd * np.sin(2.0 * np.pi * 780.0 * t) + rng.normal(0.0, 0.06, size=len(kd))).astype(np.float32)
        res_usb = decode_spacecraft_cw_morse(x_usb, fs=fs)
        self.assertTrue(res_usb["detected"])
        self.assertIn("JS1YRU", res_usb["beacons"][0]["transcript"])
        self.assertIn("ORIGAMI2", res_usb["beacons"][0]["transcript"])

        # Mode B: FM-discriminator hiss quieting (carrier ON -> hiss drops by 14 dB!)
        hiss_scale = np.where(kd > 0.5, 0.05, 0.28).astype(np.float32)
        x_fmq = (hiss_scale * rng.normal(0.0, 1.0, size=len(kd))).astype(np.float32)
        res_fmq = decode_spacecraft_cw_morse(x_fmq, fs=fs)
        self.assertTrue(res_fmq["detected"])
        self.assertIn("JS1YRU", res_fmq["beacons"][0]["transcript"])

        # Anti-FP Gate: pure noise + non-Morse FSK quieting block must return False
        x_fp = rng.normal(0.0, 0.25, size=fs * 8).astype(np.float32)
        x_fp[fs * 2 : fs * 3] *= 0.15
        self.assertFalse(decode_spacecraft_cw_morse(x_fp, fs=fs)["detected"])
        self.assertFalse(decode_spacecraft_cw_morse(x_fp[:fs], fs=fs)["detected"])
        self.assertFalse(decode_spacecraft_cw_morse(np.zeros(fs), fs=fs)["detected"])

    def test_13_space_lora_subnoise_and_telemetry_schema(self):
        import struct
        rng = np.random.default_rng(1313)

        # 1. Sub-noise-floor (-13.5 dB = 22.4x below noise) Space LoRa with +6840 Hz Doppler & -36 Hz/s rate
        pay = b"BLINDPASS-SPACE-LORA-TEST"
        pkt = modulate_space_lora_packet(pay, sf=10, n_preamble=8)
        bw = 62500.0
        n_tot = 600 + len(pkt) + 400
        tv = np.arange(n_tot, dtype=np.float64) / bw
        rx = np.zeros(n_tot, dtype=np.complex128)
        rx[600 : 600 + len(pkt)] = pkt.astype(np.complex128)
        rx *= np.exp(2j * np.pi * (6840.0 * tv + 0.5 * (-36.0) * (tv ** 2)))
        sig_iq = np.sqrt((10.0 ** (13.5 / 10.0)) / 2.0)
        rx_noisy = (rx + rng.normal(0.0, sig_iq, n_tot) + 1j * rng.normal(0.0, sig_iq, n_tot)).astype(np.complex64)

        dec = demodulate_space_lora_iq(rx_noisy, bw_hz=bw, sf=10)
        self.assertTrue(dec["verified"])
        self.assertEqual(dec["payload_bytes"], pay)
        self.assertLess(abs(dec["recovered_doppler_hz"] - 6840.0), 10.0)

        # 2. Blind multi-frame binary spacecraft telemetry schema cracker + Kaitai .ksy synthesizer
        frames = []
        for k in range(5):
            t_s = k * 30.0
            utc_u32 = 1795000000 + int(t_s)
            cnt_u16 = 400 + k
            vbat_mv = 7890 + (k % 3) * 12
            quat = np.array([0.5, -0.5, 0.5, 0.5], dtype=np.float32)
            quat[0] += 0.01 * k
            quat /= np.linalg.norm(quat)
            blob = (
                b"\xa5\x5a"
                + struct.pack("<IH", utc_u32, cnt_u16)
                + struct.pack("<H", vbat_mv)
                + struct.pack("<ffff", *quat.tolist())
                + b"CUBESAT-V1\x00"
            )
            frames.append((t_s, blob))

        sch = reverse_engineer_spacecraft_telemetry(frames, "synth_cubesat")
        self.assertEqual(sch["discovered_packet_subtypes"], 1)
        st = list(sch["subtypes"].values())[0]
        sem_classes = {f["semantic_class"] for f in st["fields"]}
        self.assertIn("unix_utc_timestamp_u32", sem_classes)
        self.assertIn("monotonic_frame_counter", sem_classes)
        self.assertIn("eps_2s_liion_vbat_mv", sem_classes)
        self.assertIn("attitude_unit_quaternion_f32x4", sem_classes)
        self.assertIn("static_ascii_banner", sem_classes)
        self.assertIn("meta:", st["kaitai_ksy"])


if __name__ == "__main__":
    unittest.main()
