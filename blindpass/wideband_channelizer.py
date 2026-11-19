#!/usr/bin/env python3
"""
Wideband `SigMF` / RTL-SDR Multi-Satellite Swarm Channelizer (`wideband_channelizer.py`).

Enables a single $35 RTL-SDR or wideband SDR (`960 kS/s` - `2.4 MS/s`) parked on the `435-438 MHz`
UHF space band to simultaneously discover, Doppler-derotate, channelize, and decode multiple
co-orbiting spacecraft in one capture while automatically nulling stationary terrestrial spurs.
"""
import math
import os
import tempfile
import wave
import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

from .passive_radar import load_sigmf_iq
from .demod_and_crack import analyze_and_crack_file


def discover_wideband_satellite_channels(
    iq,
    fs,
    rf_center_hz=0.0,
    nfft=4096,
    slice_sec=0.05,
    snr_thresh_db=10.5,
    channel_guard_hz=28000.0,
):
    """
    Scan 100% of a wideband complex IQ capture using Welch-averaged ~50 ms spectrogram slices
    to detect both brief (<100 ms) packet beacons and continuous Doppler-sweeping carriers,
    while nulling 100%-duty stationary terrestrial blockers via per-bin 15th-percentile subtraction.
    """
    n = len(iq)
    n_total_ffts = max(1, n // nfft)
    k_avg = max(1, min(n_total_ffts, int(round(slice_sec * fs / nfft))))
    n_slices = max(1, n_total_ffts // k_avg)
    win = np.hanning(nfft).astype(np.float32)

    psd_grid = np.empty((n_slices, nfft), dtype=np.float32)
    t_slices = np.empty(n_slices, dtype=np.float64)
    chunk_len = k_avg * nfft
    for m in range(n_slices):
        s0 = m * chunk_len
        blocks = iq[s0 : s0 + chunk_len].reshape(k_avg, nfft) * win[None, :]
        specs = np.fft.fftshift(np.fft.fft(blocks, axis=1), axes=1)
        psd_grid[m] = np.mean(np.abs(specs) ** 2, axis=0).astype(np.float32) + 1e-20
        t_slices[m] = (s0 + 0.5 * chunk_len) / fs

    freqs_bb = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / fs))
    psd_db = 10.0 * np.log10(psd_grid)

    # Receiver wideband thermal noise floor (25th percentile across frequency & time)
    thermal_floor_db = float(np.percentile(psd_db, 25))
    snr_db = psd_db - thermal_floor_db

    # Mask DC spike (+-4 kHz) and filter rolloff edges (|f| > 0.46 * fs)
    edge_mask = (np.abs(freqs_bb) >= 4000.0) & (np.abs(freqs_bb) <= 0.46 * fs)
    snr_db[:, ~edge_mask] = 0.0

    # Kinematic Stationary-Blocker Nulling:
    # Continuous terrestrial carriers/spurs (>88% duty cycle) have zero Doppler rate (|df/dt| < 2.5 Hz/s),
    # whereas even a 4-second LEO pass drifts by 10-60 Hz/s! Surgically notch only stationary blockers
    # so 100%-duty-cycle LEO spacecraft suffer ZERO self-subtraction loss!
    if n_slices >= 6 and (t_slices[-1] - t_slices[0]) >= 1.5:
        bin_w = fs / nfft
        persistent_bins = np.where(np.percentile(snr_db, 15, axis=0) > snr_thresh_db)[0]
        if len(persistent_bins) > 0:
            # Group contiguous persistent bins into candidate continuous emitters
            splits = np.where(np.diff(persistent_bins) > max(4, int(round(4000.0 / bin_w))))[0] + 1
            for grp in np.split(persistent_bins, splits):
                b_lo = max(1, int(grp[0]) - 3)
                b_hi = min(nfft - 1, int(grp[-1]) + 4)
                sub_lin = psd_grid[:, b_lo:b_hi]
                sub_f = freqs_bb[b_lo:b_hi]
                f_cent = np.sum(sub_lin * sub_f[None, :], axis=1) / (np.sum(sub_lin, axis=1) + 1e-20)
                slope_hz_s, _ = np.polyfit(t_slices - np.mean(t_slices), f_cent, deg=1)
                if abs(float(slope_hz_s)) < 2.5:
                    n_lo = max(0, int(grp[0]) - max(4, int(round(3500.0 / bin_w))))
                    n_hi = min(nfft, int(grp[-1]) + max(4, int(round(3500.0 / bin_w))) + 1)
                    snr_db[:, n_lo:n_hi] = 0.0

    # Peak SNR across time per frequency bin, smoothed over ~3 kHz to group FSK/BPSK sidebands
    sm_bins = max(3, int(round(3000.0 / (fs / nfft))))
    max_snr_per_bin = np.convolve(np.max(snr_db, axis=0), np.ones(sm_bins) / sm_bins, mode="same")

    # Greedily extract distinct satellite sub-bands and fit linear Doppler drift `f(t) = f0 + fdot*(t - t_mid)`
    channels = []
    work_profile = max_snr_per_bin.copy()
    guard_bins = max(4, int(round(channel_guard_hz / (fs / nfft))))

    for _ in range(12):
        pk_bin = int(np.argmax(work_profile))
        pk_snr = float(work_profile[pk_bin])
        if pk_snr < snr_thresh_db:
            break

        f_coarse = float(freqs_bb[pk_bin])
        band_m = np.abs(freqs_bb - f_coarse) <= channel_guard_hz
        sub_snr = snr_db[:, band_m]
        sub_f = freqs_bb[band_m]

        # Extract active time slices in this sub-band to fit Doppler rate
        slice_pks = np.max(sub_snr, axis=1)
        act_m = slice_pks >= max(7.0, 0.55 * pk_snr)
        if np.sum(act_m) >= 2:
            t_act = t_slices[act_m]
            # Weighted frequency centroid per active slice
            w_sub = np.maximum(0.0, sub_snr[act_m] - 4.0) ** 2
            f_act = np.sum(w_sub * sub_f[None, :], axis=1) / (np.sum(w_sub, axis=1) + 1e-12)
            t_mid = 0.5 * (t_slices[0] + t_slices[-1])
            if (t_act[-1] - t_act[0]) >= 0.65 and len(t_act) >= 4:
                slope, intercept = np.polyfit(t_act - t_mid, f_act, deg=1)
            else:
                slope, intercept = 0.0, float(np.median(f_act))
        else:
            t_mid = 0.5 * (t_slices[0] + t_slices[-1])
            slope, intercept = 0.0, f_coarse

        # Zero out discovered sub-band (`+-channel_guard_hz`) before searching next channel
        b0 = max(0, pk_bin - guard_bins)
        b1 = min(nfft, pk_bin + guard_bins + 1)
        work_profile[b0:b1] = 0.0

        channels.append({
            "channel_index": len(channels),
            "baseband_freq_at_mid_hz": round(float(intercept), 1),
            "rf_freq_at_mid_hz": round(float(rf_center_hz + intercept), 1),
            "doppler_rate_hz_per_s": round(float(slope), 3),
            "peak_snr_db": round(pk_snr, 2),
            "active_slices": int(np.sum(act_m)),
            "t_mid_sec": round(float(t_mid), 3),
        })

    channels.sort(key=lambda c: c["baseband_freq_at_mid_hz"])
    return channels


def _write_temp_wav_48k(samples_f32):
    fd, path = tempfile.mkstemp(suffix=".wav", prefix="bp_wb_")
    os.close(fd)
    s = samples_f32 - np.mean(samples_f32)
    mx = float(np.max(np.abs(s))) + 1e-12
    pcm = np.clip((s / mx) * 28000.0, -32767, 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(pcm.tobytes())
    return path


def channelize_and_decode_wideband_iq(iq_or_path, fs=None, rf_center_hz=0.0):
    """
    Full wideband multi-satellite pipeline:
      1. Load SigMF / raw IQ (or accept `(iq, fs)` directly).
      2. Discover all active narrowband satellite channels (nulling stationary spurs).
      3. Phase-continuously Doppler-derotate & polyphase-decimate each channel to `48 kS/s` complex IQ.
      4. Decode both FM-discriminator baseband AND coherent BPSK/QPSK passband via C99 BlindPass!
    """
    if isinstance(iq_or_path, str):
        iq, fs_loaded, fc_loaded, _ = load_sigmf_iq(iq_or_path)
        fs = fs_loaded if fs is None else fs
        rf_center_hz = fc_loaded if rf_center_hz == 0.0 else rf_center_hz
    else:
        iq = np.asarray(iq_or_path, dtype=np.complex64).ravel()
        if fs is None:
            raise ValueError("Must specify `fs` when passing raw IQ array")

    channels = discover_wideband_satellite_channels(iq, fs, rf_center_hz=rf_center_hz)
    target_fs = 48000
    g = math.gcd(int(round(fs)), target_fs)
    up = target_fs // g
    down = int(round(fs)) // g

    decoded_channels = []
    n = len(iq)
    block = 262144

    for ch in channels:
        f0 = ch["baseband_freq_at_mid_hz"]
        fdot = ch["doppler_rate_hz_per_s"]
        t_mid = ch["t_mid_sec"]

        # Blockwise continuous-phase chirp mixing to 0 Hz
        mixed = np.empty(n, dtype=np.complex64)
        for s0 in range(0, n, block):
            s1 = min(n, s0 + block)
            t_b = np.arange(s0, s1, dtype=np.float64) / fs
            dt = t_b - t_mid
            phase = 2.0 * math.pi * (f0 * dt + 0.5 * fdot * (dt ** 2))
            mixed[s0:s1] = iq[s0:s1] * np.exp(-1j * phase).astype(np.complex64)

        # Polyphase anti-aliased decimation to 48 kS/s complex baseband
        z48 = signal.resample_poly(mixed, up, down).astype(np.complex64)
        # Tight +-14 kHz complex channel filter
        sos_ch = signal.butter(5, 14000.0, btype="lowpass", fs=target_fs, output="sos")
        z48_f = (
            signal.sosfiltfilt(sos_ch, np.real(z48)) + 1j * signal.sosfiltfilt(sos_ch, np.imag(z48))
        ).astype(np.complex64)

        # 1. Soft-Squelched Polar FM Discriminator (uses 14..24 kHz guard-ring noise floor so
        #    open-squelch +-pi phase clicks between bursts are suppressed >25 dB without distorting active FSK)
        z_guard = z48 - z48_f
        sigma_inband_sq = max(1e-18, 1.45 * float(np.median(np.abs(z_guard) ** 2)) / 0.6931)
        p_env = uniform_filter1d((np.abs(z48_f[:-1]) ** 2).astype(np.float32), size=24)
        thresh_sq = (2.5 * sigma_inband_sq) ** 2
        sq_weight = (p_env ** 2) / (p_env ** 2 + thresh_sq)
        fm_disc = (np.angle(z48_f[1:] * np.conj(z48_f[:-1])) * sq_weight).astype(np.float32)
        wav_fm = _write_temp_wav_48k(fm_disc)

        # 2. Audio-IF Passband @ fc = 6,000 Hz (for coherent suppressed-carrier BPSK / QPSK Costas!)
        t48 = np.arange(len(z48_f), dtype=np.float64) / target_fs
        bpsk_if = np.real(z48_f * np.exp(2j * math.pi * 6000.0 * t48)).astype(np.float32)
        wav_if = _write_temp_wav_48k(bpsk_if)

        try:
            res_fm = analyze_and_crack_file(wav_fm)
            res_if = analyze_and_crack_file(wav_if, hint_bpsk_fc=6000.0)
        finally:
            for wp in (wav_fm, wav_if):
                if os.path.exists(wp):
                    os.remove(wp)

        pkts = res_fm["verified_packets"] + res_if["verified_packets"]
        decoded_channels.append({
            **ch,
            "verified_packet_count": len(pkts),
            "verified_packets": pkts,
        })

    return {
        "sample_rate_hz": fs,
        "rf_center_hz": rf_center_hz,
        "discovered_channel_count": len(channels),
        "channels": decoded_channels,
        "total_verified_packets": sum(c["verified_packet_count"] for c in decoded_channels),
    }
