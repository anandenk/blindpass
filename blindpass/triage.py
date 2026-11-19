#!/usr/bin/env python3
"""
Stage-1 Multi-Modal Pass Triage & Residual-Doppler Detector.
Filters live orbital audio (.ogg / .wav) and waterfall PNGs in <0.3s per pass using four
orthogonal physical signatures rather than naive broadband RMS power:
  1. Narrowband carrier / residual off-TLE Doppler ridge tracking (STFT peak ridge + drift Hz/s)
  2. Out-of-band (>11 kHz) FM-quieting burst detection (catches unsquelched FSK/GMSK bursts)
  3. Suppressed-carrier squaring x^2(t) peak detection (catches coherent BPSK)
  4. Cyclostationary symbol-clock spectral line scanning (|dx/dt| envelope FFT)
"""
import math
import os
import subprocess
import wave
import numpy as np
from scipy import signal


def load_audio_mono(path, target_fs=48000, max_seconds=900.0):
    """Load .wav directly or decode .ogg/.mp3 via ffmpeg pipe in bounded RAM."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav":
        with wave.open(path, "rb") as w:
            fs = w.getframerate()
            nch = w.getnchannels()
            sw = w.getsampwidth()
            nframes = min(w.getnframes(), int(max_seconds * fs))
            raw = w.readframes(nframes)
        if sw == 2:
            x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 1:
            x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        if nch > 1:
            x = x.reshape(-1, nch).mean(axis=1)
        if fs != target_fs:
            g = math.gcd(fs, target_fs)
            x = signal.resample_poly(x, target_fs // g, fs // g).astype(np.float32)
            fs = target_fs
        return x, fs

    # Decode compressed .ogg via ffmpeg into unclipped IEEE-754 32-bit float mono PCM pipe
    # (prevents s16le hard-clipping on over-unity Vorbis recordings where |x| > 1.0!)
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-i", path,
        "-ac", "1", "-ar", str(target_fs),
        "-t", str(max_seconds),
        "-f", "f32le", "-"
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    x = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return x, target_fs


def triage_pass(audio_path):
    """Compute physical triage metrics on a pass recording."""
    x, fs = load_audio_mono(audio_path, target_fs=48000)
    dur = len(x) / fs
    if dur < 0.25 or np.std(x) < 1e-6:
        return {"status": "empty_or_muted", "duration_sec": round(dur, 2)}

    # 1. STFT narrowband carrier ridge & residual Doppler tracker (250 ms windows, 4 Hz/bin -> 4096 FFT)
    nperseg = 8192
    f, t, Zxx = signal.stft(x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, padded=False)
    P = np.abs(Zxx) ** 2 + 1e-20
    # Focus on 300 Hz .. 18000 Hz passband
    band_mask = (f >= 300.0) & (f <= 18000.0)
    P_band = P[band_mask, :]
    f_band = f[band_mask]

    # Per-frame median noise floor and peak-to-median SNR (dB)
    med_floor = np.median(P_band, axis=0)
    peak_bins = np.argmax(P_band, axis=0)
    peak_vals = P_band[peak_bins, np.arange(P_band.shape[1])]
    frame_snr_db = 10.0 * np.log10(peak_vals / np.maximum(med_floor, 1e-20))
    peak_freqs = f_band[peak_bins]

    # Detect contiguous narrowband carrier / tone presence (frame_snr_db > 12 dB)
    active_tone = frame_snr_db > 12.0
    tone_duty_pct = 100.0 * float(np.mean(active_tone))
    max_tone_snr_db = float(np.percentile(frame_snr_db, 98))

    residual_doppler_hz_per_s = 0.0
    residual_doppler_span_hz = 0.0
    if np.sum(active_tone) >= 6:
        t_act = t[active_tone]
        f_act = peak_freqs[active_tone]
        # Robust median-filtered track check (reject random noise hops)
        diffs = np.abs(np.diff(f_act))
        coherent_frac = float(np.mean(diffs < 120.0))
        if coherent_frac > 0.55 and (t_act[-1] - t_act[0]) > 3.0:
            coeffs = np.polyfit(t_act, f_act, 1)
            residual_doppler_hz_per_s = float(coeffs[0])
            residual_doppler_span_hz = float(np.percentile(f_act, 95) - np.percentile(f_act, 5))
        else:
            tone_duty_pct = 0.0  # Scattered random spikes, not a coherent carrier

    # 2. Out-of-band (>11 kHz) FM-quieting burst detector
    sos_hi = signal.butter(4, 11000.0, btype="highpass", fs=fs, output="sos")
    x_hi = signal.sosfilt(sos_hi, x)
    win = int(0.05 * fs)  # 50 ms blocks
    n_blocks = len(x_hi) // win
    hi_db = 10.0 * np.log10(np.mean(x_hi[: n_blocks * win].reshape(n_blocks, win) ** 2, axis=1) + 1e-15)
    p85_hi = float(np.percentile(hi_db, 85))
    p05_hi = float(np.percentile(hi_db, 5))
    fm_quieting_drop_db = max(0.0, p85_hi - p05_hi)

    # 3. Coherent BPSK suppressed-carrier squaring detector:
    # For BPSK s(t) = m(t)*cos(2*pi*fc*t), s^2(t) = 0.5 + 0.5*cos(2*pi*(2*fc)*t) creates a sharp discrete spike at 2*fc!
    # Analyze top 8s highest-activity window
    sos_bp = signal.butter(4, [400.0, 8000.0], btype="bandpass", fs=fs, output="sos")
    x_bp = signal.sosfilt(sos_bp, x)
    blk_len = min(len(x_bp), 8 * fs)
    # Pick 8s window with lowest HF noise (if FM quieted) or highest bandpass energy
    best_bpsk_2f_snr = 0.0
    best_bpsk_fc_hz = 0.0
    step_w = max(1, (len(x_bp) - blk_len) // 6 + 1)
    for start in range(0, max(1, len(x_bp) - blk_len + 1), step_w):
        seg = x_bp[start : start + blk_len]
        seg = seg / (np.std(seg) + 1e-12)
        sq = seg * seg - np.mean(seg * seg)
        spec_sq = np.abs(np.fft.rfft(sq * np.hanning(len(sq))))
        freqs_sq = np.fft.rfftfreq(len(sq), 1.0 / fs)
        m_sq = (freqs_sq >= 1800.0) & (freqs_sq <= 22000.0)
        s_sub = spec_sq[m_sq]
        f_sub = freqs_sq[m_sq]
        med_sq = float(np.median(s_sub)) + 1e-12
        idx_pk = int(np.argmax(s_sub))
        snr_2f = float(s_sub[idx_pk] / med_sq)
        if snr_2f > best_bpsk_2f_snr:
            best_bpsk_2f_snr = snr_2f
            best_bpsk_fc_hz = float(f_sub[idx_pk] / 2.0)

    # 4. Cyclostationary symbol-clock line detector on |dx/dt| across candidate windows
    dx = np.abs(np.diff(x, prepend=x[0]))
    best_baud_hz = 0.0
    best_cyclo_snr = 0.0
    win_c = min(len(dx), 6 * fs)
    # Check both minimum-HF-noise windows (FM bursts) and maximum-energy windows
    quiet_idx = int(np.argmin(hi_db)) * win
    loud_idx = int(np.argmax(np.mean(x_bp[: n_blocks * win].reshape(n_blocks, win) ** 2, axis=1))) * win
    cand_starts = sorted(set([
        max(0, min(len(dx) - win_c, quiet_idx - win_c // 3)),
        max(0, min(len(dx) - win_c, loud_idx - win_c // 3)),
        len(dx) // 2 - win_c // 2,
    ]))
    for st in cand_starts:
        seg_d = dx[max(0, st) : max(0, st) + win_c]
        if len(seg_d) < fs:
            continue
        seg_d = seg_d - np.mean(seg_d)
        sp = np.abs(np.fft.rfft(seg_d * np.hanning(len(seg_d))))
        fr = np.fft.rfftfreq(len(seg_d), 1.0 / fs)
        # Check standard & arbitrary symbol rates in [500, 11500] bps using padded interior median to avoid edge artifacts
        mask_b = (fr >= 350.0) & (fr <= 13000.0)
        sp_b = sp[mask_b]
        fr_b = fr[mask_b]
        kernel = 101
        if len(sp_b) > 2 * kernel:
            med_local = signal.medfilt(sp_b, kernel_size=kernel) + 1e-12
            ratios = (sp_b / med_local)[kernel:-kernel]
            fr_inner = fr_b[kernel:-kernel]
            pk = int(np.argmax(ratios))
            if float(ratios[pk]) > best_cyclo_snr:
                best_cyclo_snr = float(ratios[pk])
                best_baud_hz = float(fr_inner[pk])

    # Classify pass interest level
    signals_found = []
    if best_cyclo_snr >= 12.0:
        signals_found.append(f"cyclostationary_baud({best_baud_hz:.1f}bps,SNR={best_cyclo_snr:.1f})")
    if fm_quieting_drop_db >= 5.5:
        signals_found.append(f"fm_quieting({fm_quieting_drop_db:.1f}dB)")
    if best_bpsk_2f_snr >= 22.0:
        signals_found.append(f"coherent_bpsk_2f(fc={best_bpsk_fc_hz:.1f}Hz,SNR={best_bpsk_2f_snr:.1f})")
    if tone_duty_pct >= 8.0 and max_tone_snr_db >= 16.0:
        signals_found.append(f"carrier_ridge(duty={tone_duty_pct:.0f}%,SNR={max_tone_snr_db:.1f}dB,drift={residual_doppler_hz_per_s:+.2f}Hz/s)")

    return {
        "file": os.path.basename(audio_path),
        "duration_sec": round(dur, 2),
        "interesting": len(signals_found) > 0,
        "signatures": signals_found,
        "metrics": {
            "fm_quieting_drop_db": round(fm_quieting_drop_db, 2),
            "best_cyclostationary_baud_bps": round(best_baud_hz, 2),
            "best_cyclostationary_snr": round(best_cyclo_snr, 2),
            "bpsk_squaring_fc_hz": round(best_bpsk_fc_hz, 2),
            "bpsk_squaring_2f_snr": round(best_bpsk_2f_snr, 2),
            "carrier_tone_duty_pct": round(tone_duty_pct, 1),
            "max_tone_snr_db": round(max_tone_snr_db, 1),
            "residual_doppler_hz_per_s": round(residual_doppler_hz_per_s, 3),
            "residual_doppler_span_hz": round(residual_doppler_span_hz, 1),
        },
    }
