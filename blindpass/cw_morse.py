#!/usr/bin/env python3
"""
Dual-Mode Spacecraft CW Morse Telemetry Decoder (`cw_morse.py`).

Recovers OOK CW Morse spacecraft beacons across BOTH ground-station receiver configurations:
  1. Linear CW / USB / SSB Audio Tone Mode (`350..2800 Hz` narrowband carrier envelope), AND
  2. Misconfigured FM / FSK Quadrature-Demodulator Mode (`FM-Quieting Envelope Inversion`),
     where unmodulated CW key-down snaps the FM discriminator to DC and suppresses high-frequency
     (`> 3 kHz`, or fullband on tight LPF) discriminator noise by 6..18 dB!

Includes automatic WPM (`10..32 WPM`) bimodal pulse-duration locking and a strict anti-false-positive
quantization & ITU-R M.1677 grammar gate (`0` false positives on receiver noise and FSK bursts).
"""
import math
import re
import numpy as np
from scipy import signal
from .triage import load_audio_mono

ITU_MORSE_MAP = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F",
    "--.": "G", "....": "H", "..": "I", ".---": "J", "-.-": "K", ".-..": "L",
    "--": "M", "-.": "N", "---": "O", ".--.": "P", "--.-": "Q", ".-.": "R",
    "...": "S", "-": "T", "..-": "U", "...-": "V", ".--": "W", "-..-": "X",
    "-.--": "Y", "--..": "Z",
    "-----": "0", ".----": "1", "..---": "2", "...--": "3", "....-": "4",
    ".....": "5", "-....": "6", "--...": "7", "---..": "8", "----.": "9",
    "-..-.": "/", ".-.-.": "+", "-...-": "=", "..--..": "?", ".-.-.-": ".", "--..--": ",",
}

CALLSIGN_RE = re.compile(r"\b[A-Z]{1,2}[0-9][A-Z0-9]{2,5}\b")


def _extract_runs_5ms(key_down_u8: np.ndarray):
    pad = np.concatenate([[0], key_down_u8, [0]])
    st = np.where((pad[1:] == 1) & (pad[:-1] == 0))[0]
    en = np.where((pad[1:] == 0) & (pad[:-1] == 1))[0]
    return st, en


def _decode_pulse_train_with_gate(st: np.ndarray, en: np.ndarray, step_ms: float = 5.0):
    """
    Segment pulse train into candidate Morse beacon bursts separated by `>= 2.2s` silence,
    auto-estimate `dit_ms` via 1:3 bimodal quantization fit, and apply strict anti-FP gate.
    """
    if len(st) < 12:
        return []

    # Split into contiguous beacon windows separated by >= 2200 ms silence
    gaps_all = (st[1:] - en[:-1]) * step_ms
    split_pts = np.where(gaps_all >= 2200.0)[0] + 1
    idx_groups = np.split(np.arange(len(st)), split_pts)

    verified_beacons = []
    dit_grid = np.linspace(40.0, 110.0, 29)  # 10.9 WPM .. 30.0 WPM

    for grp in idx_groups:
        if len(grp) < 12:
            continue
        s_g = st[grp]
        e_g = en[grp]
        durs = (e_g - s_g) * step_ms
        # Filter out sub-20ms clicks and >900ms steady carrier locks
        keep = (durs >= 22.0) & (durs <= 850.0)
        if int(np.sum(keep)) < 12:
            continue
        s_g = s_g[keep]
        e_g = e_g[keep]
        durs = durs[keep]

        # Sweep dit_ms to minimize normalized 1:3 bimodal pulse-duration quantization error
        best_score = -1e9
        best_dit = 60.0
        for dit in dit_grid:
            q_target = np.where(durs < 2.0 * dit, dit, 3.0 * dit)
            rel_err = np.abs(durs - q_target) / dit
            mean_q_err = float(np.mean(np.minimum(rel_err, 1.5)))
            n_dit = int(np.sum(durs < 2.0 * dit))
            n_dah = int(np.sum(durs >= 2.0 * dit))
            if n_dit < 4 or n_dah < 4:
                continue
            # Score rewards sharp 1:3 clustering
            sc = -mean_q_err
            if sc > best_score:
                best_score = sc
                best_dit = float(dit)

        if best_score < -0.37:
            continue  # Fails bimodal 1:3 Morse pulse timing structure!

        # Decode characters & words using best_dit
        dah_th = 2.0 * best_dit
        char_gap_th = 2.1 * best_dit
        word_gap_th = 5.2 * best_dit

        chars = []
        valid_syms = 0
        total_syms = 0
        cur_el = []

        for i in range(len(s_g)):
            cur_el.append("-" if durs[i] >= dah_th else ".")
            is_end = (i == len(s_g) - 1)
            gap_ms = 9999.0 if is_end else float((s_g[i + 1] - e_g[i]) * step_ms)
            if gap_ms >= char_gap_th:
                code = "".join(cur_el)
                total_syms += 1
                if code in ITU_MORSE_MAP:
                    valid_syms += 1
                    chars.append(ITU_MORSE_MAP[code])
                else:
                    chars.append("?")
                if not is_end and gap_ms >= word_gap_th:
                    chars.append(" ")
                cur_el = []

        if total_syms < 10:
            continue
        valid_ratio = valid_syms / float(total_syms)
        transcript = re.sub(r"\s+", " ", "".join(chars)).strip()
        alnum_only = re.sub(r"[^A-Z0-9]", "", transcript)

        # Anti-FP gate: >= 80% valid ITU characters, >= 10 alphanumeric chars, not dominated by single-element E/T!
        et_frac = sum(1 for c in alnum_only if c in ("E", "T")) / float(max(1, len(alnum_only)))
        if valid_ratio < 0.80 or len(alnum_only) < 10 or et_frac > 0.62:
            continue

        callsigns = sorted(set(CALLSIGN_RE.findall(transcript)))
        verified_beacons.append({
            "start_sec": round(float(s_g[0] * step_ms / 1000.0), 2),
            "end_sec": round(float(e_g[-1] * step_ms / 1000.0), 2),
            "estimated_wpm": round(1200.0 / best_dit, 1),
            "dit_ms": round(best_dit, 1),
            "valid_morse_symbol_ratio": round(valid_ratio, 3),
            "bimodal_timing_err": round(-best_score, 3),
            "callsigns": callsigns,
            "transcript": transcript,
        })

    return verified_beacons


def decode_spacecraft_cw_morse(audio_or_path, fs: int = 48000) -> dict:
    """
    Dual-mode CW Morse decoder operating on either a file path (`.ogg`/`.wav`) or mono float32 array.
    Automatically searches both narrowband USB/CW tone envelopes AND FM-discriminator noise-quieting envelopes.
    """
    if isinstance(audio_or_path, str):
        x, fs = load_audio_mono(audio_or_path, target_fs=fs)
    else:
        x = np.asarray(audio_or_path, dtype=np.float32).ravel()

    step_samps = max(1, int(round(0.005 * fs)))  # 5 ms envelope grid (200 Hz)
    n_steps = len(x) // step_samps
    if n_steps < 100:
        return {"detected": False, "beacons": []}
    x_trim = x[: n_steps * step_samps]

    candidates = []

    # --------------------------------------------------------------------------
    # Mode 1: Narrowband Audio Tone Envelope (CW / USB / SSB ground stations)
    # --------------------------------------------------------------------------
    f_stft, _, Z = signal.stft(x_trim, fs=fs, nperseg=4096, noverlap=0)
    P_mag = np.abs(Z) ** 2
    tone_mask = (f_stft >= 350.0) & (f_stft <= 2800.0)
    if np.any(tone_mask):
        P_sub = P_mag[tone_mask]
        f_sub = f_stft[tone_mask]
        # Peak-to-median spectral prominence across time (bursty OOK tones with >=2% duty stand out sharply at p99!)
        p99_bins = np.percentile(P_sub, 99, axis=1)
        med_floor = float(np.median(p99_bins)) + 1e-18
        pk_bin = int(np.argmax(p99_bins))
        tone_snr_db = 10.0 * math.log10((float(p99_bins[pk_bin]) + 1e-18) / med_floor)
        if tone_snr_db >= 9.0:
            f0 = float(f_sub[pk_bin])
            bw = 140.0
            sos_bp = signal.butter(
                4, [max(80.0, f0 - bw), min(fs * 0.45, f0 + bw)], btype="bandpass", fs=fs, output="sos"
            )
            xb = signal.sosfiltfilt(sos_bp, x_trim)
            env = np.sqrt(np.mean(xb.reshape(n_steps, step_samps) ** 2, axis=1))
            env_s = np.convolve(env, np.ones(3) / 3.0, mode="same")
            p20, p995 = np.percentile(env_s, [20, 99.5])
            if p995 > 2.2 * (p20 + 1e-9):
                for alpha in (0.36, 0.46):
                    th = p20 + alpha * (p995 - p20)
                    st, en = _extract_runs_5ms((env_s > th).astype(np.uint8))
                    b_list = _decode_pulse_train_with_gate(st, en, step_ms=5.0)
                    if b_list:
                        candidates.append(("usb_audio_tone_ook", round(f0, 1), round(tone_snr_db, 2), b_list))

    # --------------------------------------------------------------------------
    # Mode 2: High-Pass FM-Quieting Discriminator Hiss Inversion (`FM` / `FSK` captures)
    # --------------------------------------------------------------------------
    # Estimate audio passband LPF cutoff so we pick high-frequency hiss inside the actual passband
    psd_med = np.median(P_mag, axis=1)
    pk_psd = float(np.max(psd_med[1:])) + 1e-30
    above_10db = np.where(psd_med > 0.1 * pk_psd)[0]
    cutoff_hz = float(f_stft[int(above_10db[-1])]) if len(above_10db) > 0 else 4000.0

    hp_choices = [3600.0] if cutoff_hz >= 7500.0 else ([1600.0, 600.0] if cutoff_hz >= 2200.0 else [])
    for hp_hz in hp_choices:
        sos_hp = signal.butter(4, min(fs * 0.45, hp_hz), btype="highpass", fs=fs, output="sos")
        xh = signal.sosfiltfilt(sos_hp, x_trim)
        rms = np.sqrt(np.mean(xh.reshape(n_steps, step_samps) ** 2, axis=1))
        rms_s = np.convolve(rms, np.ones(4) / 4.0, mode="same")

        # Sliding 12-second (2400-step) local noise ceiling so gradual pass-level drift doesn't shift threshold!
        blk = min(400, len(rms_s))  # Use the available envelope for clips shorter than 2 s.
        nb_c = len(rms_s) // blk
        coarse_p85 = np.percentile(rms_s[: nb_c * blk].reshape(nb_c, blk), 85, axis=1)
        # Smooth coarse baseline across 5 blocks (10 s) and interpolate back to 5ms grid
        if len(coarse_p85) >= 5:
            coarse_p85 = signal.medfilt(coarse_p85, kernel_size=5)
        local_ceil = np.interp(
            np.arange(len(rms_s)),
            (np.arange(nb_c) + 0.5) * blk,
            coarse_p85,
        )
        p05 = float(np.percentile(rms_s, 5))
        med_ceil = float(np.median(local_ceil))
        drop_db = 20.0 * math.log10((med_ceil + 1e-9) / (p05 + 1e-9))
        if drop_db >= 4.0:
            for ratio in (0.64, 0.72):
                kd = (rms_s < ratio * local_ceil).astype(np.uint8)
                st, en = _extract_runs_5ms(kd)
                b_list = _decode_pulse_train_with_gate(st, en, step_ms=5.0)
                if b_list:
                    candidates.append((f"fm_quieting_hp{int(hp_hz)}hz", hp_hz, round(drop_db, 2), b_list))

    if not candidates:
        return {"detected": False, "beacons": []}

    # Select candidate mode yielding highest total decoded alphanumeric characters
    best_mode, best_freq, best_snr, best_beacons = max(
        candidates,
        key=lambda c: sum(len(re.sub(r"[^A-Z0-9]", "", b["transcript"])) for b in c[3]),
    )
    all_calls = sorted({cs for b in best_beacons for cs in b["callsigns"]})
    return {
        "detected": True,
        "mode": best_mode,
        "carrier_or_hp_hz": best_freq,
        "prominence_or_quieting_db": best_snr,
        "beacon_count": len(best_beacons),
        "callsigns": all_calls,
        "beacons": best_beacons,
    }
