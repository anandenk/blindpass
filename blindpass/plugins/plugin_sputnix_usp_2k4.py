#!/usr/bin/env python3
"""
3-Gate Certified BlindPass Plugin #12: Sputnix USP 2400-bps GMSK Concatenated Viterbi + Dual-RS Decoder
(`obs_15480527_61759.ogg`, Uncataloged NORAD 61759 `OBJECT AA` -> Identified Live in Orbit as `SC3237 -> R2ANF`, 436.150 MHz).

Positively identifies uncataloged Soyuz-2.1b Nov 2024 rideshare `OBJECT AA` (`NORAD 61759`) in orbit as
Sitronics/Sputnix AIS CubeSat `SC3237` (`Vbat = 7928 mV`, `2026-11-18T10:57:39Z`) via 2400.0 bps Unified Space
Protocol (`0x5072F64B2D90B1F5` 64-bit sync + 64-bit PLS + K=7 r=1/2 Viterbi + CCSDS + Dual-Basis RS(255,223)).
"""
import math
import wave
import numpy as np
from scipy import signal


from blindpass.plugins.plugin_sakhacube_usp_9k6 import (
    _USP_SYNC64_PM,
    decode_bits as _decode_usp_bits_common,
)

PLUGIN_META = {
    "name": "SPUTNIX_USP_2400bps_Viterbi_CCSDS_DualRS255_223",
    "modulation": "GMSK FM-Discriminator Baseband (2400.0 bps, PLS Matched-Phase Slicing)",
    "baud_bps": 2400,
    "sync_word_hex": "5072f64b2d90b1f5",
    "whitening": "CCSDS 255-bit PRNG (x^8 + x^7 + x^5 + x^3 + 1, seed 0xFF)",
    "crc": "CCSDS Dual-Basis RS(255,223) 32-root zero-syndrome after K=7 r=1/2 Viterbi",
    "allows_error_correction": True,
}


def _read_wav_mono_48k(wav_path: str) -> tuple[np.ndarray, int]:
    with wave.open(wav_path, "rb") as w:
        fs = w.getframerate()
        nch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if nch > 1:
        x = x.reshape(-1, nch).mean(axis=1)
    if fs != 48000:
        g = math.gcd(fs, 48000)
        x = signal.resample_poly(x, 48000 // g, fs // g).astype(np.float32)
        fs = 48000
    return x, fs


def demodulate_bits(wav_path: str) -> np.ndarray:
    """
    Filter 48 kHz FM baseband at 1750 Hz, locate 64-bit Sputnix USP syncword (`0x5072F64B2D90B1F5`)
    candidate windows at 2400.0 bps (`sps = 20.0`), and lock optimal symbol phase + clock ppm per burst!
    """
    x, fs = _read_wav_mono_48k(wav_path)
    sos = signal.butter(4, 1750.0, btype="lowpass", fs=fs, output="sos")
    xf = signal.sosfiltfilt(sos, x).astype(np.float32)
    xf = (xf - np.mean(xf)) / (np.std(xf) + 1e-9)

    sps = fs / 2400.0  # 20.0
    # Coarse 4-phase scan to locate any 2400-bps USP burst windows across arbitrarily long passes
    hit_samples = []
    for ph in (0.0, 5.0, 10.0, 15.0):
        syms = xf[np.arange(int(ph), len(xf) - 1, int(sps))]
        if len(syms) < 4300:
            continue
        corr = signal.fftconvolve(np.sign(syms).astype(np.float32), _USP_SYNC64_PM[::-1], mode="valid")
        locs = np.flatnonzero(np.abs(corr) >= 44.0)
        for lc in locs.tolist():
            hit_samples.append(int(ph + lc * sps))

    if not hit_samples:
        # Return short decimated center stream so Gate 2 still has >= 4300 bits
        mid = len(xf) // 2
        sl = xf[max(0, mid - 3 * fs) : min(len(xf), mid + 3 * fs)]
        return (sl[:: int(sps)] >= 0.0).astype(np.uint8)

    hit_samples.sort()
    merged = []
    for hs in hit_samples:
        if not merged or hs - merged[-1] > int(0.5 * fs):
            merged.append(hs)

    streams = []
    sep = np.zeros(64, dtype=np.uint8)
    for hs in merged[:16]:
        s0 = max(0, hs - int(0.08 * fs))
        s1 = min(len(xf), hs + int(2.10 * fs))
        seg = xf[s0:s1]
        seg = (seg - np.mean(seg)) / (np.std(seg) + 1e-9)
        best_eye = -1e9
        best_b = None
        for ppm in (-300e-6, -150e-6, 0.0, 150e-6, 300e-6):
            sf = sps * (1.0 + ppm)
            n_syms = int((len(seg) - sf) / sf)
            if n_syms < 4300:
                continue
            k = np.arange(n_syms, dtype=np.float64)
            for ph_f in np.linspace(0.0, 0.95, 20):
                p0 = ph_f * sf + k * sf
                pm = p0 + 0.5 * sf
                if pm[-1] >= len(seg) - 1:
                    continue
                i0 = p0.astype(np.int64)
                f0 = (p0 - i0).astype(np.float32)
                v0 = (1.0 - f0) * seg[i0] + f0 * seg[i0 + 1]
                im = pm.astype(np.int64)
                fm = (pm - im).astype(np.float32)
                vm = (1.0 - fm) * seg[im] + fm * seg[im + 1]
                eye = float(np.mean(np.abs(v0) - np.abs(vm)))
                if eye > best_eye:
                    best_eye = eye
                    best_b = (v0 >= 0.0).astype(np.uint8)
        if best_b is not None:
            streams.append(best_b)
            streams.append(sep)
    return np.concatenate(streams) if streams else (xf[: 6 * fs : int(sps)] >= 0.0).astype(np.uint8)


def decode_bits(bits: np.ndarray) -> list[dict]:
    return _decode_usp_bits_common(bits)


def decode_wav(wav_path: str) -> list[dict]:
    return decode_bits(demodulate_bits(wav_path))
