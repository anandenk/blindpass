#!/usr/bin/env python3
"""
concatenated_ccsds.py — Standards-Compliant Coherent Costas & Concatenated Space FEC Engine.

Implements:
  1. Unaliased Analytic (Hilbert z_a^2 / z_a^4) Carrier & LEO S-Curve Doppler Tracker +
     Coherent BPSK / QPSK Costas & Soft-DBPSK Demodulator:
     - Zero-aliasing complex carrier & Doppler trajectory estimation across [0, fs/2)
       with baud-clock harmonic rejection
     - Root-Raised Cosine (RRC, alpha=0.35) matched filtering + 50-symbol sliding RMS AGC
     - C-accelerated Cubic-Farrow Complex Gardner symbol synchronizer +
       2nd-order BPSK/QPSK Costas carrier phase & residual Doppler tracking loop
  2. Matched MSK / Sub-carrier AFSK Demodulator (for GomSpace U482C 4800 bps downlinks)
  3. Soft-Decision K=7, r=1/2 Viterbi + CCSDS 255-bit Derandomizer + Reed-Solomon:
     - Full CCSDS Concatenated TM Deframer (0x1ACFFC1D ASM, all polarity / phase /
       symbol-pair / QPSK dihedral I-Q swap / convolutional polynomial states,
       CCSDS 255-bit PRNG derandomizer, RS(255,223) dual & conventional bases with
       explicit 32-root post-correction zero-syndrome mathematical verification)
     - AO-40 / FUNcube-1 5,200-symbol (80x65) Block-Deinterleaved Concatenated Decoder
       (65-bit distributed sync vector, 80x65 matrix deinterleaver, 5,132-symbol
       CC_TERMINATED soft Viterbi, CCSDS derandomizer, dual interleaved RS(160,128)
       zero-syndrome verification + calibrated FUNcube-1 FC1FM telemetry parser)
     - LilacSat-1 Concatenated CCSDS Viterbi + 1920-Symbol TDM Lattice Lock & Flywheel +
       Derandomizer + KISS/Codec2 Demux + Telemetry/SSDTV Extractor
     - GomSpace U482C ASM (0xC3AA6655) + Golay(24,12) + Soft Viterbi + CCSDS + RS(255,223)
"""

import ctypes
import datetime
import math
import platform
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal
from scipy.io import wavfile


# ==============================================================================
# C Shared-Library Loader & Cross-Platform Auto-Builder (macOS M2 / Linux / Windows)
# ==============================================================================

_THIS_DIR = Path(__file__).resolve().parent
_C_SRC = _THIS_DIR / "native" / "_fec_accel.c"
_EXT = ".dylib" if sys.platform == "darwin" else (".dll" if sys.platform == "win32" else ".so")
_C_LIB = _THIS_DIR / "native" / f"_fec_accel{_EXT}"


def _load_accel_lib() -> ctypes.CDLL:
    if not _C_LIB.exists() or (_C_SRC.exists() and _C_SRC.stat().st_mtime > _C_LIB.stat().st_mtime):
        if sys.platform == "darwin":
            arch_flag = "-mcpu=apple-m2" if platform.machine() == "arm64" else "-march=native"
            cmd = ["/usr/bin/clang", "-O3", arch_flag, "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(_C_SRC), "-o", str(_C_LIB)]
        elif sys.platform == "win32":
            cc = shutil.which("clang") or shutil.which("gcc")
            cmd = [cc, "-O3", "-march=native", "-shared", str(_C_SRC), "-o", str(_C_LIB)] if cc else ["cl", "/O2", "/LD", str(_C_SRC), f"/Fe:{_C_LIB}"]
        else:
            cc = shutil.which("clang") or shutil.which("gcc") or "cc"
            cmd = [cc, "-O3", "-march=native", "-Wall", "-Wextra", "-shared", "-fPIC", str(_C_SRC), "-lm", "-o", str(_C_LIB)]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(_C_LIB))

    lib.viterbi_k7_soft.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.viterbi_k7_soft.restype = ctypes.c_float

    lib.ccsds_descramble_bytes.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_int]
    lib.ccsds_descramble_bytes.restype = None

    lib.compute_rs255_223_syndromes.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.compute_rs255_223_syndromes.restype = ctypes.c_int

    lib.decode_rs255_223_single.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.decode_rs255_223_single.restype = ctypes.c_int

    lib.decode_rs_interleaved.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.decode_rs_interleaved.restype = ctypes.c_int

    lib.decode_golay24_word.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    lib.decode_golay24_word.restype = ctypes.c_int

    lib.gardner_costas_sync_cf32.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int) if False else ctypes.c_int,
    ]
    lib.gardner_costas_sync_cf32.restype = ctypes.c_int
    return lib


_LIB = _load_accel_lib()


# ==============================================================================
# Standard Constants & Algebraic Checksums
# ==============================================================================

CCSDS_ASM_HEX = 0x1ACFFC1D
CCSDS_ASM_BITS = np.array(
    [int(b) for b in "00011010110011111111110000011101"], dtype=np.uint8
)

AO40_SYNC_STR = "11111110000111011110010110010010000001000100110001011101011011000"
AO40_SYNC_BITS = np.array([int(b) for b in AO40_SYNC_STR], dtype=np.uint8)
AO40_SYNC_PM = np.where(AO40_SYNC_BITS == 1, 1.0, -1.0).astype(np.float32)

U482C_ASM_HEX = 0xC3AA6655
U482C_ASM_BITS = np.array(
    [int(b) for b in "11000011101010100110011001010101"], dtype=np.uint8
)

CONV_POLYS = {
    "CCSDS": (79, -109),
    "NASA-DSN": (-109, 79),
    "CCSDS_uninverted": (79, 109),
    "NASA-DSN_uninverted": (109, 79),
}


def _make_crc32c_table() -> List[int]:
    poly = 0x82F63B78  # Reflected Castagnoli 0x1EDC6F41
    tbl = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ poly if (c & 1) else (c >> 1)
        tbl.append(c)
    return tbl


_CRC32C_TAB = _make_crc32c_table()


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc = _CRC32C_TAB[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def verify_csp_crc32c(packet: bytes) -> Tuple[bool, Optional[str]]:
    """Verify CubeSat Space Protocol (CSP) Castagnoli CRC-32C when present."""
    if len(packet) < 8:
        return False, None
    rx_be = struct.unpack(">I", packet[-4:])[0]
    rx_le = struct.unpack("<I", packet[-4:])[0]
    c_full = crc32c(packet[:-4])
    c_body = crc32c(packet[4:-4])
    if c_full == rx_be:
        return True, "CRC32C_full_BE"
    if c_full == rx_le:
        return True, "CRC32C_full_LE"
    if c_body == rx_be:
        return True, "CRC32C_payload_BE"
    if c_body == rx_le:
        return True, "CRC32C_payload_LE"
    return False, None


# ==============================================================================
# DSP Front-End: Unaliased Hilbert Carrier/Doppler Tracker, RRC, AGC & Costas
# ==============================================================================

def load_wav_signal(path: str) -> Tuple[np.ndarray, int]:
    fs, data = wavfile.read(path)
    if np.iscomplexobj(data):
        x = data.astype(np.complex64)
    else:
        x = data.astype(np.float32)
        if x.ndim == 2:
            x = x.mean(axis=1)
        x -= np.mean(x)
        std = float(np.std(x))
        if std > 0:
            x /= std
    return x, int(fs)


def design_rrc_taps(sps: float, alpha: float = 0.35, span_symbols: int = 11) -> np.ndarray:
    """Exact Root-Raised Cosine FIR matched filter taps."""
    ntaps = int(round(span_symbols * sps))
    if ntaps % 2 == 0:
        ntaps += 1
    t = (np.arange(ntaps, dtype=np.float64) - (ntaps - 1) / 2.0) / float(sps)
    h = np.zeros_like(t)
    for idx, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[idx] = 1.0 - alpha + 4.0 * alpha / math.pi
        elif alpha > 0 and abs(abs(ti) - 1.0 / (4.0 * alpha)) < 1e-7:
            h[idx] = (alpha / math.sqrt(2.0)) * (
                (1.0 + 2.0 / math.pi) * math.sin(math.pi / (4.0 * alpha))
                + (1.0 - 2.0 / math.pi) * math.cos(math.pi / (4.0 * alpha))
            )
        else:
            num = math.sin(math.pi * ti * (1.0 - alpha)) + 4.0 * alpha * ti * math.cos(
                math.pi * ti * (1.0 + alpha)
            )
            den = math.pi * ti * (1.0 - (4.0 * alpha * ti) ** 2)
            h[idx] = num / den
    h /= np.sqrt(np.sum(h ** 2))
    return h.astype(np.float32)


def track_unaliased_carrier_trajectory(
    z_analytic: np.ndarray,
    fs: int,
    baud_hz: float,
    fc_hint_hz: Optional[float] = None,
    modulation: str = "BPSK",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Unaliased complex z_a^2 (BPSK) / z_a^4 (QPSK) sliding-window carrier & LEO Doppler tracker.
    Because z_a = hilbert(x) contains only positive frequencies [0, fs/2), z_a^2 places 2*fc
    uniquely in [0, fs) (with negative FFT frequencies wrapping [fs/2, fs) cleanly without
    conjugate Nyquist foldover!).
    """
    if fc_hint_hz is not None:
        fc_const = float(fc_hint_hz)
        return np.full(len(z_analytic), fc_const, dtype=np.float64), {
            "fc_start_hz": round(fc_const, 2),
            "fc_end_hz": round(fc_const, 2),
            "doppler_span_hz": 0.0,
            "tracked_windows": 1,
        }

    is_qpsk = modulation.upper() == "QPSK"
    div = 4.0 if is_qpsk else 2.0

    # Locate passband center from overall Welch PSD to bound plausible carrier region
    f_w, p_w = signal.welch(z_analytic, fs=fs, nperseg=min(4096, len(z_analytic)), return_onesided=False)
    pos_m = (f_w >= max(350.0, 0.4 * baud_hz)) & (f_w <= fs * 0.46)
    coarse_fc = float(f_w[pos_m][int(np.argmax(p_w[pos_m]))]) if np.any(pos_m) else 1500.0
    if baud_hz <= 2400.0:
        # The station sets the audio IF independently of the symbol rate.
        f_lo, f_hi = 450.0, fs * 0.45
    else:
        f_lo = max(3000.0, coarse_fc - 6500.0)
        f_hi = min(fs * 0.45, coarse_fc + 6500.0)

    win = min(len(z_analytic), fs)  # 1.0-second windows
    step = max(1, win // 4)
    nfft = 32768
    raw_freqs = np.fft.fftfreq(nfft, 1.0 / fs)
    unwrapped_fc = np.where(raw_freqs >= 0.0, raw_freqs, raw_freqs + fs) / div

    mask = (unwrapped_fc >= f_lo) & (unwrapped_fc <= f_hi)
    # Reject symbol-clock spectral lines (at m * baud_hz in z_a^2 -> m * baud_hz / div in fc)
    for m_harm in (1, 2, 3):
        clk_line = (m_harm * baud_hz) / div
        mask &= np.abs(unwrapped_fc - clk_line) > max(35.0, 0.03 * baud_hz)

    mask_idx = np.where(mask)[0]
    t_pts: List[float] = []
    fc_pts: List[float] = []
    df_bin = float(fs) / float(nfft) / div

    starts = list(range(0, max(1, len(z_analytic) - win + 1), step))
    seg_powers = np.array(
        [float(np.mean(np.abs(z_analytic[st : st + win]) ** 2)) for st in starts],
        dtype=np.float64,
    )
    max_pwr = float(np.max(seg_powers)) if len(seg_powers) > 0 else 1.0

    for st, spwr in zip(starts, seg_powers):
        if spwr < 0.18 * max_pwr:
            continue
        seg = z_analytic[st : st + win].astype(np.complex128)
        nl = (seg ** 4) if is_qpsk else (seg ** 2)
        nl -= np.mean(nl)
        P = np.abs(np.fft.fft(nl, n=nfft)) ** 2
        p_sub = P[mask_idx]
        pk_local = int(np.argmax(p_sub))
        snr = float(p_sub[pk_local]) / (float(np.median(p_sub)) + 1e-18)
        if snr > 25.0:
            idx = int(mask_idx[pk_local])
            im1 = (idx - 1) % nfft
            ip1 = (idx + 1) % nfft
            y0 = math.log(float(P[im1]) + 1e-30)
            y1 = math.log(float(P[idx]) + 1e-30)
            y2 = math.log(float(P[ip1]) + 1e-30)
            denom = y0 - 2.0 * y1 + y2
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) if abs(denom) > 1e-12 else 0.0
            t_pts.append((st + 0.5 * win) / float(fs))
            fc_pts.append(float(unwrapped_fc[idx]) + delta * df_bin)

    if not fc_pts:
        return np.full(len(z_analytic), coarse_fc, dtype=np.float64), {
            "fc_start_hz": round(coarse_fc, 2),
            "fc_end_hz": round(coarse_fc, 2),
            "doppler_span_hz": 0.0,
            "tracked_windows": 0,
        }

    fc_arr = np.array(fc_pts, dtype=np.float64)
    if len(fc_arr) >= 9:
        fc_arr = signal.medfilt(fc_arr, kernel_size=9)
    elif len(fc_arr) >= 5:
        fc_arr = signal.medfilt(fc_arr, kernel_size=5)
    if len(fc_arr) >= 11:
        wlen = min(11, (len(fc_arr) // 2) * 2 + 1)
        fc_smooth = signal.savgol_filter(fc_arr, window_length=wlen, polyorder=2)
    elif len(fc_arr) >= 3:
        fc_smooth = signal.medfilt(fc_arr, kernel_size=3)
    else:
        fc_smooth = fc_arr

    if len(t_pts) == 1 or (np.max(fc_smooth) - np.min(fc_smooth)) < 25.0:
        fc_med = float(np.median(fc_smooth))
        fc_inst = np.full(len(z_analytic), fc_med, dtype=np.float64)
    else:
        t_all = np.arange(len(z_analytic), dtype=np.float64) / float(fs)
        fc_inst = np.interp(t_all, t_pts, fc_smooth)

    return fc_inst, {
        "fc_start_hz": round(float(fc_smooth[0]), 2),
        "fc_end_hz": round(float(fc_smooth[-1]), 2),
        "doppler_span_hz": round(float(fc_smooth[-1] - fc_smooth[0]), 2),
        "tracked_windows": len(fc_pts),
    }


def sliding_rms_agc_cf32(z: np.ndarray, window_samples: int) -> np.ndarray:
    """Fast O(N) sliding-RMS AGC matching ~50-symbol time constant."""
    w = max(8, int(window_samples))
    pwr = (z.real ** 2 + z.imag ** 2).astype(np.float64)
    csum = np.cumsum(np.pad(pwr, (w, 0), mode="edge"))
    mean_pwr = (csum[w:] - csum[:-w]) / float(w)
    gain = 1.0 / np.sqrt(np.maximum(mean_pwr, 1e-10))
    return (z * gain.astype(np.float32)).astype(np.complex64)


def coherent_bpsk_qpsk_costas_demod(
    x: np.ndarray,
    fs: int,
    baud_hz: float,
    fc_hz: Optional[float] = None,
    modulation: str = "BPSK",
    rrc_alpha: float = 0.35,
    clk_bw: float = 0.045,
    costas_bw_hz: float = 55.0,
) -> Dict[str, object]:
    """
    Full coherent BPSK/QPSK + soft-DBPSK receiver chain:
      1. Analytic Hilbert transform (for real IF audio) + unaliased z_a^2 / z_a^4
         automatic carrier & LEO S-curve Doppler pre-tracking
      2. Channel lowpass + decimation / resampling so 6 <= sps <= 10
      3. Root-Raised Cosine (RRC, alpha=0.35) matched filter + 50-symbol RMS AGC
      4. C-accelerated Complex Gardner clock recovery + 2nd-order BPSK/QPSK Costas loop
    """
    if np.iscomplexobj(x):
        z_a = x.astype(np.complex64)
        if fc_hz is not None and abs(fc_hz) > 1e-3:
            t = np.arange(len(z_a), dtype=np.float64) / float(fs)
            z = (z_a * np.exp(-1j * 2.0 * math.pi * float(fc_hz) * t)).astype(np.complex64)
            dop_info = {"fc_start_hz": float(fc_hz), "fc_end_hz": float(fc_hz), "doppler_span_hz": 0.0, "tracked_windows": 1}
        else:
            z = z_a
            dop_info = {"fc_start_hz": 0.0, "fc_end_hz": 0.0, "doppler_span_hz": 0.0, "tracked_windows": 1}
    else:
        z_a = signal.hilbert(x.astype(np.float32)).astype(np.complex64)
        fc_inst, dop_info = track_unaliased_carrier_trajectory(
            z_a, fs, baud_hz=baud_hz, fc_hint_hz=fc_hz, modulation=modulation
        )
        phase_inst = 2.0 * math.pi * np.cumsum(fc_inst) / float(fs)
        z = (z_a * np.exp(-1j * phase_inst)).astype(np.complex64)

    sps_raw = fs / float(baud_hz)
    decim = max(1, int(math.floor(sps_raw / 8.0)))
    cutoff_hz = min(0.45 * (fs / decim), 1.35 * baud_hz)
    sos_lp = signal.butter(5, cutoff_hz, btype="lowpass", fs=fs, output="sos")
    z_re = signal.sosfiltfilt(sos_lp, z.real).astype(np.float32)
    z_im = signal.sosfiltfilt(sos_lp, z.imag).astype(np.float32)
    if decim > 1:
        z_re = z_re[::decim].copy()
        z_im = z_im[::decim].copy()
    fs_bb = fs / float(decim)
    sps = fs_bb / float(baud_hz)

    if sps < 6.0:
        z_up = signal.resample_poly(z_re + 1j * z_im, up=2, down=1).astype(np.complex64)
        fs_bb *= 2.0
        sps = fs_bb / float(baud_hz)
    else:
        z_up = (z_re + 1j * z_im).astype(np.complex64)

    rrc = design_rrc_taps(sps=sps, alpha=rrc_alpha, span_symbols=11)
    z_mf = (
        signal.fftconvolve(z_up.real, rrc, mode="same")
        + 1j * signal.fftconvolve(z_up.imag, rrc, mode="same")
    ).astype(np.complex64)

    z_agc = sliding_rms_agc_cf32(z_mf, window_samples=int(round(50.0 * sps)))

    in_re = np.ascontiguousarray(z_agc.real, dtype=np.float32)
    in_im = np.ascontiguousarray(z_agc.imag, dtype=np.float32)
    max_syms = int(len(in_re) / (sps * 0.95)) + 64
    out_i = np.empty(max_syms, dtype=np.float32)
    out_q = np.empty(max_syms, dtype=np.float32)
    out_diff = np.empty(max_syms, dtype=np.float32)

    order = 4 if modulation.upper() == "QPSK" else 2
    costas_bw_rad = 2.0 * math.pi * float(costas_bw_hz) / float(baud_hz)

    n_syms = _LIB.gardner_costas_sync_cf32(
        in_re.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        in_im.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        len(in_re),
        float(sps),
        float(clk_bw),
        float(costas_bw_rad),
        int(order),
        out_i.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_diff.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        max_syms,
    )

    soft_i = out_i[:n_syms].copy()
    soft_q = out_q[:n_syms].copy()
    soft_dbpsk = out_diff[:n_syms].copy()

    iq_ratio_db = 10.0 * math.log10(
        (float(np.mean(soft_i ** 2)) + 1e-12) / (float(np.mean(soft_q ** 2)) + 1e-12)
    )

    soft_i /= np.std(soft_i) + 1e-8
    soft_q /= np.std(soft_q) + 1e-8
    soft_dbpsk /= np.std(soft_dbpsk) + 1e-8

    return {
        "fc_est_hz": dop_info["fc_start_hz"],
        "doppler_track": dop_info,
        "baud_hz": float(baud_hz),
        "n_symbols": int(n_syms),
        "costas_iq_ratio_db": round(iq_ratio_db, 2),
        "soft_i": soft_i,
        "soft_q": soft_q,
        "soft_dbpsk": soft_dbpsk,
    }


def afsk_subcarrier_demod(
    x: np.ndarray,
    fs: int,
    baud_hz: float = 4800.0,
    af_carrier_hz: float = 3600.0,
    deviation_hz: float = -1200.0,
    clk_bw: float = 0.035,
) -> np.ndarray:
    """
    Matched MSK / Sub-carrier AFSK demodulator (e.g., D-SAT 4800 bps AFSK at fc=3600 Hz, dev=-1200 Hz).
    Uses anti-foldover complex baseband passband (bw = min(0.82*af_carrier, abs(dev) + 0.38*baud))
    to prevent negative-frequency self-image interference across 0 Hz!
    """
    t = np.arange(len(x), dtype=np.float64) / float(fs)
    z = (2.0 * x.astype(np.float32) * np.exp(-1j * 2.0 * math.pi * af_carrier_hz * t)).astype(
        np.complex64
    )
    # Keep passband strictly below af_carrier_hz so negative-frequency image never folds in!
    bw_hz = min(0.84 * af_carrier_hz, abs(deviation_hz) + 0.38 * baud_hz)
    sos_lp = signal.butter(6, bw_hz, btype="lowpass", fs=fs, output="sos")
    z = (
        signal.sosfiltfilt(sos_lp, z.real) + 1j * signal.sosfiltfilt(sos_lp, z.imag)
    ).astype(np.complex64)

    demod = np.angle(z[1:] * np.conj(z[:-1])).astype(np.float32)
    if deviation_hz < 0:
        demod = -demod

    sps = fs / float(baud_hz)
    box_len = max(2, int(round(sps)))
    mf = np.convolve(demod, np.ones(box_len, dtype=np.float32) / box_len, mode="same")

    dc_win = max(16, int(round(64 * sps)))
    csum = np.cumsum(np.pad(mf.astype(np.float64), (dc_win, 0), mode="edge"))
    mf = (mf - (csum[dc_win:] - csum[:-dc_win]) / float(dc_win)).astype(np.float32)

    z_fsk = sliding_rms_agc_cf32(mf.astype(np.complex64), window_samples=int(round(50.0 * sps)))
    in_re = np.ascontiguousarray(z_fsk.real, dtype=np.float32)
    in_im = np.zeros_like(in_re)
    max_syms = int(len(in_re) / (sps * 0.95)) + 64
    out_i = np.empty(max_syms, dtype=np.float32)
    n_syms = _LIB.gardner_costas_sync_cf32(
        in_re.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        in_im.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        len(in_re),
        float(sps),
        float(clk_bw),
        0.0,
        2,
        out_i.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        None,
        None,
        max_syms,
    )
    syms = out_i[:n_syms].copy()
    syms /= np.std(syms) + 1e-8
    return syms


# ==============================================================================
# Core FEC Wrappers: Soft Viterbi, CCSDS Descrambler, RS(255,223) & KISS
# ==============================================================================

def viterbi_decode_soft(
    soft_syms: np.ndarray,
    polys: Tuple[int, int] = (79, -109),
    terminated: bool = False,
) -> Tuple[np.ndarray, float]:
    n_bits = len(soft_syms) // 2
    if n_bits <= 0:
        return np.empty(0, dtype=np.uint8), -1e30
    arr = np.ascontiguousarray(soft_syms[: 2 * n_bits], dtype=np.float32)
    out = np.empty(n_bits, dtype=np.uint8)
    s_start = 0 if terminated else -1
    s_end = 0 if terminated else -1
    metric = float(
        _LIB.viterbi_k7_soft(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(n_bits),
            int(polys[0]),
            int(polys[1]),
            int(s_start),
            int(s_end),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
    )
    if terminated and n_bits > 6:
        return out[:-6].copy(), metric
    return out, metric


def ccsds_descramble(data: bytes) -> bytes:
    buf = np.frombuffer(data, dtype=np.uint8).copy()
    _LIB.ccsds_descramble_bytes(buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(buf))
    return buf.tobytes()


def rs_decode_ccsds(
    codeword: bytes, interleave: int = 1, dual_basis: bool = True
) -> Tuple[Optional[bytes], int, List[int]]:
    """
    Decode (possibly shortened & interleaved) CCSDS RS(255,223) codeword.
    Mathematically verifies zero post-correction syndrome across all 32 roots per branch.
    """
    total_len = len(codeword)
    if interleave <= 0 or total_len % interleave != 0:
        return None, -1, []
    sub_len = total_len // interleave
    if sub_len < 33 or sub_len > 255:
        return None, -1, []
    out_len = total_len - 32 * interleave
    inp = np.frombuffer(codeword, dtype=np.uint8)
    out = np.empty(out_len, dtype=np.uint8)
    branch_errs = (ctypes.c_int * interleave)()
    res = _LIB.decode_rs_interleaved(
        inp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(total_len),
        int(interleave),
        1 if dual_basis else 0,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        branch_errs,
    )
    if res < 0:
        return None, -1, []
    return out.tobytes(), int(res), [int(branch_errs[i]) for i in range(interleave)]


# Precompute GF(2^8) tables for CCSDS x^8 + x^7 + x^2 + x + 1 (0x187) Forney Errors+Erasures GMD decoding
_CCSDS_EXP = [0] * 512
_CCSDS_LOG = [0] * 256
_x_gf = 1
for _i_gf in range(255):
    _CCSDS_EXP[_i_gf] = _x_gf
    _CCSDS_LOG[_x_gf] = _i_gf
    _x_gf <<= 1
    if _x_gf & 0x100:
        _x_gf ^= 0x187
for _i_gf in range(255, 512):
    _CCSDS_EXP[_i_gf] = _CCSDS_EXP[_i_gf - 255]


def _ccsds_mul(a: int, b: int) -> int:
    return 0 if (a == 0 or b == 0) else _CCSDS_EXP[_CCSDS_LOG[a] + _CCSDS_LOG[b]]


def _ccsds_div(a: int, b: int) -> int:
    return 0 if a == 0 else _CCSDS_EXP[(_CCSDS_LOG[a] - _CCSDS_LOG[b]) % 255]


def _ccsds_poly_mul(p: List[int], q: List[int]) -> List[int]:
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                if b:
                    out[i + j] ^= _ccsds_mul(a, b)
    return out


def _ccsds_poly_eval_asc(poly: List[int], x: int) -> int:
    res = 0
    xp = 1
    for c in poly:
        if c:
            res ^= _ccsds_mul(c, xp)
        xp = _ccsds_mul(xp, x)
    return res


def rs255_ccsds_decode_erasures(
    codeword_conv: bytes, erasure_positions: List[int]
) -> Tuple[Optional[bytes], int, bool]:
    """
    Exact CCSDS RS(255,223) Errors-AND-Erasures (`e + 2v <= 32`) Forney GMD decoder
    in conventional basis (field 0x187, generator root alpha^11, FCR = 112).
    Extends correction capability beyond the `t=16` hard-decision limit up to `32` erased bytes
    using soft channel symbol reliabilities, verified by an explicit 32-root post-correction check.
    """
    n_sh = len(codeword_conv)
    if n_sh < 33 or n_sh > 255 or len(erasure_positions) > 32:
        return None, -1, False
    pad = 255 - n_sh
    cw = [0] * pad + list(codeword_conv)
    eras = sorted({pad + int(p) for p in erasure_positions if 0 <= int(p) < n_sh})
    if len(eras) > 32:
        return None, -1, False

    syn = [0] * 32
    all_zero = True
    for j in range(32):
        r_val = _CCSDS_EXP[(11 * (112 + j)) % 255]
        acc = 0
        for b in cw:
            acc = _ccsds_mul(acc, r_val) ^ b
        syn[j] = acc
        if acc != 0:
            all_zero = False
    if all_zero:
        return bytes(cw[pad : 255 - 32]), 0, True

    gamma = [1]
    for pos in eras:
        xi = _CCSDS_EXP[(11 * (254 - pos)) % 255]
        gamma = _ccsds_poly_mul(gamma, [1, xi])

    E = len(eras)
    # Modified Forney syndromes T_j = (Gamma(x) * S(x))_{j + E} for j = 0 .. 31 - E
    full_gs = _ccsds_poly_mul(gamma, syn)
    T_syn = full_gs[E:32]

    # Standard Berlekamp-Massey over T_syn to find unknown error locator sigma(x)
    C = [1] + [0] * 32
    B = [1] + [0] * 32
    L = 0
    m_step = 1
    b_prev = 1
    for n in range(len(T_syn)):
        d = T_syn[n]
        for i in range(1, L + 1):
            d ^= _ccsds_mul(C[i], T_syn[n - i])
        if d == 0:
            m_step += 1
        else:
            T_old = C[:]
            coef = _ccsds_div(d, b_prev)
            for i in range(32 - m_step + 1):
                if B[i] != 0:
                    C[i + m_step] ^= _ccsds_mul(coef, B[i])
            if 2 * L <= n:
                L = n + 1 - L
                B = T_old
                b_prev = d
                m_step = 1
            else:
                m_step += 1
    if E + 2 * L > 32:
        return None, -1, False

    lam = _ccsds_poly_mul(gamma, C[: L + 1])
    deg_lam = len(lam) - 1
    while deg_lam > 0 and lam[deg_lam] == 0:
        deg_lam -= 1
    lam = lam[: deg_lam + 1]

    err_pos = []
    for pos in range(255):
        xi_inv = _CCSDS_EXP[(255 - ((11 * (254 - pos)) % 255)) % 255]
        if _ccsds_poly_eval_asc(lam, xi_inv) == 0:
            err_pos.append(pos)
    if len(err_pos) != deg_lam or any(p < pad for p in err_pos):
        return None, -1, False

    omega = _ccsds_poly_mul(syn, lam)[:32]
    lam_deriv = [lam[i] if (i & 1) else 0 for i in range(1, len(lam))]
    for pos in err_pos:
        xi_exp = (11 * (254 - pos)) % 255
        xi_inv = _CCSDS_EXP[(255 - xi_exp) % 255]
        num = _ccsds_poly_eval_asc(omega, xi_inv)
        den = 0
        xp = 1
        for c in lam_deriv:
            if c:
                den ^= _ccsds_mul(c, xp)
            xp = _ccsds_mul(xp, xi_inv)
        if den == 0:
            return None, -1, False
        fcr_factor = _CCSDS_EXP[((255 - xi_exp) * 111) % 255]
        cw[pos] ^= _ccsds_mul(fcr_factor, _ccsds_div(num, den))

    for j in range(32):
        r_val = _CCSDS_EXP[(11 * (112 + j)) % 255]
        acc = 0
        for b in cw:
            acc = _ccsds_mul(acc, r_val) ^ b
        if acc != 0:
            return None, -1, False

    return bytes(cw[pad : 255 - 32]), len(err_pos), True


def pack_bits_msb(bits: np.ndarray) -> bytes:
    n_bytes = len(bits) // 8
    return np.packbits(bits[: n_bytes * 8]).tobytes()


def find_sync_positions(
    bits: np.ndarray, sync_bits: np.ndarray, max_errors: int
) -> List[Tuple[int, int]]:
    L = len(sync_bits)
    if len(bits) < L:
        return []
    b_pm = np.where(bits == 1, 1, -1).astype(np.int16)
    s_pm = np.where(sync_bits == 1, 1, -1).astype(np.int16)
    corr = np.correlate(b_pm, s_pm, mode="valid")
    min_corr = L - 2 * max_errors
    hits = np.where(corr >= min_corr)[0]
    return [(int(idx), int((L - int(corr[idx])) // 2)) for idx in hits.tolist()]


def extract_kiss_frames(stream: bytes, has_control_byte: bool = False) -> List[bytes]:
    frames = []
    cur = bytearray()
    in_frame = False
    esc = False
    for b in stream:
        if b == 0xC0:
            if in_frame and len(cur) > (1 if has_control_byte else 0):
                payload = bytes(cur[1:]) if has_control_byte else bytes(cur)
                if len(payload) > 0:
                    frames.append(payload)
            cur.clear()
            in_frame = True
            esc = False
        elif in_frame:
            if esc:
                if b == 0xDC:
                    cur.append(0xC0)
                elif b == 0xDD:
                    cur.append(0xDB)
                else:
                    cur.append(b)
                esc = False
            elif b == 0xDB:
                esc = True
            else:
                cur.append(b)
    return frames


# ==============================================================================
# 1. AO-40 / FUNcube-1 5,200-Symbol Concatenated Decoder & Calibrated Parser
# ==============================================================================

def parse_funcube_telemetry_summary(payload_256: bytes) -> Dict[str, object]:
    """
    Calibrated FUNcube-1 (AO-73 / FC1FM) 256-byte telemetry parser matching EPSFC1.
    Ref: FUNcube-1 Telemetry Specification & gr-satellites python/telemetry/funcube.py.
    """
    if len(payload_256) != 256:
        return {}
    b0 = payload_256[0]
    satid_raw = (b0 >> 6) & 0x03
    ftype_raw = b0 & 0x3F
    satid_map = {0: "FC1EM", 1: "FC2", 2: "FC1FM (AO-73 / FUNcube-1)", 3: "extended"}
    frametype_names = [
        "WO1", "WO2", "WO3", "WO4", "WO5", "WO6", "WO7", "WO8",
        "WO9", "WO10", "WO11", "WO12", "HR1", "FM1", "FM2", "FM3",
        "HR2", "FM4", "FM5", "FM6", "HR3", "FM7", "FM8", "FM9",
    ]
    ftype_str = frametype_names[ftype_raw] if ftype_raw < len(frametype_names) else f"TYPE_{ftype_raw}"

    rt_bits = "".join(f"{b:08b}" for b in payload_256[1:56])
    pos = 0

    def get_u(nb: int) -> int:
        nonlocal pos
        val = int(rt_bits[pos : pos + nb], 2)
        pos += nb
        return val

    # EPSFC1 (16-bit fields for FC1EM/FC1FM/FC2):
    vp1_mv, vp2_mv, vp3_mv = get_u(16), get_u(16), get_u(16)
    iphoto_ma = get_u(16)
    vbat_mv = get_u(16)
    isys_ma = get_u(16)
    reboot_count = get_u(16)
    eps_sw_errors = get_u(16)
    t_boost_c = [get_u(8), get_u(8), get_u(8)]
    t_bat_c = get_u(8)
    latchup_5v = get_u(8)
    latchup_3v3 = get_u(8)
    reset_cause = get_u(8)
    mppt_mode = get_u(8)

    return {
        "satid": satid_map.get(satid_raw, f"unknown({satid_raw})"),
        "frame_type": ftype_str,
        "solar_panels_mv": [vp1_mv, vp2_mv, vp3_mv],
        "total_photo_current_ma": iphoto_ma,
        "battery_voltage_mv": vbat_mv,
        "system_current_ma": isys_ma,
        "eps_reboot_count": reboot_count,
        "eps_sw_errors": eps_sw_errors,
        "boost_converter_temps_c": t_boost_c,
        "battery_temp_c": t_bat_c,
        "latchup_5v_3v3": [latchup_5v, latchup_3v3],
        "reset_cause": reset_cause,
        "mppt_mode": mppt_mode,
    }


AO40_FRAME_SYMBOLS = 5200
AO40_MAX_EDGE_ERASURES = AO40_FRAME_SYMBOLS // 8
AO40_MIN_OBSERVED_SYMBOLS = AO40_FRAME_SYMBOLS - AO40_MAX_EDGE_ERASURES


def decode_ao40_funcube(
    soft_syms: np.ndarray,
    sync_threshold: int = 10,
    stream_label: str = "DBPSK",
) -> List[Dict[str, object]]:
    frames = []
    soft_syms = np.asarray(soft_syms, dtype=np.float32)
    n_symbols = len(soft_syms)
    if n_symbols < AO40_MIN_OBSERVED_SYMBOLS:
        return frames

    seen_payloads = set()
    frame_len = AO40_FRAME_SYMBOLS
    idx_all = np.arange(frame_len, dtype=np.int32)
    deint_map = (80 * (idx_all % 65) + (idx_all // 65))[65 : 65 + 5132]
    sync_offsets = 80 * np.arange(len(AO40_SYNC_PM))

    def decode_candidate(block, start, polarity, sync_errors, leading=0, trailing=0):
        code_symbols = block[deint_map]
        for weighting in ("linear", "squared"):
            # Retry failed frames with less weight on low-amplitude differential
            # decisions. Both RS branches must still validate the entire payload.
            weighted = code_symbols if weighting == "linear" else code_symbols * np.abs(code_symbols)
            dec_bits, vit_metric = viterbi_decode_soft(weighted, polys=(79, -109), terminated=True)
            if len(dec_bits) != 2560:
                return
            payload, rs_errs, branch_errs = rs_decode_ccsds(
                ccsds_descramble(pack_bits_msb(dec_bits)), interleave=2, dual_basis=False
            )
            if payload is not None:
                break
        else:
            return
        if payload in seen_payloads:
            return

        seen_payloads.add(payload)
        sync_z = float(np.dot(block[sync_offsets], AO40_SYNC_PM)) / (
            (float(np.std(block)) + 1e-12) * math.sqrt(len(sync_offsets))
        )
        frame = {
            "protocol": "AO-40_Concatenated_FEC (80x65 Deinterleaver + K=7 Viterbi + Dual RS(160,128))",
            "demod_branch": f"{stream_label}_{polarity}",
            "symbol_offset": start,
            "sync_hamming_errors": sync_errors,
            "sync_z_score": round(sync_z, 2),
            "viterbi_metric": round(vit_metric, 2),
            "rs_zero_syndrome_verified": True,
            "rs_total_byte_errors_corrected": rs_errs,
            "rs_branch_errors": branch_errs,
            "payload_length_bytes": len(payload),
            "payload_hex": payload.hex(),
            "telemetry": parse_funcube_telemetry_summary(payload),
        }
        if weighting == "squared":
            frame["reliability_weighting"] = weighting
        if leading or trailing:
            frame.update(missing_leading_symbols=leading, missing_trailing_symbols=trailing)
        frames.append(frame)

    polarities = ((1.0, "normal"), (-1.0, "inverted"))
    n_valid_blocks = n_symbols - frame_len + 1
    if n_valid_blocks > 0:
        ao40_ker = np.zeros(sync_offsets[-1] + 1, dtype=np.float32)
        ao40_ker[sync_offsets] = AO40_SYNC_PM
        for pol_sign, pol_name in polarities:
            s_pol = pol_sign * soft_syms
            hard_pm = np.where(s_pol >= 0.0, 1.0, -1.0).astype(np.float32)
            dots = signal.fftconvolve(hard_pm, ao40_ker[::-1], mode="valid")[:n_valid_blocks]
            min_dot = 65 - 2 * sync_threshold - 0.1
            cand_indices = np.where(dots >= min_dot)[0]

            i_ptr = 0
            while i_ptr < len(cand_indices):
                pos = int(cand_indices[i_ptr])
                best_pos = pos
                while i_ptr + 1 < len(cand_indices) and int(cand_indices[i_ptr + 1]) <= pos + 8:
                    i_ptr += 1
                    next_pos = int(cand_indices[i_ptr])
                    if dots[next_pos] > dots[best_pos]:
                        best_pos = next_pos
                i_ptr += 1
                sync_errors = (65 - int(round(float(dots[best_pos])))) // 2
                decode_candidate(s_pol[best_pos : best_pos + frame_len], best_pos, pol_name, sync_errors)

    # Only score starts for which some symbols fall outside the recording.
    # The two ranges are disjoint even when one short recording clips both ends.
    starts = np.r_[np.arange(-AO40_MAX_EDGE_ERASURES, 0),
                   np.arange(max(0, n_valid_blocks), n_symbols - AO40_MIN_OBSERVED_SYMBOLS + 1)]
    sync_positions = starts[:, None] + sync_offsets
    observed = (sync_positions >= 0) & (sync_positions < n_symbols)
    sync_symbols = soft_syms[np.clip(sync_positions, 0, n_symbols - 1)]
    for pol_sign, pol_name in polarities:
        mismatches = (pol_sign * sync_symbols >= 0) != (AO40_SYNC_PM > 0)
        errors = np.count_nonzero(mismatches & observed, axis=1)
        for i in np.flatnonzero(errors <= sync_threshold):
            start = int(starts[i])
            leading = max(0, -start)
            trailing = max(0, start + frame_len - n_symbols)
            # Zero Viterbi weight for missing symbols, with no padding of the full recording.
            block = np.zeros(frame_len, dtype=np.float32)
            block[leading : frame_len - trailing] = (
                pol_sign * soft_syms[start + leading : start + frame_len - trailing]
            )
            decode_candidate(block, start, pol_name, int(errors[i]), leading, trailing)
    return frames


# ==============================================================================
# 2. General CCSDS Concatenated Deframer (BPSK / QPSK + All Phase/Swap States)
# ==============================================================================

def _enumerate_symbol_pair_branches(
    soft_i: np.ndarray,
    soft_q: Optional[np.ndarray],
    modulation: str,
    convolutional_modes: Tuple[str, ...],
) -> List[Tuple[str, np.ndarray, Tuple[int, int]]]:
    branches = []
    if modulation.upper() == "QPSK" and soft_q is not None:
        n = min(len(soft_i), len(soft_q))
        qpsk_transforms = [
            ("QPSK_0deg", soft_i[:n], soft_q[:n]),
            ("QPSK_90deg", -soft_q[:n], soft_i[:n]),
            ("QPSK_IQswap_0deg", soft_q[:n], soft_i[:n]),
            ("QPSK_IQswap_90deg", -soft_i[:n], soft_q[:n]),
        ]
        for label, a, b in qpsk_transforms:
            interleaved = np.empty(2 * n, dtype=np.float32)
            interleaved[0::2] = a
            interleaved[1::2] = b
            for c_name in convolutional_modes:
                branches.append((f"{label}_{c_name}", interleaved, CONV_POLYS[c_name]))
    else:
        for offset in (0, 1):
            sub = soft_i[offset:]
            n_even = (len(sub) // 2) * 2
            sub = sub[:n_even]
            for c_name in convolutional_modes:
                branches.append((f"BPSK_off{offset}_{c_name}", sub, CONV_POLYS[c_name]))
    return branches


def decode_ccsds_concatenated(
    soft_i: np.ndarray,
    soft_q: Optional[np.ndarray] = None,
    frame_size: int = 223,
    rs_interleaving: int = 1,
    rs_basis: str = "dual",
    precoding: Optional[str] = None,
    scrambler: str = "CCSDS",
    convolutional_modes: Tuple[str, ...] = ("CCSDS",),
    sync_threshold: int = 4,
    modulation: str = "BPSK",
) -> List[Dict[str, object]]:
    codeword_bytes = frame_size + 32 * rs_interleaving
    codeword_bits = codeword_bytes * 8
    dual = rs_basis.lower() == "dual"

    precoding_list = [None, "differential"] if precoding == "auto" else [precoding]
    branches = _enumerate_symbol_pair_branches(soft_i, soft_q, modulation, convolutional_modes)

    recovered: List[Dict[str, object]] = []
    seen_pos_payload = set()

    for branch_name, sym_stream, polys in branches:
        vit_bits, _ = viterbi_decode_soft(sym_stream, polys=polys, terminated=False)
        if len(vit_bits) < 32 + codeword_bits:
            continue

        for prec in precoding_list:
            if prec == "differential":
                cand_streams = [("diff", (vit_bits[1:] ^ vit_bits[:-1]).astype(np.uint8))]
            else:
                cand_streams = [
                    ("coherent_0deg", vit_bits),
                    ("coherent_180deg", (1 ^ vit_bits).astype(np.uint8)),
                ]

            for pol_tag, bit_stream in cand_streams:
                hits = find_sync_positions(bit_stream, CCSDS_ASM_BITS, max_errors=sync_threshold)
                for bit_pos, asm_errs in hits:
                    start = bit_pos + 32
                    end = start + codeword_bits
                    if end > len(bit_stream):
                        continue
                    raw_bytes = pack_bits_msb(bit_stream[start:end])
                    descr = ccsds_descramble(raw_bytes) if scrambler == "CCSDS" else raw_bytes
                    payload, rs_errs, br_errs = rs_decode_ccsds(
                        descr, interleave=rs_interleaving, dual_basis=dual
                    )
                    if payload is not None:
                        approx_sym = (2 * bit_pos) // 64
                        dedup_key = (approx_sym, payload)
                        if dedup_key in seen_pos_payload:
                            continue
                        seen_pos_payload.add(dedup_key)
                        recovered.append({
                            "protocol": f"CCSDS_Concatenated_RS({255 - (223 - frame_size // rs_interleaving)},{frame_size // rs_interleaving})x{rs_interleaving}",
                            "branch": f"{branch_name}_{pol_tag}",
                            "bit_offset": bit_pos,
                            "asm_hamming_errors": asm_errs,
                            "rs_basis": rs_basis,
                            "rs_zero_syndrome_verified": True,
                            "rs_total_byte_errors_corrected": rs_errs,
                            "rs_branch_errors": br_errs,
                            "payload_length_bytes": len(payload),
                            "payload_bytes": payload,
                        })

    recovered.sort(key=lambda d: d["bit_offset"])
    return recovered


# ==============================================================================
# 3. BY70-1 / LilacSat-1 CSP Packet Parser & LilacSat-1 TDM Lattice Decoder
# ==============================================================================

def parse_hit_csp_packet(kp: bytes) -> Optional[Dict[str, object]]:
    """
    Parse Harbin Institute of Technology (BY70-1 / LilacSat-1) KISS-encapsulated CSP frame:
      [0:4]   CSP header (big-endian bitfields: prio:2, src:5, dst:5, dport:6, sport:6, flags:8)
      [4:-8]  Payload:
                - dst == 5: Spacecraft housekeeping beacon (0xAAA1 LilacSat1Tlm, 0x1AA1 Hk_OBC,
                            0x1CA1 Hk_STM32, 0x1EA1 Hk_EPS, etc.)
                - dst == 6: Onboard camera SSDTV JPEG chunk:
                            file_id(u32le), flag(i8), filesize(u24le), offset(u24le), data(bytes)
      [-8:-4] packet_count (u32le)
      [-4:]   Hardware packet check word (u32le)
    """
    if len(kp) < 12:
        return None
    hdr = struct.unpack(">I", kp[:4])[0]
    src = (hdr >> 25) & 0x1F
    dst = (hdr >> 20) & 0x1F
    dport = (hdr >> 14) & 0x3F
    sport = (hdr >> 8) & 0x3F
    pkt_cnt = struct.unpack("<I", kp[-8:-4])[0]
    hw_chk = struct.unpack("<I", kp[-4:])[0]
    body = kp[4:-8]

    info: Dict[str, object] = {
        "csp_src": src,
        "csp_dst": dst,
        "csp_dport": dport,
        "csp_sport": sport,
        "packet_count": pkt_cnt,
        "hw_check_hex": f"0x{hw_chk:08x}",
        "length_bytes": len(kp),
    }

    if dst == 6 and len(body) >= 12:
        fid = struct.unpack("<I", body[0:4])[0]
        flag = struct.unpack("<b", body[4:5])[0]
        fsize = int.from_bytes(body[5:8], "little")
        offset = int.from_bytes(body[8:11], "little")
        chunk_data = body[11:]
        if 0 < fsize <= 200_000 and 0 <= offset < fsize and 1 <= len(chunk_data) <= 64:
            info["type"] = "camera_ssdtv_chunk"
            info["camera"] = {
                "file_id": fid,
                "flag": flag,
                "filesize": fsize,
                "offset": offset,
                "chunk_len": len(chunk_data),
                "data": chunk_data,
            }
            return info
        return None

    if dst == 5 and len(body) >= 2:
        tag = body[:2]
        tlm_summary: Dict[str, object] = {"beacon_magic": f"0x{tag.hex()}"}
        if tag == b"\xaa\xa1" and len(body) >= 56:
            # LilacSat1Tlm: obc_year at byte 49 (u16le), followed by month, day, hour, min, sec
            yr = struct.unpack("<H", body[49:51])[0]
            mo, dy, hr, mn, sc = body[51], body[52], body[53], body[54], body[55]
            tlm_summary["subtype"] = "LilacSat1Tlm"
            tlm_summary["onboard_utc"] = f"{yr:04d}-{mo:02d}-{dy:02d}T{hr:02d}:{mn:02d}:{sc:02d}Z"
            tlm_summary["pa_temp_c"] = struct.unpack("<b", body[5:6])[0]
            tlm_summary["adcs_lon_deg"] = round(struct.unpack("<h", body[36:38])[0] / 180.0, 2)
            tlm_summary["adcs_lat_deg"] = round(struct.unpack("<h", body[38:40])[0] / 360.0, 2)
            tlm_summary["adcs_alt_km"] = round(struct.unpack("<h", body[40:42])[0] * 0.02, 1)
        elif tag == b"\x1a\xa1" and len(body) >= 48:
            yr = struct.unpack("<H", body[8:10])[0]
            mo, dy, hr, mn, sc = body[10], body[11], body[12], body[13], body[14]
            tlm_summary["subtype"] = "Hk_OBC"
            tlm_summary["onboard_utc"] = f"{yr:04d}-{mo:02d}-{dy:02d}T{hr:02d}:{mn:02d}:{sc:02d}Z"
            tlm_summary["obc_reset_count"] = struct.unpack("<H", body[40:42])[0]
        elif tag == b"\x1c\xa1" and len(body) >= 64:
            u_vbat_rx = struct.unpack("<h", body[18:20])[0] / 2000.0
            t_pa = (struct.unpack("<h", body[22:24])[0] >> 3) / 16.0
            tlm_summary["subtype"] = "Hk_STM32"
            tlm_summary["vbat_rx_v"] = round(u_vbat_rx, 3)
            tlm_summary["pa_temp_c"] = round(t_pa, 2)
        elif tag == b"\x1e\xa1":
            tlm_summary["subtype"] = "Hk_EPS"
        info["type"] = "telemetry_beacon"
        info["telemetry"] = tlm_summary
        return info

    info["type"] = "csp_other"
    return info


def decode_lilacsat1_concatenated(
    soft_i: np.ndarray,
    sync_threshold: int = 4,
) -> Dict[str, object]:
    """
    LilacSat-1 (LO-90) 9600 bps BPSK Concatenated CCSDS Decoder with 1,920-Symbol
    TDM Lattice Filtering & Flywheel Recovery:
      1. Soft-decision CCSDS K=7, r=1/2 Viterbi (polys=[79, -109]) across both symbol-pair
         alignments (offset=0, offset=1), followed by differential NRZ-M decoding.
      2. Correlate 32-bit CCSDS ASM (0x1ACFFC1D) and enforce the physical 1,920-symbol
         (960-bit) TDM frame period to reject mid-frame payload false-sync collisions
         and flywheel across up to 5 faded ASMs during antenna nulls + LOS tail.
      3. Apply 255-bit CCSDS additive derandomizer to each 116-byte TDM payload and
         demultiplex into 81-byte KISS stream chunks + 5 x 7-byte Codec2 voice frames.
      4. Reassemble KISS frames and parse validated telemetry & SSDTV camera chunks.
    """
    dbs = []
    for offset in (0, 1):
        sub = soft_i[offset:]
        sub = sub[: (len(sub) // 2) * 2]
        vit_bits, _ = viterbi_decode_soft(sub, polys=(79, -109), terminated=False)
        dbs.append((vit_bits[1:] ^ vit_bits[:-1]).astype(np.uint8))

    hits_all = []
    for offset in (0, 1):
        for bp, ae in find_sync_positions(dbs[offset], CCSDS_ASM_BITS, max_errors=sync_threshold):
            if bp + 32 + 116 * 8 <= len(dbs[offset]):
                hits_all.append((2 * bp + offset, offset, bp, ae))
    hits_all.sort()

    # Lattice-consistent TDM frame selection (period = 1,920 channel symbols = 960 Viterbi bits)
    clean_hits = []
    for h in hits_all:
        if not clean_hits:
            if h[3] <= 2:
                clean_hits.append(h)
            continue
        gap = h[0] - clean_hits[-1][0]
        if gap < 1910:
            if gap < 10 and h[3] < clean_hits[-1][3]:
                clean_hits[-1] = h
            continue
        rem = abs(gap - round(gap / 1920.0) * 1920)
        if rem <= 6 or h[3] <= 2:
            clean_hits.append(h)

    final_tdm: List[Tuple[int, int, bool]] = []
    flywheeled_count = 0
    for i, h in enumerate(clean_hits):
        final_tdm.append((h[1], h[2], False))
        if i + 1 < len(clean_hits):
            sym_gap = clean_hits[i + 1][0] - h[0]
            n_frames = int(round(sym_gap / 1920.0))
            if (
                2 <= n_frames <= 6
                and h[1] == clean_hits[i + 1][1]
                and abs(sym_gap - n_frames * 1920) <= 2
            ):
                for m in range(1, n_frames):
                    final_tdm.append((h[1], h[2] + m * 960, True))
                    flywheeled_count += 1

    if clean_hits:
        last_off, last_bp = clean_hits[-1][1], clean_hits[-1][2]
        for m in (1, 2):
            if last_bp + m * 960 + 32 + 116 * 8 <= len(dbs[last_off]):
                final_tdm.append((last_off, last_bp + m * 960, True))
                flywheeled_count += 1

    kiss_stream = bytearray()
    codec2_frames: List[bytes] = []
    for off_b, bp, _ in final_tdm:
        pkt_116 = ccsds_descramble(pack_bits_msb(dbs[off_b][bp + 32 : bp + 32 + 116 * 8]))
        c2_buf = bytearray()
        for byte_idx in range(116):
            idx_in_24 = (byte_idx + 4) % 24
            if idx_in_24 >= 17:
                c2_buf.append(pkt_116[byte_idx])
                if len(c2_buf) == 7:
                    codec2_frames.append(bytes(c2_buf))
                    c2_buf.clear()
            else:
                kiss_stream.append(pkt_116[byte_idx])

    kiss_packets = extract_kiss_frames(bytes(kiss_stream), has_control_byte=False)
    parsed_packets = []
    camera_chunks = []
    telemetry_packets = []

    for kp in kiss_packets:
        p = parse_hit_csp_packet(kp)
        if p is not None:
            parsed_packets.append(p)
            if p["type"] == "camera_ssdtv_chunk":
                camera_chunks.append(p["camera"])
            elif p["type"] == "telemetry_beacon":
                telemetry_packets.append(p["telemetry"])

    return {
        "protocol": "LilacSat-1_CCSDS_Viterbi_ASM_1920symLattice_TDM_KISS_CSP",
        "tdm_asm_locked_frames": len(clean_hits),
        "tdm_flywheel_bridged_frames": flywheeled_count,
        "tdm_total_frames": len(final_tdm),
        "codec2_voice_frames_7b": len(codec2_frames),
        "kiss_frames_extracted": len(kiss_packets),
        "valid_csp_packets": len(parsed_packets),
        "camera_chunks": camera_chunks,
        "telemetry_beacons": telemetry_packets,
    }


# ==============================================================================
# 4. GomSpace NanoCom U482C Concatenated Decoder (Golay24 + Soft Viterbi + RS)
# ==============================================================================

def decode_gomspace_u482c(
    soft_syms: np.ndarray,
    sync_threshold: int = 5,
) -> List[Dict[str, object]]:
    recovered = []
    seen = set()

    for pol_sign, pol_name in ((1.0, "normal"), (-1.0, "inverted")):
        s_pol = (pol_sign * soft_syms).astype(np.float32)
        hard_bits = (s_pol >= 0.0).astype(np.uint8)
        hits = find_sync_positions(hard_bits, U482C_ASM_BITS, max_errors=sync_threshold)

        for bit_pos, asm_errs in hits:
            hdr_start = bit_pos + 32
            if hdr_start + 24 > len(hard_bits):
                continue
            hdr_bytes = pack_bits_msb(hard_bits[hdr_start : hdr_start + 24])
            golay_val = ctypes.c_uint32(
                (hdr_bytes[0] << 16) | (hdr_bytes[1] << 8) | hdr_bytes[2]
            )
            golay_errs = _LIB.decode_golay24_word(ctypes.byref(golay_val))
            if golay_errs < 0:
                continue

            lf = int(golay_val.value) & 0xFFF
            frame_len = lf & 0xFF
            viterbi_flag = bool(lf & 0x100)
            scrambler_flag = bool(lf & 0x200)
            rs_flag = bool(lf & 0x400)

            pkt_sym_start = hdr_start + 24
            if pkt_sym_start + frame_len * 8 > len(s_pol):
                continue

            if viterbi_flag:
                rx_len = frame_len // 2 - 1
                if rx_len <= (32 if rs_flag else 4):
                    continue
                n_trellis_bits = rx_len * 8 + 6
                if pkt_sym_start + 2 * n_trellis_bits > len(s_pol):
                    continue
                dec_bits, vit_metric = viterbi_decode_soft(
                    s_pol[pkt_sym_start : pkt_sym_start + 2 * n_trellis_bits],
                    polys=(109, 79),
                    terminated=True,
                )
                pkt_bytes = pack_bits_msb(dec_bits[: rx_len * 8])
            else:
                rx_len = frame_len
                vit_metric = 0.0
                pkt_bytes = pack_bits_msb(hard_bits[pkt_sym_start : pkt_sym_start + rx_len * 8])

            if scrambler_flag:
                pkt_bytes = ccsds_descramble(pkt_bytes)

            rs_errs = 0
            if rs_flag:
                payload, rs_errs, _ = rs_decode_ccsds(pkt_bytes, interleave=1, dual_basis=False)
                if payload is None:
                    continue
            else:
                ok_crc, _ = verify_csp_crc32c(pkt_bytes)
                if not ok_crc:
                    continue
                payload = pkt_bytes

            dedup_key = (bit_pos // 32, payload)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            hdr_u32 = struct.unpack(">I", payload[:4])[0] if len(payload) >= 4 else 0
            recovered.append({
                "protocol": "GomSpace_U482C_Concatenated (Golay24 + K=7 Soft Viterbi + CCSDS + RS(255,223))",
                "polarity": pol_name,
                "bit_offset": bit_pos,
                "asm_hamming_errors": asm_errs,
                "golay_bit_errors": int(golay_errs),
                "flags": {
                    "viterbi": viterbi_flag,
                    "scrambler": scrambler_flag,
                    "rs": rs_flag,
                },
                "viterbi_metric": round(vit_metric, 2),
                "rs_zero_syndrome_verified": rs_flag,
                "rs_total_byte_errors_corrected": rs_errs,
                "csp_src": (hdr_u32 >> 25) & 0x1F if len(payload) >= 4 else None,
                "csp_dst": (hdr_u32 >> 20) & 0x1F if len(payload) >= 4 else None,
                "csp_dst_port": (hdr_u32 >> 14) & 0x3F if len(payload) >= 4 else None,
                "payload_length_bytes": len(payload),
                "payload_bytes": payload,
            })

    recovered.sort(key=lambda d: d["bit_offset"])
    return recovered


# ==============================================================================
# Verification Suite Across All Four Reference Satellite Recordings
# ==============================================================================

def verify_all_wave1_samples(samples_dir: Path) -> Dict[str, object]:
    summary: Dict[str, object] = {}

    # 1. AO-73 (FUNcube-1) 1200 bps DBPSK AO-40 Concatenated FEC (zero hints!)
    ao73_path = samples_dir / "ao73_bpsk.wav"
    if ao73_path.exists():
        x, fs = load_wav_signal(str(ao73_path))
        dem = coherent_bpsk_qpsk_costas_demod(x, fs, baud_hz=1200.0, clk_bw=0.005, costas_bw_hz=30.0)
        from .funcube import funcube_soft_symbols
        ao_frames = decode_ao40_funcube(funcube_soft_symbols(x, fs), sync_threshold=13, stream_label="DBPSK")
        if not ao_frames:
            ao_frames = decode_ao40_funcube(dem["soft_i"], sync_threshold=10, stream_label="CoherentBPSK")
        summary["ao73_bpsk.wav"] = {
            "doppler_track": dem["doppler_track"],
            "costas_iq_ratio_db": dem["costas_iq_ratio_db"],
            "frames_recovered": len(ao_frames),
            "rs_zero_syndrome_all": all(f["rs_zero_syndrome_verified"] for f in ao_frames) and len(ao_frames) > 0,
            "rs_byte_errors_corrected": sum(f["rs_total_byte_errors_corrected"] for f in ao_frames),
            "frames": ao_frames,
        }

    # 2. BY70-1 9600 bps BPSK Concatenated CCSDS (Viterbi + ASM + CCSDS + RS(146,114) + KISS + CSP)
    by701_path = samples_dir / "by701.wav"
    if by701_path.exists():
        x, fs = load_wav_signal(str(by701_path))
        dem = coherent_bpsk_qpsk_costas_demod(x, fs, baud_hz=9600.0, costas_bw_hz=60.0)
        rs_frames = decode_ccsds_concatenated(
            dem["soft_i"],
            frame_size=114,
            rs_interleaving=1,
            rs_basis="conventional",
            precoding="differential",
            scrambler="CCSDS",
            convolutional_modes=("CCSDS",),
            sync_threshold=4,
        )
        kiss_stream = b"".join(f["payload_bytes"] for f in rs_frames)
        kiss_pkts = extract_kiss_frames(kiss_stream, has_control_byte=False)
        parsed = [p for p in (parse_hit_csp_packet(kp) for kp in kiss_pkts) if p is not None]
        cam_pkts = [p["camera"] for p in parsed if p["type"] == "camera_ssdtv_chunk"]
        summary["by701.wav"] = {
            "doppler_track": dem["doppler_track"],
            "costas_iq_ratio_db": dem["costas_iq_ratio_db"],
            "ccsds_rs_frames_recovered": len(rs_frames),
            "rs_zero_syndrome_all": all(f["rs_zero_syndrome_verified"] for f in rs_frames) and len(rs_frames) > 0,
            "rs_byte_errors_corrected": sum(f["rs_total_byte_errors_corrected"] for f in rs_frames),
            "per_frame_rs_errors": [f["rs_total_byte_errors_corrected"] for f in rs_frames],
            "kiss_csp_packets_decoded": len(parsed),
            "camera_ssdtv_chunks_in_clip": len(cam_pkts),
            "camera_file_id": cam_pkts[0]["file_id"] if cam_pkts else None,
            "camera_announced_filesize": cam_pkts[0]["filesize"] if cam_pkts else None,
        }

    # 3. LilacSat-1 9600 bps BPSK Concatenated CCSDS Camera Downlink (full LEO Doppler S-curve!)
    lilac_path = samples_dir / "lilacsat1-image.wav"
    if lilac_path.exists():
        x, fs = load_wav_signal(str(lilac_path))
        dem = coherent_bpsk_qpsk_costas_demod(x, fs, baud_hz=9600.0, costas_bw_hz=55.0)
        lilac = decode_lilacsat1_concatenated(dem["soft_i"], sync_threshold=4)
        unique_offsets = sorted({c["offset"] for c in lilac["camera_chunks"]})
        summary["lilacsat1-image.wav"] = {
            "doppler_track": dem["doppler_track"],
            "costas_iq_ratio_db": dem["costas_iq_ratio_db"],
            "tdm_asm_locked_frames": lilac["tdm_asm_locked_frames"],
            "tdm_flywheel_bridged_frames": lilac["tdm_flywheel_bridged_frames"],
            "tdm_total_frames": lilac["tdm_total_frames"],
            "codec2_voice_frames_7b": lilac["codec2_voice_frames_7b"],
            "kiss_frames_extracted": lilac["kiss_frames_extracted"],
            "telemetry_beacons_decoded": len(lilac["telemetry_beacons"]),
            "telemetry_sample": lilac["telemetry_beacons"][:3],
            "camera_ssdtv_unique_chunks": len(unique_offsets),
            "camera_expected_chunks": 217,
            "camera_completeness_pct": round(100.0 * len(unique_offsets) / 217.0, 2),
        }

    # 4. D-SAT 4800 bps AFSK GomSpace U482C Concatenated (Golay24 + Soft Viterbi + CCSDS + RS(255,223))
    dsat_path = samples_dir / "dsat-image.wav"
    if dsat_path.exists():
        x, fs = load_wav_signal(str(dsat_path))
        syms = afsk_subcarrier_demod(x, fs, baud_hz=4800.0, af_carrier_hz=3600.0, deviation_hz=-1200.0)
        dsat_frames = decode_gomspace_u482c(syms, sync_threshold=5)
        port12 = [f for f in dsat_frames if f["csp_dst_port"] == 12]
        port30 = [f for f in dsat_frames if f["csp_dst_port"] == 30]
        ann_meta = None
        if port12:
            p = port12[0]["payload_bytes"]
            ts = struct.unpack("<i", p[4:8])[0]
            ann_meta = {
                "utc_timestamp": datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).isoformat(),
                "file_id": struct.unpack("<I", p[8:12])[0],
                "announced_jpeg_bytes": struct.unpack("<I", p[21:25])[0],
            }
        summary["dsat-image.wav"] = {
            "u482c_rs_frames_recovered": len(dsat_frames),
            "rs_zero_syndrome_all": all(f["rs_zero_syndrome_verified"] for f in dsat_frames) and len(dsat_frames) > 0,
            "rs_byte_errors_corrected": sum(f["rs_total_byte_errors_corrected"] for f in dsat_frames),
            "golay_bit_errors_corrected": sum(f["golay_bit_errors"] for f in dsat_frames),
            "image_announcement": ann_meta,
            "jpeg_chunk_frames_port30": len(port30),
        }

    return summary


if __name__ == "__main__":
    import json
    import time

    t0 = time.perf_counter()
    res = verify_all_wave1_samples(_THIS_DIR / "samples")
    dt = time.perf_counter() - t0
    print(f"Completed full 4-satellite zero-hint demodulation + concatenated FEC verification in {dt:.2f}s:")
    printable = json.loads(json.dumps(res, default=lambda o: f"<{len(o)} bytes>"))
    print(json.dumps(printable, indent=2))
