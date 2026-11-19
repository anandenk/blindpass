#!/usr/bin/env python3
"""
Python `ctypes` bindings & auto-compiler for `blindpass/native/_fastdsp.c`.
Provides 50x-200x faster C99/ARM64 Costas BPSK/QPSK carrier tracking, Mueller-Muller timing,
64-state soft-decision CCSDS/NASA K=7 Viterbi, GF(2) Berlekamp-Massey LFSR recovery, and
exhaustive multi-frame hardware CRC-16 discovery.
"""
import ctypes
import os
import platform
import shutil
import subprocess
import sys
import numpy as np

NATIVE_DIR = os.path.join(os.path.dirname(__file__), "native")
C_SRC = os.path.join(NATIVE_DIR, "_fastdsp.c")
_EXT = ".dylib" if sys.platform == "darwin" else (".dll" if sys.platform == "win32" else ".so")
DYLIB = os.path.join(NATIVE_DIR, f"_fastdsp{_EXT}")

STANDARD_CRC16_POLYS = np.array([
    0x8005,  # CRC-16-IBM / ARC / CC1101 / Si446x
    0x1021,  # CRC-16-CCITT / X25 / HDLC / AX.25
    0x3D65,  # CRC-16-DNP / EN-13757
    0x8BB7,  # CRC-16-T10-DIF
    0x0589,  # CRC-16-DECT
    0xC867,  # CRC-16-CDMA2000
    0xA097,  # CRC-16-TELEDISK
    0x5935,  # CRC-16-OPENSAFETY-A
    0x755B,  # CRC-16-OPENSAFETY-B
    0x1DCF,  # CRC-16-PROFIBUS
], dtype=np.uint16)


def ensure_compiled():
    if not os.path.exists(DYLIB) or os.path.getmtime(C_SRC) > os.path.getmtime(DYLIB):
        if sys.platform == "darwin":
            arch_flag = "-mcpu=apple-m2" if platform.machine() == "arm64" else "-march=native"
            cmd = ["/usr/bin/clang", "-O3", arch_flag, "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", C_SRC, "-o", DYLIB]
        elif sys.platform == "win32":
            cc = shutil.which("clang") or shutil.which("gcc")
            if cc:
                cmd = [cc, "-O3", "-march=native", "-shared", C_SRC, "-o", DYLIB]
            else:
                cmd = ["cl", "/O2", "/LD", C_SRC, f"/Fe:{DYLIB}"]
        else:
            cc = shutil.which("clang") or shutil.which("gcc") or "cc"
            cmd = [cc, "-O3", "-march=native", "-Wall", "-Wextra", "-shared", "-fPIC", C_SRC, "-lm", "-o", DYLIB]
        subprocess.run(cmd, check=True)
    return DYLIB


def _load_lib():
    lib = ctypes.CDLL(ensure_compiled())

    f_ptr = ctypes.POINTER(ctypes.c_float)
    u8_ptr = ctypes.POINTER(ctypes.c_uint8)
    u16_ptr = ctypes.POINTER(ctypes.c_uint16)
    i32_ptr = ctypes.POINTER(ctypes.c_int)
    d_ptr = ctypes.POINTER(ctypes.c_double)

    lib.fast_costas_loop.argtypes = [
        f_ptr, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_int, f_ptr, f_ptr, d_ptr
    ]
    lib.fast_costas_loop.restype = ctypes.c_int

    lib.fast_mm_symbol_sync.argtypes = [
        f_ptr, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        f_ptr, ctypes.c_int
    ]
    lib.fast_mm_symbol_sync.restype = ctypes.c_int

    lib.fast_viterbi_k7_r12_soft.argtypes = [
        f_ptr, ctypes.c_int, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_int, ctypes.c_int, u8_ptr, d_ptr
    ]
    lib.fast_viterbi_k7_r12_soft.restype = ctypes.c_int

    lib.fast_gf2_berlekamp_massey.argtypes = [u8_ptr, ctypes.c_int, u8_ptr, ctypes.c_int]
    lib.fast_gf2_berlekamp_massey.restype = ctypes.c_int

    lib.fast_blind_crc16_scan.argtypes = [
        u8_ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        u16_ptr, ctypes.c_int, i32_ptr, ctypes.c_int
    ]
    lib.fast_blind_crc16_scan.restype = ctypes.c_int

    lib.fast_scan_hdlc_ax25.argtypes = [
        u8_ptr, ctypes.c_int, u8_ptr, ctypes.c_int, i32_ptr
    ]
    lib.fast_scan_hdlc_ax25.restype = ctypes.c_int

    lib.fast_ldpc_layered_nms.argtypes = [
        i32_ptr, i32_ptr, ctypes.c_int, ctypes.c_int,
        f_ptr, ctypes.c_float, ctypes.c_int,
        u8_ptr, i32_ptr, i32_ptr
    ]
    lib.fast_ldpc_layered_nms.restype = ctypes.c_int

    lib.fast_caf_lag_matrix.argtypes = [
        d_ptr, d_ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, d_ptr
    ]
    lib.fast_caf_lag_matrix.restype = ctypes.c_int

    lib.fast_eca_cov_build.argtypes = [
        d_ptr, d_ptr, ctypes.c_int, ctypes.c_int, d_ptr, d_ptr
    ]
    lib.fast_eca_cov_build.restype = ctypes.c_int

    lib.fast_eca_fir_cancel.argtypes = [
        d_ptr, d_ptr, ctypes.c_int, d_ptr, ctypes.c_int, d_ptr
    ]
    lib.fast_eca_fir_cancel.restype = ctypes.c_int
    return lib


_LIB = None


def get_lib():
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


def costas_loop_c(x, fs, fc_init_hz, baud_hz, loop_bw=0.015, qpsk=False):
    lib = get_lib()
    x_f = np.ascontiguousarray(x, dtype=np.float32)
    n = len(x_f)
    i_out = np.empty(n, dtype=np.float32)
    q_out = np.empty(n, dtype=np.float32)
    fc_locked = ctypes.c_double(0.0)
    rc = lib.fast_costas_loop(
        x_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n, float(fs), float(fc_init_hz), float(baud_hz), float(loop_bw),
        1 if qpsk else 0,
        i_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        q_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(fc_locked),
    )
    if rc != 0:
        raise RuntimeError(f"fast_costas_loop failed: rc={rc}")
    return i_out, q_out, float(fc_locked.value)


def mm_symbol_sync_c(y, sps, gain_omega=0.002, gain_mu=0.025):
    lib = get_lib()
    y_f = np.ascontiguousarray(y, dtype=np.float32)
    max_out = int(len(y_f) / max(1.5, sps * 0.85)) + 16
    out = np.empty(max_out, dtype=np.float32)
    cnt = lib.fast_mm_symbol_sync(
        y_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        len(y_f), float(sps), float(gain_omega), float(gain_mu),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        max_out,
    )
    if cnt < 0:
        raise RuntimeError(f"fast_mm_symbol_sync failed: cnt={cnt}")
    return out[:cnt]


def viterbi_k7_soft_c(soft_symbols, poly_a=0x4F, poly_b=0x6D, invert_a=False, invert_b=False):
    """
    Decode 2*N soft symbols (`+1.0` => bit 1, `-1.0` => bit 0) with 64-state K=7 r=1/2 Viterbi.
    Note on CCSDS/NASA conventions when shift register shifts left `sr7 = (sr << 1) | bit`:
      - `poly_a = 0x4F` (binary 1001111, taps D^6+D^3+D^2+D+1 -> reversed 0x79 = 171_o)
      - `poly_b = 0x6D` (binary 1101101, taps D^6+D^5+D^3+D^2+1 -> reversed 0x5B = 133_o)
      - Standard CCSDS 131.0-B-3 uses `poly_a=0x4F, poly_b=0x6D, invert_b=True` (or `0x79, 0x5B` depending on shift direction).
    """
    lib = get_lib()
    sp = np.ascontiguousarray(soft_symbols, dtype=np.float32).ravel()
    n_bits = len(sp) // 2
    if n_bits <= 0:
        return np.empty(0, dtype=np.uint8), 0.0
    out = np.empty(n_bits, dtype=np.uint8)
    metric = ctypes.c_double(0.0)
    rc = lib.fast_viterbi_k7_r12_soft(
        sp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_bits, ctypes.c_uint8(poly_a), ctypes.c_uint8(poly_b),
        1 if invert_a else 0, 1 if invert_b else 0,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.byref(metric),
    )
    if rc != 0:
        raise RuntimeError(f"fast_viterbi_k7_r12_soft failed: rc={rc}")
    return out, float(metric.value)


def berlekamp_massey_gf2_c(bits):
    """Return `(L, connection_poly_taps)` over GF(2) via C99 Berlekamp-Massey."""
    lib = get_lib()
    b = np.ascontiguousarray(bits, dtype=np.uint8).ravel()
    n = len(b)
    c_out = np.zeros(n + 2, dtype=np.uint8)
    L = lib.fast_gf2_berlekamp_massey(
        b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        n,
        c_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        n + 1,
    )
    if L < 0:
        raise RuntimeError(f"fast_gf2_berlekamp_massey failed: L={L}")
    taps = np.where(c_out[: L + 1] == 1)[0].tolist()
    return L, taps


def blind_crc16_scan_c(frames_2d, min_pay_len=4, max_pay_len=None, polys=STANDARD_CRC16_POLYS):
    """Exhaustively scan hardware CRC-16 conventions across an array `(K, stride)` of equal-length byte frames."""
    lib = get_lib()
    arr = np.ascontiguousarray(frames_2d, dtype=np.uint8)
    k_frames, stride = arr.shape
    if max_pay_len is None:
        max_pay_len = stride - 2
    p_arr = np.ascontiguousarray(polys, dtype=np.uint16)
    max_hits = 64
    out_hits = np.zeros(max_hits * 6, dtype=np.int32)
    nh = lib.fast_blind_crc16_scan(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        k_frames, stride, int(min_pay_len), int(max_pay_len),
        p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        len(p_arr),
        out_hits.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        max_hits,
    )
    if nh < 0:
        raise RuntimeError(f"fast_blind_crc16_scan failed: nh={nh}")
    results = []
    for i in range(nh):
        poly, init, ref, xo, be, plen = out_hits[6 * i : 6 * (i + 1)].tolist()
        results.append({
            "poly_hex": f"0x{poly:04X}",
            "init_hex": f"0x{init:04X}",
            "reflected": bool(ref),
            "xor_out_hex": f"0x{xo:04X}",
            "endian": "big" if be else "little",
            "payload_len_bytes": plen,
        })
    return results


_HDLC_MODES = {
    0: "NRZI_raw",
    1: "NRZI_then_G3RUH",
    2: "G3RUH_then_NRZI",
    3: "NRZI_inverted",
    4: "NRZI_inv_then_G3RUH",
}


def scan_hdlc_ax25_c(bits_raw):
    """Register-tight C99 HDLC + G3RUH + AX.25 CRC-16-CCITT scanner (~150x faster than Python)."""
    lib = get_lib()
    b = np.ascontiguousarray(bits_raw, dtype=np.uint8).ravel()
    if len(b) < 160:
        return []
    max_out = 65536
    out_buf = np.empty(max_out, dtype=np.uint8)
    written = ctypes.c_int(0)
    cnt = lib.fast_scan_hdlc_ax25(
        b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        len(b),
        out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        max_out,
        ctypes.byref(written),
    )
    if cnt <= 0:
        return []
    raw = bytes(out_buf[: written.value])
    off = 0
    seen = set()
    frames = []
    while off + 3 <= len(raw):
        mode_id = raw[off]
        blen = raw[off + 1] | (raw[off + 2] << 8)
        off += 3
        if off + blen > len(raw):
            break
        body = raw[off : off + blen]
        off += blen
        if body not in seen:
            seen.add(body)
            frames.append((_HDLC_MODES.get(mode_id, "HDLC"), body))
    return frames


def h_matrix_to_csr(H_bin):
    """Convert a binary (M, N) parity-check matrix into `(row_ptr_i32, col_idx_i32, M, N)` CSR arrays."""
    H = (np.asarray(H_bin, dtype=np.uint8) & 1)
    M, N = H.shape
    rows, cols = np.nonzero(H)
    counts = np.bincount(rows, minlength=M)
    row_ptr = np.zeros(M + 1, dtype=np.int32)
    row_ptr[1:] = np.cumsum(counts, dtype=np.int32)
    col_idx = cols.astype(np.int32)
    return row_ptr, col_idx, M, N


def ldpc_nms_decode_c(row_ptr, col_idx, n_checks, n_vars, llr_in, norm_alpha=0.75, max_iters=40):
    """
    Native C99 Horizontal-Layered Normalized Min-Sum (`NMS`) Sparse-Graph LDPC Decoder.
    `llr_in`: float32 array of length `n_vars` where `llr > 0 => bit 0`, `llr < 0 => bit 1`.
    Returns `(bits_out_u8, converged_bool, iters_used, syndrome_weight)`.
    """
    lib = get_lib()
    rp = np.ascontiguousarray(row_ptr, dtype=np.int32).ravel()
    ci = np.ascontiguousarray(col_idx, dtype=np.int32).ravel()
    llr = np.ascontiguousarray(llr_in, dtype=np.float32).ravel()
    if len(rp) != n_checks + 1 or len(llr) != n_vars:
        raise ValueError("Invalid CSR or LLR dimensions for LDPC decode")
    bits_out = np.empty(n_vars, dtype=np.uint8)
    iters_used = ctypes.c_int(0)
    syn_wt = ctypes.c_int(0)
    rc = lib.fast_ldpc_layered_nms(
        rp.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ci.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(n_checks),
        int(n_vars),
        llr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_float(norm_alpha),
        int(max_iters),
        bits_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.byref(iters_used),
        ctypes.byref(syn_wt),
    )
    if rc < 0:
        raise RuntimeError(f"fast_ldpc_layered_nms failed: rc={rc}")
    return bits_out, (rc == 0 and syn_wt.value == 0), int(iters_used.value), int(syn_wt.value)


def caf_lag_matrix_c(ref, surv, m_blocks, blk_size, max_range_bins):
    """
    L1-cache-blocked C99 batched lag-product accumulator for Passive Bistatic Radar CAF.
    Returns complex128 matrix of shape `(max_range_bins, m_blocks)`.
    """
    lib = get_lib()
    ref_c = np.ascontiguousarray(ref, dtype=np.complex128).ravel()
    surv_c = np.ascontiguousarray(surv, dtype=np.complex128).ravel()
    n = len(ref_c)
    if len(surv_c) != n:
        raise ValueError("ref and surv must have identical sample count")
    slow_out = np.empty((max_range_bins, m_blocks), dtype=np.complex128)
    d_ptr = ctypes.POINTER(ctypes.c_double)
    rc = lib.fast_caf_lag_matrix(
        ref_c.ctypes.data_as(d_ptr),
        surv_c.ctypes.data_as(d_ptr),
        int(n),
        int(m_blocks),
        int(blk_size),
        int(max_range_bins),
        slow_out.ctypes.data_as(d_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"fast_caf_lag_matrix failed: rc={rc}")
    return slow_out


def eca_cov_build_c(ref, surv, n_delays):
    """
    Exact Morf-Dickinson-Kailath O(N*K + K^2) Hermitian normal-equation builder for zero-Doppler ECA.
    Returns `(R_xx, r_xy)` as complex128 arrays of shape `(n_delays, n_delays)` and `(n_delays,)`.
    """
    lib = get_lib()
    ref_c = np.ascontiguousarray(ref, dtype=np.complex128).ravel()
    surv_c = np.ascontiguousarray(surv, dtype=np.complex128).ravel()
    n = len(ref_c)
    if len(surv_c) != n:
        raise ValueError("ref and surv must have identical sample count")
    r_xx = np.empty((n_delays, n_delays), dtype=np.complex128)
    r_xy = np.empty(n_delays, dtype=np.complex128)
    d_ptr = ctypes.POINTER(ctypes.c_double)
    rc = lib.fast_eca_cov_build(
        ref_c.ctypes.data_as(d_ptr),
        surv_c.ctypes.data_as(d_ptr),
        int(n),
        int(n_delays),
        r_xx.ctypes.data_as(d_ptr),
        r_xy.ctypes.data_as(d_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"fast_eca_cov_build failed: rc={rc}")
    return r_xx, r_xy


def eca_fir_cancel_c(ref, surv, w):
    """
    Zero-allocation C99 FIR direct-path/multipath clutter subtraction for ECA (`out[n] = surv[n] - sum w[k]*ref[n-k]`).
    """
    lib = get_lib()
    ref_c = np.ascontiguousarray(ref, dtype=np.complex128).ravel()
    surv_c = np.ascontiguousarray(surv, dtype=np.complex128).ravel()
    w_c = np.ascontiguousarray(w, dtype=np.complex128).ravel()
    n = len(ref_c)
    out = np.empty(n, dtype=np.complex128)
    d_ptr = ctypes.POINTER(ctypes.c_double)
    rc = lib.fast_eca_fir_cancel(
        ref_c.ctypes.data_as(d_ptr),
        surv_c.ctypes.data_as(d_ptr),
        int(n),
        w_c.ctypes.data_as(d_ptr),
        int(len(w_c)),
        out.ctypes.data_as(d_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"fast_eca_fir_cancel failed: rc={rc}")
    return out
