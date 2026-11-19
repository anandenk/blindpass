#!/usr/bin/env python3
"""
Official CCSDS 231.0-B Telecommand & CCSDS 131.0-B-5 Deep-Space / S-Band `AR4JA` Telemetry LDPC Codecs (`ccsds_ldpc.py`).

Implements exact standard parity-check & systematic generator matrices for:
  1. CCSDS 231.0-B / 231.1-O-1 Quasi-Cyclic Telecommand LDPC (`TC128 (128,64)`, `TC256 (256,128)`, `TC512 (512,256)`),
  2. CCSDS 131.0-B-5 Punctured `AR4JA` Deep-Space & S/X/Ka-Band Telemetry LDPC (`TM2048 (2048,1024)` r=1/2,
     `TM1536 (1536,1024)` r=2/3, `TM1280 (1280,1024)` r=4/5, with punctured `M`-bit accumulator variables),
paired with BlindPass's native C99 Horizontal-Layered Normalized Min-Sum (`NMS`) belief-propagation
decoder (`fast_ldpc_layered_nms` in `native/_fastdsp.c`).
"""
import time
import numpy as np
from .fastdsp import h_matrix_to_csr, ldpc_nms_decode_c, viterbi_k7_soft_c

# Circulant shift specifications per CCSDS 231.0-B-4 / 231.1-O-1:
# Each entry in a 4 x 8 protograph is a tuple of right-cyclic shifts of I_M (empty tuple = 0_M).
CCSDS_QC_PROTOGRAPHS = {
    "TC128": (
        16,
        [
            [(0, 7), (2,), (14,), (6,), (), (0,), (13,), (0,)],
            [(6,), (0, 15), (0,), (1,), (0,), (), (0,), (7,)],
            [(4,), (1,), (0, 15), (14,), (11,), (0,), (), (3,)],
            [(0,), (1,), (9,), (0, 13), (14,), (1,), (0,), ()],
        ],
    ),
    "TC256": (
        32,
        [
            [(0, 31), (15,), (25,), (0,), (), (20,), (12,), (0,)],
            [(28,), (0, 30), (29,), (24,), (0,), (), (1,), (20,)],
            [(8,), (0,), (0, 28), (1,), (29,), (0,), (), (21,)],
            [(18,), (30,), (0,), (0, 30), (25,), (26,), (0,), ()],
        ],
    ),
    "TC512": (
        64,
        [
            [(0, 63), (30,), (50,), (25,), (), (43,), (62,), (0,)],
            [(56,), (0, 61), (50,), (23,), (0,), (), (37,), (26,)],
            [(16,), (0,), (0, 55), (27,), (56,), (0,), (), (43,)],
            [(35,), (56,), (62,), (0, 11), (58,), (3,), (0,), ()],
        ],
    ),
}

# CCSDS 131.0-B-5 Section 7.4.2.2 AR4JA Permutation Constants (k = 1..26, indexed 0..25)
AR4JA_THETA_K = [
    3, 0, 1, 2, 2, 3, 0, 1, 0, 1, 2, 0, 2,
    3, 0, 1, 2, 0, 1, 2, 0, 1, 2, 1, 2, 3,
]

AR4JA_PHI_TABLES = {
    128: [
        [1, 22, 0, 26, 0, 10, 5, 18, 3, 22, 3, 8, 25, 25, 2, 27, 7, 7, 15, 10, 4, 19, 7, 9, 26, 17],
        [0, 27, 30, 28, 7, 1, 8, 20, 26, 24, 4, 12, 23, 15, 15, 22, 31, 3, 29, 21, 2, 5, 11, 26, 9, 17],
        [0, 12, 30, 18, 10, 16, 13, 9, 7, 15, 16, 18, 4, 23, 5, 3, 29, 11, 4, 8, 2, 11, 11, 3, 15, 13],
        [0, 13, 19, 14, 15, 20, 17, 4, 4, 11, 17, 20, 8, 22, 19, 15, 5, 21, 17, 9, 20, 18, 31, 13, 2, 18],
    ],
    256: [
        [59, 18, 52, 23, 11, 7, 22, 25, 27, 30, 43, 14, 46, 62, 44, 12, 38, 47, 1, 52, 61, 10, 55, 7, 12, 2],
        [0, 32, 21, 36, 30, 29, 44, 29, 39, 14, 22, 15, 48, 55, 39, 11, 1, 50, 40, 62, 27, 38, 40, 15, 11, 18],
        [0, 46, 45, 27, 48, 37, 41, 13, 9, 49, 36, 10, 11, 18, 54, 40, 27, 35, 25, 46, 24, 33, 18, 37, 35, 21],
        [0, 44, 51, 12, 15, 12, 4, 7, 2, 30, 53, 23, 29, 37, 42, 48, 4, 10, 18, 56, 9, 11, 23, 8, 7, 24],
    ],
    512: [
        [16, 103, 105, 0, 50, 29, 115, 30, 92, 78, 70, 66, 39, 84, 79, 70, 29, 32, 45, 113, 86, 1, 42, 118, 33, 126],
        [0, 53, 74, 45, 47, 0, 59, 102, 25, 3, 88, 65, 62, 68, 91, 70, 115, 31, 121, 45, 56, 54, 108, 14, 30, 116],
        [0, 8, 119, 89, 31, 122, 1, 69, 92, 47, 11, 31, 19, 66, 49, 81, 96, 38, 83, 42, 58, 24, 25, 92, 38, 120],
        [0, 35, 97, 112, 64, 93, 99, 94, 103, 91, 3, 6, 39, 113, 92, 119, 74, 73, 116, 31, 127, 98, 23, 38, 18, 62],
    ],
}

# Each AR4JA TM code (k=1024): (m_size, n_info_blocks, info_row1_specs, info_row2_specs)
# where a spec is a tuple of ('I',) or ('P', k_idx) terms summed mod 2!
CCSDS_AR4JA_SPECS = {
    "TM2048": (
        512,
        2,
        [(("I",),), (("I",),)],
        [(("I",),), (("P", 4), ("P", 5))],
    ),
    "TM1536": (
        256,
        4,
        [(("P", 8), ("P", 9), ("P", 10)), (("I",),), (("I",),), (("I",),)],
        [(("I",),), (("P", 11), ("P", 12), ("P", 13)), (("I",),), (("P", 4), ("P", 5))],
    ),
    "TM1280": (
        128,
        8,
        [
            (("P", 20), ("P", 21), ("P", 22)), (("I",),),
            (("P", 14), ("P", 15), ("P", 16)), (("I",),),
            (("P", 8), ("P", 9), ("P", 10)), (("I",),), (("I",),), (("I",),),
        ],
        [
            (("I",),), (("P", 23), ("P", 24), ("P", 25)),
            (("I",),), (("P", 17), ("P", 18), ("P", 19)),
            (("I",),), (("P", 11), ("P", 12), ("P", 13)),
            (("I",),), (("P", 4), ("P", 5)),
        ],
    ),
}

_CODEC_CACHE = {}


def _circulant_shift_matrix(m_size: int, shifts: tuple) -> np.ndarray:
    blk = np.zeros((m_size, m_size), dtype=np.uint8)
    idx = np.arange(m_size)
    for s in shifts:
        blk[idx, (idx + int(s)) % m_size] ^= 1
    return blk


def _gf2_invert(mat: np.ndarray) -> np.ndarray:
    """Invert an (M, M) binary matrix over GF(2) via Gauss-Jordan elimination."""
    n = mat.shape[0]
    aug = np.hstack([mat.astype(np.uint8).copy(), np.eye(n, dtype=np.uint8)])
    for col in range(n):
        piv_rows = np.where(aug[col:, col] == 1)[0]
        if len(piv_rows) == 0:
            raise ValueError("Parity submatrix H_P is singular over GF(2)")
        piv = col + int(piv_rows[0])
        if piv != col:
            aug[[col, piv]] = aug[[piv, col]]
        other = np.where(aug[:, col] == 1)[0]
        other = other[other != col]
        if len(other) > 0:
            aug[other] ^= aug[col]
    return aug[:, n:]


def _ar4ja_pi_matrix(m_size: int, k_idx: int) -> np.ndarray:
    """CCSDS 131.0-B-5 Section 7.4.2.2 permutation matrix Pi_{k_idx + 1} of size M x M."""
    th = AR4JA_THETA_K[k_idx]
    phi_tbl = AR4JA_PHI_TABLES[m_size]
    q = m_size // 4
    i_vec = np.arange(m_size)
    j_vec = (4 * i_vec) // m_size
    phi_vec = np.array([phi_tbl[int(j)][k_idx] for j in j_vec], dtype=np.int64)
    cols = q * ((th + j_vec) % 4) + ((phi_vec + i_vec) % q)
    blk = np.zeros((m_size, m_size), dtype=np.uint8)
    blk[i_vec, cols] = 1
    return blk


def _eval_ar4ja_block(m_size: int, terms: tuple) -> np.ndarray:
    blk = np.zeros((m_size, m_size), dtype=np.uint8)
    for t in terms:
        if t[0] == "I":
            blk ^= np.eye(m_size, dtype=np.uint8)
        elif t[0] == "P":
            blk ^= _ar4ja_pi_matrix(m_size, int(t[1]))
    return blk


def get_ccsds_ldpc_codec(code_name: str = "TC512") -> dict:
    """Build and cache `(H, P_sys, row_ptr, col_idx, k_info, n_code, n_punctured)` for a CCSDS LDPC code."""
    if code_name in _CODEC_CACHE:
        return _CODEC_CACHE[code_name]

    if code_name in CCSDS_AR4JA_SPECS:
        m_size, n_ib, r1_specs, r2_specs = CCSDS_AR4JA_SPECS[code_name]
        Z = np.zeros((m_size, m_size), dtype=np.uint8)
        I = np.eye(m_size, dtype=np.uint8)
        P0 = _ar4ja_pi_matrix(m_size, 0)
        B_123 = _ar4ja_pi_matrix(m_size, 1) ^ _ar4ja_pi_matrix(m_size, 2) ^ _ar4ja_pi_matrix(m_size, 3)
        B_67 = _ar4ja_pi_matrix(m_size, 6) ^ _ar4ja_pi_matrix(m_size, 7)

        info_r0 = np.zeros((m_size, n_ib * m_size), dtype=np.uint8)
        info_r1 = np.hstack([_eval_ar4ja_block(m_size, sp) for sp in r1_specs])
        info_r2 = np.hstack([_eval_ar4ja_block(m_size, sp) for sp in r2_specs])

        H0 = np.hstack([info_r0, I, Z, I ^ P0])
        H1 = np.hstack([info_r1, Z, I, B_123])
        H2 = np.hstack([info_r2, Z, B_67, I])
        H = np.vstack([H0, H1, H2])  # (3*M, (n_ib + 3)*M)

        # Exact MxM Schur-complement systematic encoder (avoids 3M x 3M inversion!):
        #   p0 = (I ^ P0) v_punc
        #   p1 = info_r1 * u ^ B_123 * v_punc
        #   (I ^ B_67 * B_123) * v_punc = (info_r2 ^ B_67 * info_r1) * u
        S_m = (I ^ ((B_67.astype(np.uint32) @ B_123.astype(np.uint32)) & 1)).astype(np.uint8)
        S_m_inv = _gf2_invert(S_m)
        rhs_u = (info_r2 ^ ((B_67.astype(np.uint32) @ info_r1.astype(np.uint32)) & 1)).astype(np.uint8)
        G_vpunc_T = ((S_m_inv.astype(np.uint32) @ rhs_u.astype(np.uint32)) & 1).astype(np.uint8)  # (M, k_info)
        G_p1_T = (info_r1 ^ ((B_123.astype(np.uint32) @ G_vpunc_T.astype(np.uint32)) & 1)).astype(np.uint8)
        G_p0_T = (((I ^ P0).astype(np.uint32) @ G_vpunc_T.astype(np.uint32)) & 1).astype(np.uint8)
        P_sys = np.vstack([G_p0_T, G_p1_T]).T.astype(np.uint8)  # (k_info, 2*M) transmitted parity!

        k_info = n_ib * m_size
        n_code = (n_ib + 2) * m_size  # Punctured last M accumulator variable nodes!
        row_ptr, col_idx, n_checks, n_vars = h_matrix_to_csr(H)
        codec = {
            "name": code_name,
            "k_info": k_info,
            "n_code": n_code,
            "n_punctured": m_size,
            "rate": k_info / float(n_code),
            "H": H,
            "P_sys": P_sys,
            "G_vpunc_T": G_vpunc_T,
            "row_ptr": row_ptr,
            "col_idx": col_idx,
            "n_checks": n_checks,
            "n_vars": n_vars,
        }
        _CODEC_CACHE[code_name] = codec
        return codec

    if code_name not in CCSDS_QC_PROTOGRAPHS:
        raise ValueError(f"Unknown CCSDS LDPC code: {code_name}")

    m_size, proto = CCSDS_QC_PROTOGRAPHS[code_name]
    rows_blocks = []
    for r in range(4):
        rows_blocks.append(np.hstack([_circulant_shift_matrix(m_size, proto[r][c]) for c in range(8)]))
    H = np.vstack(rows_blocks)  # (4*M, 8*M)
    k_info = 4 * m_size
    n_code = 8 * m_size

    H_info = H[:, :k_info]
    H_par = H[:, k_info:]
    H_par_inv = _gf2_invert(H_par)
    # Systematic parity generator: H_info * u^T + H_par * p^T = 0 => p^T = H_par^-1 * H_info * u^T
    P_T = (H_par_inv.astype(np.uint32) @ H_info.astype(np.uint32)) & 1
    P_sys = P_T.T.astype(np.uint8)  # (k_info, k_info) so p = (u @ P_sys) & 1

    row_ptr, col_idx, n_checks, n_vars = h_matrix_to_csr(H)
    codec = {
        "name": code_name,
        "k_info": k_info,
        "n_code": n_code,
        "n_punctured": 0,
        "rate": k_info / float(n_code),
        "H": H,
        "P_sys": P_sys,
        "row_ptr": row_ptr,
        "col_idx": col_idx,
        "n_checks": n_checks,
        "n_vars": n_vars,
    }
    _CODEC_CACHE[code_name] = codec
    return codec


def encode_ccsds_ldpc(info_bits: np.ndarray, code_name: str = "TC512") -> np.ndarray:
    """Systematic CCSDS QC-LDPC encoder returning `n_code` bits `[u | p]` satisfying `H * c^T == 0`."""
    codec = get_ccsds_ldpc_codec(code_name)
    u = (np.asarray(info_bits, dtype=np.uint8).ravel() & 1)
    if len(u) != codec["k_info"]:
        raise ValueError(f"Expected {codec['k_info']} info bits for {code_name}, got {len(u)}")
    par = ((u.astype(np.uint32) @ codec["P_sys"].astype(np.uint32)) & 1).astype(np.uint8)
    return np.concatenate([u, par])


def decode_ccsds_ldpc_soft(
    bpsk_soft_symbols: np.ndarray,
    code_name: str = "TC512",
    ebn0_db: float = 3.0,
    norm_alpha: float = 0.75,
    max_iters: int = 40,
) -> dict:
    """
    Decode BPSK soft symbols (`+1.0 => bit 1`, `-1.0 => bit 0`) via C99 Layered Normalized Min-Sum BP.
    Verifies exact `H * c^T == 0` parity-check syndrome before marking `verified=True`.
    """
    codec = get_ccsds_ldpc_codec(code_name)
    y = np.asarray(bpsk_soft_symbols, dtype=np.float32).ravel()
    if len(y) != codec["n_code"]:
        raise ValueError(f"Expected {codec['n_code']} soft symbols for {code_name}, got {len(y)}")
    # Rate r = k/n => Es/N0 = r * Eb/N0 => sigma^2 = 1 / (2 * Es/N0) = 1 / (2 * r * Eb/N0_lin)
    # LLR(c=0 / c=1) for mapping (0 -> -1, 1 -> +1) is -2 * y / sigma^2 = -4 * r * Eb/N0_lin * y!
    ebn0_lin = 10.0 ** (ebn0_db / 10.0)
    scale = -4.0 * float(codec["rate"]) * ebn0_lin
    if codec["n_punctured"] > 0:
        llr = np.zeros(codec["n_vars"], dtype=np.float32)
        llr[: codec["n_code"]] = (scale * y).astype(np.float32)
    else:
        llr = (scale * y).astype(np.float32)
    cw_hat, conv, iters, syn_wt = ldpc_nms_decode_c(
        codec["row_ptr"], codec["col_idx"], codec["n_checks"], codec["n_vars"],
        llr, norm_alpha=norm_alpha, max_iters=max_iters
    )
    return {
        "verified": bool(conv and syn_wt == 0),
        "info_bits": cw_hat[: codec["k_info"]],
        "codeword_bits": cw_hat[: codec["n_code"]],
        "iterations": iters,
        "syndrome_weight": syn_wt,
    }


def benchmark_ccsds_ldpc_vs_viterbi(ebn0_db: float = 2.5, n_trials: int = 300, seed: int = 2026) -> dict:
    """
    Head-to-head AWGN benchmark at low Eb/N0 (`2.5 dB` rate-1/2 BPSK) comparing:
      1. Heritage CCSDS K=7 r=1/2 Soft Viterbi (`256`-bit frames) vs.
      2. Modern CCSDS 231.0-B `TC512 (512, 256)` r=1/2 Quasi-Cyclic LDPC via C99 Layered NMS!
    """
    rng = np.random.default_rng(seed)
    ebn0_lin = 10.0 ** (ebn0_db / 10.0)
    # Rate r = 1/2 => Es = 1.0, Eb = 2.0 => N0 = Eb / ebn0_lin = 2.0 / ebn0_lin => sigma = sqrt(N0 / 2) = sqrt(1 / ebn0_lin)
    sigma = float(np.sqrt(1.0 / ebn0_lin))

    ldpc_fer = 0
    ldpc_ber_bits = 0
    ar4ja_fer = 0
    ar4ja_ber_bits = 0
    vit_fer = 0
    vit_ber_bits = 0
    total_info_bits = n_trials * 256
    total_ar4ja_info_bits = n_trials * 1024

    t_ldpc = 0.0
    t_ar4ja = 0.0
    t_vit = 0.0
    total_iters = 0
    total_ar4ja_iters = 0

    # Warm codec cache before timing loop
    get_ccsds_ldpc_codec("TC512")
    get_ccsds_ldpc_codec("TM2048")

    for _ in range(n_trials):
        u = rng.integers(0, 2, size=256, dtype=np.uint8)
        u_vit = u.copy()
        u_vit[-6:] = 0  # tail-terminated K=7 Viterbi

        # 1. CCSDS TC512 (512, 256) LDPC
        cw_ldpc = encode_ccsds_ldpc(u, "TC512")
        tx_ldpc = np.where(cw_ldpc == 1, 1.0, -1.0).astype(np.float32)
        rx_ldpc = tx_ldpc + rng.normal(0.0, sigma, size=512).astype(np.float32)
        t0 = time.perf_counter()
        dec_l = decode_ccsds_ldpc_soft(rx_ldpc, "TC512", ebn0_db=ebn0_db, norm_alpha=0.75, max_iters=40)
        t_ldpc += time.perf_counter() - t0
        total_iters += dec_l["iterations"]
        errs_l = int(np.sum(dec_l["info_bits"] != u))
        ldpc_ber_bits += errs_l
        if errs_l > 0:
            ldpc_fer += 1

        # 2. CCSDS 131.0-B-5 AR4JA TM2048 (2048, 1024) Punctured Deep-Space LDPC
        u_tm = rng.integers(0, 2, size=1024, dtype=np.uint8)
        cw_tm = encode_ccsds_ldpc(u_tm, "TM2048")
        rx_tm = np.where(cw_tm == 1, 1.0, -1.0).astype(np.float32) + rng.normal(0.0, sigma, size=2048).astype(np.float32)
        t0 = time.perf_counter()
        dec_tm = decode_ccsds_ldpc_soft(rx_tm, "TM2048", ebn0_db=ebn0_db, norm_alpha=0.72, max_iters=60)
        t_ar4ja += time.perf_counter() - t0
        total_ar4ja_iters += dec_tm["iterations"]
        errs_tm = int(np.sum(dec_tm["info_bits"] != u_tm))
        ar4ja_ber_bits += errs_tm
        if errs_tm > 0:
            ar4ja_fer += 1

        # 3. CCSDS K=7 r=1/2 Soft Viterbi
        sr = 0
        enc_v = np.empty(512, dtype=np.float32)
        for bi, b in enumerate(u_vit):
            sr = ((sr << 1) | int(b)) & 0x7F
            c0 = bin(sr & 0x4F).count("1") & 1
            c1 = 1 ^ (bin(sr & 0x6D).count("1") & 1)
            enc_v[2 * bi] = 1.0 if c0 else -1.0
            enc_v[2 * bi + 1] = 1.0 if c1 else -1.0
        rx_vit = enc_v + rng.normal(0.0, sigma, size=512).astype(np.float32)
        t0 = time.perf_counter()
        dec_v, _ = viterbi_k7_soft_c(rx_vit, poly_a=0x4F, poly_b=0x6D, invert_b=True)
        t_vit += time.perf_counter() - t0
        errs_v = int(np.sum(dec_v != u_vit))
        vit_ber_bits += errs_v
        if errs_v > 0:
            vit_fer += 1

    return {
        "ebn0_db": ebn0_db,
        "trials": n_trials,
        "ccsds_tm2048_ar4ja_ldpc_c99": {
            "frame_error_rate": round(ar4ja_fer / n_trials, 5),
            "bit_error_rate": round(ar4ja_ber_bits / total_ar4ja_info_bits, 6),
            "mean_bp_iterations": round(total_ar4ja_iters / n_trials, 2),
            "throughput_mbps": round((n_trials * 2048 / 1e6) / max(1e-9, t_ar4ja), 2),
        },
        "ccsds_tc512_ldpc_c99": {
            "frame_error_rate": round(ldpc_fer / n_trials, 5),
            "bit_error_rate": round(ldpc_ber_bits / total_info_bits, 6),
            "mean_bp_iterations": round(total_iters / n_trials, 2),
            "throughput_mbps": round((n_trials * 512 / 1e6) / max(1e-9, t_ldpc), 2),
        },
        "ccsds_k7_viterbi_c99": {
            "frame_error_rate": round(vit_fer / n_trials, 5),
            "bit_error_rate": round(vit_ber_bits / total_info_bits, 6),
            "throughput_mbps": round((n_trials * 512 / 1e6) / max(1e-9, t_vit), 2),
        },
    }
