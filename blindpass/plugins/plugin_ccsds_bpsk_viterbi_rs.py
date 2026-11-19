#!/usr/bin/env python3
"""
Certified BlindPass Plugin: CCSDS Concatenated Coherent BPSK (K=7 r=1/2 Viterbi + 0x1ACFFC1D ASM
+ CCSDS 255b Derandomizer + RS(255,223) / Shortened RS(146,114)).
Uses a state-independent 52-symbol convolutional-ASM matched prefilter so random bitstreams are
screened in microseconds before launching localized soft/hard K=7 Viterbi + RS zero-syndrome decoding.
"""
import numpy as np
from scipy import signal
from blindpass.concatenated_fec import (
    CCSDS_ASM_BITS,
    load_wav_signal,
    coherent_bpsk_qpsk_costas_demod,
    viterbi_decode_soft,
    find_sync_positions,
    pack_bits_msb,
    ccsds_descramble,
    rs_decode_ccsds,
)

PLUGIN_META = {
    "name": "CCSDS_CoherentBPSK_ViterbiK7_RS",
    "modulation": "Coherent BPSK (9600 bps auto-Doppler Costas)",
    "baud_bps": 9600,
    "sync_word_hex": "1acffc1d (convolutional K=7 r=1/2 encoded)",
    "whitening": "CCSDS 131.0-B-3 255-byte additive",
    "crc": "CCSDS RS(255,223) & Shortened RS(146,114) 32-root zero-syndrome",
    "allows_error_correction": True,
}


def _build_channel_asm_templates():
    """
    Build the exact 52-symbol state-independent K=7 (polys=[79, -109]) channel waveforms
    for both coherent CCSDS ASM (0x1ACFFC1D) and NRZ-M differentially precoded CCSDS ASM.
    Because popcount(79)=5 and popcount(109)=5 are both odd, flipping the initial precoder bit
    simply negates all 52 output symbols (+-1)!
    """
    def conv_encode_tail(bits32):
        out = []
        sr = 0
        for i, b in enumerate(bits32):
            sr = ((sr << 1) | int(b)) & 0x7F
            if i >= 6:  # state-independent once 6 ASM bits fill the constraint-7 register!
                c0 = bin(sr & 79).count("1") & 1
                c1 = 1 ^ (bin(sr & 109).count("1") & 1)
                out.append(1.0 if c0 else -1.0)
                out.append(1.0 if c1 else -1.0)
        return np.array(out, dtype=np.float32)

    # 1. Coherent ASM
    t_coh = conv_encode_tail(CCSDS_ASM_BITS)
    # 2. NRZ-M differentially precoded ASM: v[k] = v[k-1] ^ ASM[k]
    v_diff = np.zeros(33, dtype=np.uint8)
    for k in range(32):
        v_diff[k + 1] = v_diff[k] ^ CCSDS_ASM_BITS[k]
    t_diff = conv_encode_tail(v_diff[1:])
    return t_coh, t_diff


_T_COH52, _T_DIFF52 = _build_channel_asm_templates()


def demodulate_bits(wav_path):
    x, fs = load_wav_signal(str(wav_path))
    dem = coherent_bpsk_qpsk_costas_demod(x, fs, baud_hz=9600.0, costas_bw_hz=60.0)
    return (dem["soft_i"] >= 0.0).astype(np.uint8)


def decode_bits(bits):
    b = np.asarray(bits, dtype=np.uint8).ravel()
    if len(b) < 2500:
        return []
    sym = 2.0 * b.astype(np.float32) - 1.0

    # Fast 52-symbol channel-ASM correlation screen (rejects random noise in <0.2ms per trial!)
    c_coh = np.abs(signal.fftconvolve(sym, _T_COH52[::-1], mode="valid"))
    c_diff = np.abs(signal.fftconvolve(sym, _T_DIFF52[::-1], mode="valid"))
    cand_s = np.where((c_coh >= 32.0) | (c_diff >= 32.0))[0]
    if len(cand_s) == 0:
        return []

    # Merge nearby candidate windows into disjoint channel-symbol segments for local Viterbi+RS
    segs = []
    for s in cand_s.tolist():
        a = max(0, s - 64)
        e = min(len(sym), s + 4600)
        if segs and a <= segs[-1][1]:
            segs[-1][1] = max(segs[-1][1], e)
        else:
            segs.append([a, e])

    out = []
    last_global_end = -1
    for a, e in segs:
        chunk = sym[a:e]
        for off in (0, 1):
            sub = chunk[off:]
            sub = sub[: (len(sub) // 2) * 2]
            if len(sub) < 600:
                continue
            vit_bits, _ = viterbi_decode_soft(sub, polys=(79, -109), terminated=False)
            streams = [
                ("diff", (vit_bits[1:] ^ vit_bits[:-1]).astype(np.uint8), 1),
                ("coh0", vit_bits, 0),
                ("coh1", (1 ^ vit_bits).astype(np.uint8), 0),
            ]
            for mode_tag, bs, diff_shift in streams:
                hits = find_sync_positions(bs, CCSDS_ASM_BITS, max_errors=4)
                for bp, ae in hits:
                    for fsize, dual_b in ((114, False), (223, True), (223, False)):
                        cw_bits = (fsize + 32) * 8
                        if bp + 32 + cw_bits > len(bs):
                            continue
                        raw_b = pack_bits_msb(bs[bp + 32 : bp + 32 + cw_bits])
                        descr = ccsds_descramble(raw_b)
                        payload, rs_errs, _ = rs_decode_ccsds(descr, interleave=1, dual_basis=dual_b)
                        if payload is not None:
                            s0 = a + off + 2 * (bp + diff_shift - 6)
                            s0 = max(0, s0)
                            s1 = min(len(b), a + off + 2 * (bp + diff_shift + 32 + cw_bits))
                            if s0 < last_global_end - 32:
                                continue
                            last_global_end = s1
                            out.append({
                                "verified": True,
                                "frame_bytes_hex": payload.hex(),
                                "raw_bit_span": [int(s0), int(s1)],
                                "integrity_type": f"Viterbi(K=7)+CCSDS+RS({fsize+32},{fsize})",
                                "decoded_summary": {
                                    "mode": mode_tag,
                                    "asm_errors": int(ae),
                                    "payload_bytes": len(payload),
                                    "rs_byte_errors_corrected": int(rs_errs),
                                },
                            })
                            break
    return out
