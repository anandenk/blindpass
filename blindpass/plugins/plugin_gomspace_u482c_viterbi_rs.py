#!/usr/bin/env python3
"""
Certified BlindPass Plugin: GomSpace NanoCom U482C Concatenated FEC
(4800 bps MSK/AFSK Subcarrier + 0xC3AA6655 ASM + Extended Golay(24,12) + Terminated K=7 Viterbi
+ CCSDS 255b Derandomizer + Shortened RS(255,223) / CSP CRC-32C).
"""
import numpy as np
from blindpass.concatenated_fec import (
    load_wav_signal,
    afsk_subcarrier_demod,
    decode_gomspace_u482c,
)

PLUGIN_META = {
    "name": "GomSpace_U482C_Golay24_Viterbi_CCSDS_RS255_223",
    "modulation": "MSK / Subcarrier AFSK (4800 bps, fc=3600Hz)",
    "baud_bps": 4800,
    "sync_word_hex": "c3aa6655",
    "whitening": "CCSDS 131.0-B-3 255-byte additive",
    "crc": "Golay(24,12) + Terminated K=7 Viterbi + Shortened RS(255,223) zero-syndrome",
    "allows_error_correction": True,
}


def demodulate_bits(wav_path):
    x, fs = load_wav_signal(str(wav_path))
    syms = afsk_subcarrier_demod(x, fs, baud_hz=4800.0, af_carrier_hz=3600.0, deviation_hz=-1200.0)
    return (syms >= 0.0).astype(np.uint8)


def decode_bits(bits):
    b = np.asarray(bits, dtype=np.uint8).ravel()
    if len(b) < 400:
        return []
    antipodal = 2.0 * b.astype(np.float32) - 1.0
    raw_frames = decode_gomspace_u482c(antipodal, sync_threshold=4)
    out = []
    for f in raw_frames:
        s0 = int(f["bit_offset"])
        plen = int(f["payload_length_bytes"])
        rx_len = plen + (32 if f["flags"]["rs"] else 0)
        if f["flags"]["viterbi"]:
            span_syms = 56 + 2 * (rx_len * 8 + 6)
        else:
            span_syms = 56 + rx_len * 8
        s1 = min(len(b), s0 + span_syms)
        out.append({
            "verified": True,
            "frame_bytes_hex": f["payload_bytes"].hex(),
            "raw_bit_span": [s0, s1],
            "integrity_type": "Golay(24,12)+Viterbi(K=7)+RS(255,223)",
            "decoded_summary": {
                "csp_src": f["csp_src"],
                "csp_dst": f["csp_dst"],
                "csp_dport": f["csp_dst_port"],
                "payload_bytes": plen,
                "rs_byte_errors_corrected": f["rs_total_byte_errors_corrected"],
                "golay_bit_errors": f["golay_bit_errors"],
            },
        })
    return out
