#!/usr/bin/env python3
"""
Certified BlindPass Plugin: AO-40 / FUNcube-1 Concatenated FEC
(1200 bps Coherent/Differential BPSK + 65-bit Distributed Sync + 80x65 Matrix Deinterleaver
+ Terminated K=7 r=1/2 Viterbi + CCSDS 255b Derandomizer + Dual Interleaved RS(160,128)).
"""
import numpy as np
from blindpass.concatenated_fec import AO40_FRAME_SYMBOLS, decode_ao40_funcube, load_wav_signal
from blindpass.funcube import funcube_soft_symbols

PLUGIN_META = {
    "name": "AO40_FUNcube_80x65_Viterbi_DualRS160_128",
    "modulation": "1200 baud DBPSK, automatic audio IF and feed-forward clock recovery",
    "baud_bps": 1200,
    "sync_word_hex": "65-bit distributed (80-sym stride)",
    "whitening": "CCSDS 131.0-B-3 255-byte additive",
    "crc": "Dual Interleaved Shortened RS(160,128) 32-root zero-syndrome",
    "allows_error_correction": True,
}


def demodulate_soft(wav_path):
    x, fs = load_wav_signal(str(wav_path))
    return funcube_soft_symbols(x, fs)


def demodulate_bits(wav_path):
    return (demodulate_soft(wav_path) >= 0).astype(np.uint8)


def decode_bits(bits):
    b = np.asarray(bits, dtype=np.uint8).ravel()
    return decode_soft(2.0 * b.astype(np.float32) - 1.0)


def decode_soft(symbols):
    raw_frames = decode_ao40_funcube(symbols, sync_threshold=13, stream_label="DBPSK")
    out = []
    for f in raw_frames:
        s0 = int(f["symbol_offset"])
        packet = {
            "verified": True,
            "frame_bytes_hex": f["payload_hex"],
            "raw_bit_span": [max(0, s0), min(len(symbols), s0 + AO40_FRAME_SYMBOLS)],
            "integrity_type": "Viterbi(K=7)+2xRS(160,128)",
            "decoded_summary": {
                "sync_hamming_errors": f["sync_hamming_errors"],
                "sync_z_score": f["sync_z_score"],
                "rs_byte_errors_corrected": f["rs_total_byte_errors_corrected"],
                "telemetry": f.get("telemetry"),
            },
        }
        if "reliability_weighting" in f:
            packet["decoded_summary"]["reliability_weighting"] = f["reliability_weighting"]
        if "missing_leading_symbols" in f:
            packet["decoded_summary"].update(
                untrimmed_symbol_offset=s0,
                missing_leading_symbols=f["missing_leading_symbols"],
                missing_trailing_symbols=f["missing_trailing_symbols"],
            )
        out.append(packet)
    return out
