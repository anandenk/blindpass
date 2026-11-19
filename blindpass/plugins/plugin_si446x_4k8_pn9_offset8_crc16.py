#!/usr/bin/env python3
"""
Autonomous Protocol Synthesizer Plugin (Exp 5B) — `unknown_sat_2.wav`

Discovered Physical & Data-Link Protocol (Silicon Labs EZRadioPRO Si443x/Si446x Architecture):
  - Physical Layer: 4800 bps FSK/GFSK (FM-discriminator baseband NRZ audio, 10.0 sps @ 48 kHz)
  - Preamble: 128 bits (16 bytes) of alternating `0xAA` (`10101010...`)
  - Sync Word: 16-bit `0x2DD4` (`0010110111010100`, MSB-first)
  - Whitening: 9-bit PN9 LFSR (`x^9 + x^5 + 1`, ITU-T O.150 / CC1101 / Si446x `0x1FF` stepped 1 byte ->
    initial state `0x10F`, MSB-first over 37 frame bytes = 35B payload + 2B CRC)
  - Frame Format (37 whitened bytes after `0x2DD4`):
      * Bytes 0..34 (35 bytes): Binary spacecraft telemetry payload
          - Byte 0: `0x80` (Spacecraft / protocol header ID)
          - Byte 1: Packet type (`0x20` summary/counter log, `0x10` housekeeping/sensor telemetry)
          - Byte 2: Record sequence index (`0x00 .. 0x04`)
          - Bytes 3..5: 24-bit big-endian timestamp / uptime in seconds (`0, 60, 120, 180, 240` s)
          - Bytes 6..34: Subsystem telemetry channels (29 bytes)
      * Bytes 35..36 (2 bytes): Big-endian `CRC-16-IBM` (`poly=0x8005`, `init=0xFFFF`,
        `ref_in=False`, `ref_out=False`, `xor_out=0x0000`) computed over de-whitened Bytes 0..34.
"""

import numpy as np
from scipy import signal
from scipy.io import wavfile

PLUGIN_META = {
    "name": "Si446x_4800bps_FSK_PN9_CRC16IBM",
    "modulation": "FSK/GFSK (FM discriminator baseband NRZ)",
    "baud_bps": 4800,
    "sync_word_hex": "2dd4",
    "whitening": "PN9 (x^9 + x^5 + 1, seed 0x1FF offset 8 bits / 0x10F, MSB-first)",
    "crc": "CRC-16-IBM (poly=0x8005, init=0xFFFF, ref_in=False, ref_out=False, xor_out=0x0000, big-endian)",
    "allows_error_correction": False,
}

PAYLOAD_LEN_BYTES = 35
CRC_LEN_BYTES = 2
FRAME_LEN_BYTES = PAYLOAD_LEN_BYTES + CRC_LEN_BYTES  # 37 bytes (296 bits)
SYNC_LEN_BITS = 16
PREAMBLE_CHECK_BITS = 16
SPAN_LEN_BITS = SYNC_LEN_BITS + FRAME_LEN_BYTES * 8  # 312 bits (sync + payload + CRC)

# 16-bit preamble tail (0xAAAA) + 16-bit sync word (0x2DD4)
_PREAMBLE_BITS = np.array([int(c) for c in "1010101010101010"], dtype=np.uint8)
_SYNC_BITS = np.array([int(c) for c in "0010110111010100"], dtype=np.uint8)


def _build_pn9_keystream(n_bytes: int) -> np.ndarray:
    """
    Generate standard x^9 + x^5 + 1 PN9 whitening sequence starting at bit offset 8
    from 0x1FF (initial 9-bit state after skipping initial 0xFF byte), packed MSB-first.
    """
    state = 0x1FF
    total_bits = (n_bytes + 1) * 8
    raw_bits = np.empty(total_bits, dtype=np.uint8)
    for i in range(total_bits):
        raw_bits[i] = state & 1
        fb = (state & 1) ^ ((state >> 5) & 1)
        state = (state >> 1) | (fb << 8)
    return np.packbits(raw_bits[8:])


def _build_crc16_msb_table(poly: int = 0x8005) -> np.ndarray:
    table = np.empty(256, dtype=np.uint16)
    for b in range(256):
        crc = b << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ poly) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
        table[b] = crc
    return table


_PN9_KEYSTREAM = _build_pn9_keystream(FRAME_LEN_BYTES)
_CRC16_TABLE = _build_crc16_msb_table(0x8005)


def crc16_ibm_msb(data: bytes, init: int = 0xFFFF) -> int:
    """Compute non-reflected (MSB-first) CRC-16-IBM (poly=0x8005, init=0xFFFF, xor_out=0x0000)."""
    crc = init
    table = _CRC16_TABLE
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ int(table[((crc >> 8) ^ b) & 0xFF])
    return crc


def demodulate_bits(wav_path: str) -> np.ndarray:
    """
    Demodulate 4800 bps FM-discriminator baseband FSK/GFSK waveform into a hard 0/1 uint8 bitstream
    using 4th-order Butterworth matched-bandwidth low-pass filtering and Gardner symbol timing recovery.
    """
    fs, data = wavfile.read(wav_path)
    if data.ndim > 1:
        data = data[:, 0]
    x = data.astype(np.float64)
    peak = np.max(np.abs(x))
    if peak > 0:
        x /= peak

    baud = float(PLUGIN_META["baud_bps"])
    sps = fs / baud

    # Low-pass filter at 0.65 * baud (3120 Hz for 4800 bps) + native C99 Mueller-Muller clock recovery
    from blindpass.fastdsp import mm_symbol_sync_c
    nyq = 0.5 * fs
    cutoff = min(0.95, (0.65 * baud) / nyq)
    sos = signal.butter(4, cutoff, btype="low", output="sos")
    xf = signal.sosfiltfilt(sos, x).astype(np.float32)
    xf /= (np.std(xf) + 1e-12)
    sps_int = max(2, int(round(sps)))
    # Anchor initial symbol phase at highest-contrast window so bursts arriving mid-pass lock immediately
    win_len = min(len(xf), int(120 * sps))
    pk_center = int(np.argmax(np.abs(xf)))
    w0 = max(0, min(len(xf) - win_len, pk_center - win_len // 2))
    best_phase = (w0 + int(np.argmax([np.mean(np.abs(xf[w0 + p : w0 + win_len : sps_int])) for p in range(sps_int)]))) % sps_int
    syms = mm_symbol_sync_c(xf[best_phase:], sps=sps, gain_omega=0.001, gain_mu=0.03)
    return (syms > 0.0).astype(np.uint8)


def _parse_telemetry_summary(payload: bytes) -> dict:
    """Decode structured header and telemetry fields from the 35-byte de-whitened payload."""
    node_hdr = payload[0]
    pkt_type = payload[1]
    seq_idx = payload[2]
    uptime_sec = int.from_bytes(payload[3:6], "big")
    summary = {
        "header_id_hex": f"0x{node_hdr:02x}",
        "packet_type_hex": f"0x{pkt_type:02x}",
        "sequence_index": seq_idx,
        "timestamp_offset_s": uptime_sec,
        "payload_hex": payload.hex(),
    }
    if pkt_type == 0x10:
        summary["packet_class"] = "housekeeping_telemetry"
        summary["channels_28_33_u16_be"] = [
            int.from_bytes(payload[28:30], "big"),
            int.from_bytes(payload[30:32], "big"),
            int.from_bytes(payload[32:34], "big"),
        ]
    elif pkt_type == 0x20:
        summary["packet_class"] = "status_log_telemetry"
        summary["rtc_subcounter_u16_be"] = int.from_bytes(payload[22:24], "big")
    else:
        summary["packet_class"] = "unknown_telemetry"
    return summary


def decode_bits(bits: np.ndarray) -> list[dict]:
    """
    Scan demodulated bitstream for `0xAAAA` preamble tail + `0x2DD4` sync word,
    de-whiten 37 bytes with PN9, and verify big-endian CRC-16-IBM (`0x8005`, `init=0xFFFF`).
    """
    b = np.asarray(bits, dtype=np.uint8).ravel()
    n = len(b)
    min_req = PREAMBLE_CHECK_BITS + SPAN_LEN_BITS
    if n < min_req:
        return []

    # Fast vectorized pre-filter on 8 bits of sync word 0x2DD4 = 00101101 11010100
    max_sync_start = n - SPAN_LEN_BITS
    s_slice = PREAMBLE_CHECK_BITS
    e_slice = max_sync_start + 1
    cand_mask = (
        (b[s_slice : e_slice] == 0)
        & (b[s_slice + 1 : e_slice + 1] == 0)
        & (b[s_slice + 2 : e_slice + 2] == 1)
        & (b[s_slice + 3 : e_slice + 3] == 0)
        & (b[s_slice + 4 : e_slice + 4] == 1)
        & (b[s_slice + 5 : e_slice + 5] == 1)
        & (b[s_slice + 6 : e_slice + 6] == 0)
        & (b[s_slice + 7 : e_slice + 7] == 1)
    )
    candidates = np.flatnonzero(cand_mask) + s_slice

    frames = []
    for sync_start in candidates:
        sync_start = int(sync_start)
        # Exact 16-bit sync word check (0x2DD4)
        if not np.array_equal(b[sync_start : sync_start + SYNC_LEN_BITS], _SYNC_BITS):
            continue
        # Exact 16-bit preceding alternating preamble check (0xAAAA)
        if not np.array_equal(b[sync_start - PREAMBLE_CHECK_BITS : sync_start], _PREAMBLE_BITS):
            continue

        data_bit_start = sync_start + SYNC_LEN_BITS
        data_bit_end = data_bit_start + FRAME_LEN_BYTES * 8
        whitened_bytes = np.packbits(b[data_bit_start:data_bit_end])
        dewhitened_bytes = (whitened_bytes ^ _PN9_KEYSTREAM).tobytes()

        payload = dewhitened_bytes[:PAYLOAD_LEN_BYTES]
        rx_crc = int.from_bytes(dewhitened_bytes[PAYLOAD_LEN_BYTES:], "big")
        calc_crc = crc16_ibm_msb(payload, init=0xFFFF)

        if calc_crc == rx_crc:
            frames.append(
                {
                    "verified": True,
                    "frame_bytes_hex": dewhitened_bytes.hex(),
                    "raw_bit_span": [sync_start, data_bit_end],
                    "integrity_type": "CRC-16-IBM",
                    "decoded_summary": {
                        **_parse_telemetry_summary(payload),
                        "crc16_hex": f"0x{rx_crc:04x}",
                    },
                }
            )

    return frames


def decode_wav(wav_path: str) -> list[dict]:
    """Convenience entry point combining demodulation and frame decoding."""
    return decode_bits(demodulate_bits(wav_path))
