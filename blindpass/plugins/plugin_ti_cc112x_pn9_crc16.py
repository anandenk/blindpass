#!/usr/bin/env python3
"""
Self-contained BlindPass protocol plugin for unknown_sat_1.wav.

Discovered Protocol Stack (from first-principles blind signal analysis):
  - Physical Layer: 9600 bps baseband 2-FSK / GMSK (FM-discriminator audio), NRZ MSB-first
  - Framing: 48-bit 0xAA preamble + 32-bit TI CC11xx dual sync word 0x352E352E ([SYNC1=0x35, SYNC0=0x2E] x 2)
  - Scrambling: TI CC11xx PN9 additive whitening (LFSR x^9 + x^5 + 1, init=0x1FF, LSB-first per byte)
  - Link Layer: Variable-length packet [len_byte (N)] + [N payload bytes (CSP v1 LE header + binary telemetry)] + [2-byte BE CRC]
  - Integrity: Hardware CRC-16-CC1101 (poly=0x8005, init=0xFFFF, refin=False, refout=False, xorout=0x0000) over [len_byte + payload]
"""
import datetime
import struct
import numpy as np
from scipy import signal
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from blindpass.fastdsp import mm_symbol_sync_c

PLUGIN_META = {
    "name": "TI_CC11xx_9k6_FSK_PN9_CRC16_CSP",
    "modulation": "2-FSK/GMSK (FM discriminator baseband)",
    "baud_bps": 9600,
    "sync_word_hex": "352e352e",
    "whitening": "TI-CC11xx-PN9 (x^9 + x^5 + 1, init=0x1FF)",
    "crc": "CRC-16-CC1101 (poly=0x8005, init=0xFFFF, big-endian)",
    "allows_error_correction": False,
}

# Exact 32-bit sync word 0x352E352E as 0/1 byte pattern for fast C-level substring search
_SYNC_BITS_BYTES = bytes([
    0, 0, 1, 1, 0, 1, 0, 1,  # 0x35
    0, 0, 1, 0, 1, 1, 1, 0,  # 0x2E
    0, 0, 1, 1, 0, 1, 0, 1,  # 0x35
    0, 0, 1, 0, 1, 1, 1, 0,  # 0x2E
])


def _generate_ti_pn9(length: int) -> bytes:
    """Generate TI CC11xx PN9 whitening sequence (x^9 + x^5 + 1, init=0x1FF)."""
    lfsr = 0x1FF
    out = bytearray(length)
    for i in range(length):
        b = 0
        for bit_idx in range(8):
            b |= (lfsr & 1) << bit_idx
            fb = ((lfsr >> 0) ^ (lfsr >> 5)) & 1
            lfsr = (lfsr >> 1) | (fb << 8)
        out[i] = b
    return bytes(out)


_PN9_TABLE = _generate_ti_pn9(260)


def _build_crc16_cc1101_table() -> tuple[int, ...]:
    """Precompute lookup table for CRC-16-CC1101 (poly=0x8005, MSB-first)."""
    tbl = []
    for byte_val in range(256):
        crc = byte_val << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x8005) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
        tbl.append(crc)
    return tuple(tbl)


_CRC16_TABLE = _build_crc16_cc1101_table()


def crc16_cc1101(data: bytes) -> int:
    """Compute TI CC11xx hardware CRC-16 (poly=0x8005, init=0xFFFF, no reflection, xorout=0x0000)."""
    crc = 0xFFFF
    tbl = _CRC16_TABLE
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ tbl[((crc >> 8) ^ b) & 0xFF]
    return crc


def demodulate_bits(wav_path: str) -> np.ndarray:
    """Demodulate 9600 bps baseband FSK/GMSK WAV into a continuous uint8 (0/1) bitstream."""
    fs, data = wavfile.read(wav_path)
    if data.ndim > 1:
        x = data[:, 0].astype(np.float64)
    else:
        x = data.astype(np.float64)

    baud = float(PLUGIN_META["baud_bps"])
    sps = fs / baud

    # 1. Matched low-pass filter near Nyquist/symbol bandwidth (~5.0 kHz for 9600 bps)
    cutoff = min(5000.0, 0.48 * fs)
    sos = signal.butter(4, cutoff, btype="lowpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, x).astype(np.float32)

    # 2. O(N) causal-biased sliding min/max envelope midpoint tracker + C99 Mueller-Muller symbol sync
    win = max(5, int(round(50.0 * sps)))
    origin = -int(round(20.0 * sps))
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    y_hi = uniform_filter1d(maximum_filter1d(y, size=max(3, int(round(4.0 * sps)))), size=win, origin=origin)
    y_lo = uniform_filter1d(minimum_filter1d(y, size=max(3, int(round(4.0 * sps)))), size=win, origin=origin)
    y_dc = (y - 0.5 * (y_hi + y_lo)).astype(np.float32)
    sps_int = max(2, int(round(sps)))
    win_len = min(len(y_dc), int(200 * sps))
    pk_center = int(np.argmax(np.abs(y_dc)))
    w0 = max(0, min(len(y_dc) - win_len, pk_center - win_len // 2))
    y_dc /= (float(np.std(y_dc[w0 : w0 + win_len])) + 1e-12)
    best_phase = (w0 + int(np.argmax([np.mean(np.abs(y_dc[w0 + p : w0 + win_len : sps_int])) for p in range(sps_int)]))) % sps_int

    syms = mm_symbol_sync_c(y_dc[best_phase:], sps=sps, gain_omega=0.002, gain_mu=0.04)
    return (syms > 0.0).astype(np.uint8)


def _summarize_payload(dew_frame: bytes) -> dict:
    """Parse CSP v1 header and binary telemetry fields from verified dewhitened frame."""
    pkt_len = dew_frame[0]
    payload = dew_frame[1 : 1 + pkt_len]
    rx_crc = (dew_frame[1 + pkt_len] << 8) | dew_frame[2 + pkt_len]

    summary = {
        "packet_length": pkt_len,
        "crc16_hex": f"0x{rx_crc:04x}",
    }

    if len(payload) >= 4:
        csp_le = struct.unpack("<I", payload[:4])[0]
        summary["csp_header_le_hex"] = f"0x{csp_le:08x}"
        summary["csp_route_le"] = {
            "prio": (csp_le >> 30) & 0x3,
            "src": (csp_le >> 25) & 0x1F,
            "dst": (csp_le >> 20) & 0x1F,
            "dport": (csp_le >> 14) & 0x3F,
            "sport": (csp_le >> 8) & 0x3F,
            "flags": csp_le & 0xFF,
        }

    if pkt_len == 113:
        ts_unix = struct.unpack("<I", dew_frame[8:12])[0]
        ts_iso = datetime.datetime.fromtimestamp(ts_unix, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        uptime_a = struct.unpack("<I", dew_frame[43:47])[0]
        uptime_b = struct.unpack("<I", dew_frame[47:51])[0]
        temps_c = list(struct.unpack("<5h", dew_frame[52:62]))
        curr_ma = list(struct.unpack("<2H", dew_frame[62:66]))
        v_rail_mv, v_bat_mv = struct.unpack("<2H", dew_frame[66:70])
        v_3v3_mv = struct.unpack("<H", dew_frame[84:86])[0]
        tail_ascii = "".join(chr(b) if 32 <= b < 127 else "." for b in dew_frame[105:108])

        summary.update({
            "timestamp_unix": ts_unix,
            "timestamp_utc": ts_iso,
            "uptime_primary_s": uptime_a,
            "uptime_secondary_s": uptime_b,
            "temperatures_c": temps_c,
            "currents_ma": curr_ma,
            "voltages_mv": {
                "rail_mv": v_rail_mv,
                "vbat_mv": v_bat_mv,
                "vbus_3v3_mv": v_3v3_mv,
            },
            "tail_tag_ascii": tail_ascii,
        })

    return summary


def decode_bits(bits) -> list[dict]:
    """Scan bitstream for exact 0x352E352E sync words, dewhiten TI PN9, and verify CRC-16-CC1101."""
    arr = np.asarray(bits, dtype=np.uint8).ravel()
    n_bits = len(arr)
    if n_bits < 120:
        return []

    raw_buf = arr.tobytes()
    frames = []
    search_pos = 0

    while True:
        sync_pos = raw_buf.find(_SYNC_BITS_BYTES, search_pos)
        if sync_pos == -1:
            break
        search_pos = sync_pos + 1

        frame_bit_start = sync_pos + 32
        if frame_bit_start + 8 > n_bits:
            break

        # Decode whitened length byte (MSB-first) and dewhiten with _PN9_TABLE[0] (0xFF)
        b0_bits = raw_buf[frame_bit_start : frame_bit_start + 8]
        raw_len = (
            (b0_bits[0] << 7)
            | (b0_bits[1] << 6)
            | (b0_bits[2] << 5)
            | (b0_bits[3] << 4)
            | (b0_bits[4] << 3)
            | (b0_bits[5] << 2)
            | (b0_bits[6] << 1)
            | b0_bits[7]
        )
        pkt_len = raw_len ^ _PN9_TABLE[0]

        # Valid TI CC11xx variable-length frame check (min 8 payload bytes, max 252 payload bytes)
        if not (8 <= pkt_len <= 252):
            continue

        total_frame_bytes = pkt_len + 3  # 1 length byte + pkt_len payload bytes + 2 CRC bytes
        end_bit = frame_bit_start + total_frame_bytes * 8
        if end_bit > n_bits:
            continue

        # Pack MSB-first bits into bytes and XOR with TI CC11xx PN9 table
        bit_slice = arr[frame_bit_start:end_bit].reshape(total_frame_bytes, 8)
        packed = np.packbits(bit_slice, axis=1, bitorder="big").ravel()
        dew = bytes(int(packed[i]) ^ _PN9_TABLE[i] for i in range(total_frame_bytes))

        calc_crc = crc16_cc1101(dew[: pkt_len + 1])
        rx_crc = (dew[pkt_len + 1] << 8) | dew[pkt_len + 2]
        if calc_crc != rx_crc:
            continue

        frames.append({
            "verified": True,
            "frame_bytes_hex": dew.hex(),
            "raw_bit_span": [int(sync_pos), int(end_bit)],
            "integrity_type": "CRC-16-CC1101",
            "decoded_summary": _summarize_payload(dew),
        })

    return frames


def decode_wav(wav_path: str) -> list[dict]:
    """Convenience entry point combining demodulate_bits and decode_bits."""
    return decode_bits(demodulate_bits(wav_path))
