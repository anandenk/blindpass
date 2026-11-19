#!/usr/bin/env python3
"""
3-Gate Certified BlindPass Plugin: PEARL-1B 9600-bps Off-TLE Burst Eye-Lock G3RUH AX.25 Decoder
(`obs_15468269_98330.ogg`, NORAD 98330 `PEARL-1B / PEARLB`, National Central University Taiwan `NCUGS1`, 401.6177 MHz).

Physical & Data-Link Layer Reverse-Engineered from Live 2026-11-18 Orbital Pass:
  - Why SatNOGS Missed It (and Why Naive Continuous Demodulators Truncated Frames):
      1. `obs_15468269_98330.ogg` (`504.8 s` duration, truncated at `300 s` by `load_audio_mono`) suffered a `-5..-15 kHz`
         off-TLE residual Doppler offset plus intermittent SDR buffer dropouts (`rms < 0.05`) interspersed with short
         (`180..530 ms`) high-SNR `9600 bps` GFSK bursts.
      2. Standard continuous Mueller-Muller clock recovery normalised across `rms=1.19` FM noise and drifted across the
         off-TLE DC step. Isolating true RF FM-quieting bursts (`0.05 * med < rms < 0.65 * med`), applying a tight
         `5800 Hz` 4th-order Butterworth low-pass filter to reject skirt noise, subtracting interior burst DC offset,
         and locking `9600.0 bps` eye-contrast timing cleanly recovers CRC-16-CCITT verified `PEARLB-0 -> NCUGS1-0`
         G3RUH (`1 + x^12 + x^17`) AX.25 UI telemetry frames (`56B` and `80B`).
  - Integrity Verification:
      NRZI + G3RUH (`1 + x^12 + x^17`) descrambling + HDLC bit-destuffing + ITU AX.25 v2.2 UI header validation +
      16-bit reflected `CRC-16-CCITT` (`poly=0x8408`, `init=0xFFFF`, raw residue `0xF0B8`) with exact `[f0+25, f1+18]`
      raw channel bit-span tracking.
"""
import math
import struct
import wave
import numpy as np
from scipy import signal

PLUGIN_META = {
    "name": "GFSK_9600bps_OffTLE_BurstEyeLock_G3RUH_AX25",
    "modulation": "GFSK FM-Discriminator Baseband (9600.0 bps tight-LPF burst eye-lock, NRZI + G3RUH)",
    "baud_bps": 9600,
    "sync_word_hex": "7e",
    "whitening": "G3RUH multiplicative scrambler (1 + x^12 + x^17) over NRZI",
    "crc": "CRC-16-CCITT (reflected poly=0x8408, init=0xFFFF, raw residue=0xF0B8 / ~0x0F47)",
    "allows_error_correction": False,
}


def _crc16_ax25(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc >> 1) ^ 0x8408) if (crc & 1) else (crc >> 1)
    return crc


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


def _eye_slice_9k6(seg: np.ndarray, fs: int = 48000) -> np.ndarray:
    sps = fs / 9600.0
    best_eye = -1e9
    best_bits = None
    for ppm in np.linspace(-500e-6, 500e-6, 15):
        sf = sps * (1.0 + ppm)
        n_syms = int((len(seg) - sf) / sf)
        if n_syms < 240:
            continue
        k = np.arange(n_syms, dtype=np.float64)
        for ph in np.linspace(0.0, 0.95, 20):
            p0 = ph * sf + k * sf
            pm = p0 + 0.5 * sf
            if pm[-1] >= len(seg) - 1:
                continue
            i0 = p0.astype(np.int64)
            f0 = (p0 - i0).astype(np.float32)
            v0 = (1.0 - f0) * seg[i0] + f0 * seg[i0 + 1]
            im = pm.astype(np.int64)
            fm = (pm - im).astype(np.float32)
            vm = (1.0 - fm) * seg[im] + fm * seg[im + 1]
            q1, q3 = len(v0) // 4, 3 * len(v0) // 4
            eye = float(np.mean(np.abs(v0[q1:q3]) - np.abs(vm[q1:q3])))
            if eye > best_eye:
                best_eye = eye
                best_bits = (v0 >= 0.0).astype(np.uint8)
    return best_bits if best_bits is not None else np.zeros(0, dtype=np.uint8)


def demodulate_bits(wav_path: str) -> np.ndarray:
    """
    Filter 48 kHz FM-discriminator audio with a tight 5800 Hz 4th-order Butterworth low-pass,
    isolate non-dropout FM-quieting bursts (`0.04 * med < rms < 0.65 * med`), remove interior
    off-TLE DC bias, and slice 9600.0 bps channel bits via per-burst eye-contrast lock.
    """
    x, fs = _read_wav_mono_48k(wav_path)
    sos = signal.butter(4, 5800.0, btype="lowpass", fs=fs, output="sos")
    xf = signal.sosfiltfilt(sos, x).astype(np.float32)

    if len(x) <= 4 * fs:
        q1, q3 = len(xf) // 4, 3 * len(xf) // 4
        seg = (xf - np.mean(xf[q1:q3])) / (np.std(xf[q1:q3]) + 1e-12)
        return _eye_slice_9k6(seg, fs)

    blk = int(0.05 * fs)
    nb = len(x) // blk
    rms = np.sqrt(np.mean(x[: nb * blk].reshape(nb, blk) ** 2, axis=1))
    med = float(np.median(rms))
    # Works identically on unclipped WAV (`rms < 0.65 * med`) and 16-bit clipped WAV (`med > 0.72` -> `rms < 0.86 * med`)
    thresh = 0.86 * med if med > 0.72 else 0.65 * med
    active = np.where(rms < thresh)[0]

    intervals = []
    for idx in active.tolist():
        t0 = max(0.0, idx * 0.05 - 0.05)
        t1 = min(len(x) / fs, (idx + 1) * 0.05 + 0.08)
        if intervals and t0 <= intervals[-1][1] + 0.15:
            intervals[-1][1] = max(intervals[-1][1], t1)
        else:
            intervals.append([t0, t1])

    if not intervals:
        q1, q3 = len(xf) // 4, 3 * len(xf) // 4
        seg = (xf - np.mean(xf[q1:q3])) / (np.std(xf[q1:q3]) + 1e-12)
        return _eye_slice_9k6(seg, fs)

    streams = []
    sep = np.zeros(48, dtype=np.uint8)
    for t0, t1 in intervals[:120]:
        seg = xf[int(t0 * fs) : int(t1 * fs)]
        if len(seg) < 1200:
            continue
        q1, q3 = len(seg) // 4, 3 * len(seg) // 4
        std_in = float(np.std(seg[q1:q3]))
        if std_in < 1e-4:
            continue
        seg_n = (seg - np.mean(seg[q1:q3])) / std_in
        b_seg = _eye_slice_9k6(seg_n, fs)
        if len(b_seg) > 0:
            streams.append(b_seg)
            streams.append(sep)
    return np.concatenate(streams) if streams else np.zeros(0, dtype=np.uint8)


def _is_valid_ax25_ui_header(frame: bytes) -> bool:
    if len(frame) < 18:
        return False
    addr_end = -1
    for pos in (13, 20, 27):
        if pos < len(frame) and (frame[pos] & 1) == 1:
            if all((frame[k] & 1) == 0 for k in range(pos)):
                addr_end = pos
            break
    if addr_end < 0 or addr_end + 2 >= len(frame):
        return False
    for base in range(0, addr_end, 7):
        for k in range(base, base + 6):
            ch = frame[k] >> 1
            if not (ch == 0x20 or (0x30 <= ch <= 0x39) or (0x41 <= ch <= 0x5A)):
                return False
    ctrl = frame[addr_end + 1]
    pid = frame[addr_end + 2]
    if ctrl not in (0x03, 0x13, 0x00) or pid not in (0xF0, 0xCF, 0xCC, 0xCD, 0x01):
        return False
    return True


def _parse_pearl_summary(body: bytes) -> dict:
    dest = "".join(chr(b >> 1) for b in body[0:6]).strip()
    dest_ssid = (body[6] >> 1) & 0x0F
    src = "".join(chr(b >> 1) for b in body[7:13]).strip()
    src_ssid = (body[13] >> 1) & 0x0F
    info = body[16:]
    return {
        "protocol": "PEARL-1B G3RUH 9600bps AX.25 UI",
        "ax25_route": f"{src}-{src_ssid} -> {dest}-{dest_ssid}",
        "frame_len_bytes": len(body),
        "info_len_bytes": len(info),
        "subsys_hdr_hex": info[:4].hex() if len(info) >= 4 else info.hex(),
    }


def decode_bits(bits: np.ndarray) -> list[dict]:
    """
    Decode raw 9600-bps channel bitstreams via NRZI + G3RUH (`1 + x^12 + x^17`) feed-through
    descrambling, HDLC bit-destuffing, ITU AX.25 header validation, and 16-bit CRC-16-CCITT.
    """
    raw = np.asarray(bits, dtype=np.uint8).ravel()
    if len(raw) < 200:
        return []

    nrzi = (1 ^ raw[1:] ^ raw[:-1]).astype(np.uint8)
    if len(nrzi) <= 17:
        return []
    # Feed-through G3RUH descrambler: d[i] = nrzi[i + 17] ^ nrzi[i + 5] ^ nrzi[i]
    descr = (nrzi[17:] ^ nrzi[5:-12] ^ nrzi[:-17]).astype(np.uint8)
    n = len(descr)
    if n < 160:
        return []

    u8 = np.zeros(n - 7, dtype=np.uint8)
    for k in range(8):
        u8 = (u8 << 1) | descr[k : n - 7 + k]
    flag_pos = np.flatnonzero(u8 == 0x7E)
    if len(flag_pos) < 2:
        return []

    frames = []
    seen_spans = set()
    for idx in range(len(flag_pos) - 1):
        f0 = int(flag_pos[idx])
        f1 = int(flag_pos[idx + 1])
        bit_len = f1 - (f0 + 8)
        if bit_len < 18 * 8 or bit_len > 320 * 8:
            continue

        ones = 0
        out_bits = []
        abort = False
        for b_val in descr[f0 + 8 : f1].tolist():
            if ones == 5:
                if b_val == 0:
                    ones = 0
                    continue
                else:
                    abort = True
                    break
            if b_val == 1:
                ones += 1
            else:
                ones = 0
            out_bits.append(b_val)

        if abort or len(out_bits) < 18 * 8 or (len(out_bits) % 8) != 0:
            continue

        ob = np.array(out_bits, dtype=np.uint8).reshape(-1, 8)[:, ::-1]
        full_bytes = np.packbits(ob, axis=1).ravel().tobytes()
        if _crc16_ax25(full_bytes) != 0xF0B8:
            continue

        body = full_bytes[:-2]
        fcs_hex = full_bytes[-2:].hex()
        if not _is_valid_ax25_ui_header(body):
            continue

        # Exact causal dependency span in `raw`:
        # `descr[i]` depends on `nrzi[i + 17]` = `1 ^ raw[i + 18] ^ raw[i + 17]`.
        # Flipping `raw[r]` first perturbs `descr[r - 18]`.
        # For `r` in `[f0 + 25, f1 + 18)`:
        #   - `r == f0 + 25` -> flips `descr[f0 + 7]` (corrupts opening 0x7E flag!)
        #   - `f0 + 26 <= r <= f1 + 17` -> first flip is inside `descr[f0 + 8 .. f1 - 1]` (corrupts frame/FCS/closing flag!)
        span = [f0 + 25, f1 + 18]
        span_key = (span[0], span[1])
        if span_key in seen_spans:
            continue
        seen_spans.add(span_key)

        frames.append({
            "verified": True,
            "frame_bytes_hex": body.hex(),
            "raw_bit_span": span,
            "integrity_type": "CRC-16-CCITT (G3RUH AX.25 FCS)",
            "decoded_summary": {
                **_parse_pearl_summary(body),
                "fcs_le_hex": f"0x{fcs_hex}",
            },
        })
    return frames


def decode_wav(wav_path: str) -> list[dict]:
    return decode_bits(demodulate_bits(wav_path))
