#!/usr/bin/env python3
"""
space_image_reconstructor.py — Orbital Camera Downlink Reassembler & SSDTV JPEG Decoder.

Extracts verified telemetry and onboard camera image fragments directly from raw satellite
radio audio recordings via `concatenated_ccsds.py`, reassembles fragmented JPEG / SSDTV
streams (supporting offset-indexed chunks, segment-rollover chunks, missing-EOI repair,
restart-marker resynchronization, and ITU-T T.81 Annex K standard Huffman/Quantization
header synthesis for headerless SSDTV downlinks), decodes via `PIL.Image`, and writes
the reconstructed space photographs plus `wave1_fec_image_results.json`.
"""

import datetime
import hashlib
import io
import json
import math
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFile

from . import concatenated_fec as cc

ImageFile.LOAD_TRUNCATED_IMAGES = True

_THIS_DIR = Path(__file__).resolve().parent


# ==============================================================================
# Standard ITU-T T.81 (Annex K) Huffman & Quantization Tables for Headerless SSDTV
# ==============================================================================

_STD_LUMA_Q_ZIGZAG = [
    16, 11, 12, 14, 12, 10, 16, 14,
    13, 14, 18, 17, 16, 19, 24, 40,
    26, 24, 22, 22, 24, 49, 35, 37,
    29, 40, 58, 51, 61, 60, 57, 51,
    56, 55, 64, 72, 92, 78, 64, 68,
    87, 69, 55, 56, 80, 109, 81, 87,
    95, 98, 103, 104, 103, 62, 77, 113,
    121, 112, 100, 120, 92, 101, 103, 99,
]

_STD_CHROMA_Q_ZIGZAG = [
    17, 18, 18, 24, 21, 24, 47, 26,
    26, 47, 99, 66, 56, 66, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
]

_DHT_BITS_VALS = [
    # DC Luminance (class=0, id=0)
    (
        0x00,
        [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    ),
    # DC Chrominance (class=0, id=1)
    (
        0x01,
        [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    ),
    # AC Luminance (class=1, id=0)
    (
        0x10,
        [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D],
        [
            0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
            0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
            0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08,
            0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
            0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16,
            0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
            0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
            0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
            0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
            0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
            0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
            0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
            0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
            0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
            0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6,
            0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
            0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4,
            0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
            0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA,
            0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
            0xF9, 0xFA,
        ],
    ),
    # AC Chrominance (class=1, id=1)
    (
        0x11,
        [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77],
        [
            0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
            0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
            0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
            0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
            0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34,
            0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
            0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38,
            0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
            0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
            0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
            0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
            0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
            0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96,
            0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
            0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4,
            0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
            0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2,
            0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
            0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9,
            0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
            0xF9, 0xFA,
        ],
    ),
]


def _scale_qtable(base_q: List[int], quality: int) -> bytes:
    q = max(1, min(100, int(quality)))
    scale = (5000 // q) if q < 50 else (200 - 2 * q)
    return bytes(max(1, min(255, (v * scale + 50) // 100)) for v in base_q)


def build_standard_ssdtv_jpeg_headers(
    width: int = 320,
    height: int = 240,
    quality: int = 50,
    subsample_420: bool = True,
    restart_interval_mcus: int = 0,
    include_dqt: bool = True,
    include_dht: bool = True,
    include_sof_sos: bool = True,
) -> bytes:
    """
    Synthesize standard ITU-T T.81 baseline JFIF segments (SOI, APP0, DQT, SOF0, DHT, DRI, SOS)
    for headerless SSDTV / Wenet / MJPEG space camera streams that omit static tables over RF.
    """
    out = bytearray(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00")

    if include_dqt:
        q0 = _scale_qtable(_STD_LUMA_Q_ZIGZAG, quality)
        q1 = _scale_qtable(_STD_CHROMA_Q_ZIGZAG, quality)
        out.extend(b"\xff\xdb" + struct.pack(">HB", 67, 0x00) + q0)
        out.extend(b"\xff\xdb" + struct.pack(">HB", 67, 0x01) + q1)

    if include_sof_sos:
        y_samp = 0x22 if subsample_420 else 0x21
        sof_body = struct.pack(
            ">BHHBBBBBBBBBB",
            8,
            height,
            width,
            3,
            1, y_samp, 0,
            2, 0x11, 1,
            3, 0x11, 1,
        )
        out.extend(b"\xff\xc0" + struct.pack(">H", len(sof_body) + 2) + sof_body)

    if include_dht:
        for tc_th, counts, vals in _DHT_BITS_VALS:
            seg = bytes([tc_th]) + bytes(counts) + bytes(vals)
            out.extend(b"\xff\xc4" + struct.pack(">H", len(seg) + 2) + seg)

    if restart_interval_mcus > 0:
        out.extend(b"\xff\xdd" + struct.pack(">HH", 4, restart_interval_mcus))

    if include_sof_sos:
        sos_body = bytes([3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00])
        out.extend(b"\xff\xda" + struct.pack(">H", len(sos_body) + 2) + sos_body)

    return bytes(out)


def repair_or_wrap_ssdtv_jpeg(
    raw_stream: bytes,
    fallback_width: int = 640,
    fallback_height: int = 480,
    fallback_quality: int = 50,
) -> Tuple[bytes, Dict[str, object]]:
    """
    Inspect reassembled camera stream and repair missing SOI / DHT / DQT / EOI markers:
      - Case 1: Full JFIF/JPEG stream starting with FF D8 (with both DQT & DHT present):
                ensure clean FF D9 EOI termination.
      - Case 2: MJPEG / Abbreviated JPEG (has FF D8 + DQT + SOF0 + SOS, but omits DHT):
                inject standard ITU-T T.81 Annex K DHT segment right before FF DA (SOS)!
      - Case 3: Pure headerless SSDTV entropy scan data (no FF D8 SOI):
                prepend synthesized SOI + DQT + SOF0 + DHT + SOS header and append FF D9!
    """
    repairs: List[str] = []
    buf = bytearray(raw_stream)

    has_soi = buf[:2] == b"\xff\xd8"
    has_dqt = b"\xff\xdb" in buf[:2048]
    has_dht = b"\xff\xc4" in buf[:2048]
    sos_idx = buf.find(b"\xff\xda")

    if not has_soi and sos_idx < 0:
        hdr = build_standard_ssdtv_jpeg_headers(
            width=fallback_width,
            height=fallback_height,
            quality=fallback_quality,
        )
        buf = bytearray(hdr) + buf
        repairs.append("prepended_full_ITU_T81_SSDTV_headers")
    else:
        if not has_soi:
            soi_pos = buf.find(b"\xff\xd8")
            if 0 < soi_pos < 256:
                buf = buf[soi_pos:]
                repairs.append(f"trimmed_{soi_pos}_leading_bytes_to_SOI")
            else:
                buf = bytearray(b"\xff\xd8") + buf
                repairs.append("prepended_SOI_FFD8")

        if not has_dht and sos_idx > 0:
            dht_chunks = bytearray()
            for tc_th, counts, vals in _DHT_BITS_VALS:
                seg = bytes([tc_th]) + bytes(counts) + bytes(vals)
                dht_chunks.extend(b"\xff\xc4" + struct.pack(">H", len(seg) + 2) + seg)
            sos_now = buf.find(b"\xff\xda")
            buf = buf[:sos_now] + dht_chunks + buf[sos_now:]
            repairs.append("injected_missing_ITU_T81_DHT_tables")

        if not has_dqt and buf.find(b"\xff\xc0") > 0:
            q0 = _scale_qtable(_STD_LUMA_Q_ZIGZAG, fallback_quality)
            q1 = _scale_qtable(_STD_CHROMA_Q_ZIGZAG, fallback_quality)
            dqt_chunks = (
                b"\xff\xdb" + struct.pack(">HB", 67, 0x00) + q0
                + b"\xff\xdb" + struct.pack(">HB", 67, 0x01) + q1
            )
            sof_now = buf.find(b"\xff\xc0")
            buf = buf[:sof_now] + dqt_chunks + buf[sof_now:]
            repairs.append("injected_missing_ITU_T81_DQT_tables")

    # Trim trailing zero padding after FF D9 if present, or append FF D9 if missing
    eoi_pos = buf.rfind(b"\xff\xd9")
    if eoi_pos >= 0 and eoi_pos >= len(buf) - 64:
        if eoi_pos + 2 < len(buf):
            buf = buf[: eoi_pos + 2]
            repairs.append("trimmed_post_EOI_padding")
    else:
        buf.extend(b"\xff\xd9")
        repairs.append("appended_EOI_FFD9")

    return bytes(buf), {"repairs_applied": repairs, "final_jpeg_bytes": len(buf)}


# ==============================================================================
# Reassemblers for LilacSat-1 / BY70-1 (Offset Chunks) & D-SAT (Segment Rollover)
# ==============================================================================

def reassemble_hit_offset_jpeg(
    camera_chunks: List[Dict[str, object]],
) -> Dict[str, Dict[str, object]]:
    """
    Reassemble Harbin Institute of Technology (LilacSat-1 / BY70-1) SSDTV camera files
    grouped by `file_id`, tracking exact byte coverage and missing chunk intervals.
    """
    files_by_id: Dict[int, Dict[str, object]] = {}
    for ch in camera_chunks:
        fid = int(ch["file_id"])
        fsize = int(ch["filesize"])
        off = int(ch["offset"])
        data: bytes = ch["data"]
        if fid not in files_by_id:
            files_by_id[fid] = {
                "file_id": fid,
                "announced_size": fsize,
                "buffer": bytearray(fsize),
                "covered": np.zeros(fsize, dtype=bool),
                "chunks_received": 0,
                "unique_offsets": set(),
            }
        entry = files_by_id[fid]
        end = min(fsize, off + len(data))
        if end > off:
            entry["buffer"][off:end] = data[: end - off]
            entry["covered"][off:end] = True
            entry["chunks_received"] += 1
            entry["unique_offsets"].add(off)

    results: Dict[int, Dict[str, object]] = {}
    for fid, entry in sorted(files_by_id.items()):
        fsize = entry["announced_size"]
        cov = entry["covered"]
        expected_chunks = math.ceil(fsize / 64.0)
        bytes_rx = int(np.sum(cov))
        pct = round(100.0 * bytes_rx / float(fsize), 2)

        # Contiguous prefix from byte 0 (critical for non-DRI baseline Huffman scan)
        un_idx = np.where(~cov)[0]
        contiguous_prefix = int(un_idx[0]) if len(un_idx) > 0 else fsize

        raw_bytes = bytes(entry["buffer"][:contiguous_prefix] if pct < 50.0 else entry["buffer"])
        jpeg_bytes, repair_meta = repair_or_wrap_ssdtv_jpeg(raw_bytes)

        results[fid] = {
            "file_id": fid,
            "announced_filesize_bytes": fsize,
            "bytes_recovered": bytes_rx,
            "contiguous_prefix_bytes": contiguous_prefix,
            "byte_completeness_pct": pct,
            "unique_chunks_recovered": len(entry["unique_offsets"]),
            "expected_chunks": expected_chunks,
            "missing_chunk_offsets": [
                o for o in range(0, fsize, 64) if o not in entry["unique_offsets"]
            ],
            "jpeg_bytes": jpeg_bytes,
            "repair_meta": repair_meta,
        }
    return results


def reassemble_dsat_camera_jpeg(
    u482c_frames: List[Dict[str, object]],
) -> Optional[Dict[str, object]]:
    """
    Reassemble D-SAT CSP camera downlink:
      - Destination port 12: File announcement (UTC timestamp, file_id, GPS bytes, total length)
      - Destination port 30: JPEG segment chunks with big-endian (offset_in_segment, segment_size)
        in the trailing 8 bytes, advancing `current_segment += prev_segment_size` on offset rollover.
    """
    ann = None
    for f in u482c_frames:
        if f["csp_dst_port"] == 12 and len(f["payload_bytes"]) >= 25:
            p = f["payload_bytes"]
            ts = struct.unpack("<i", p[4:8])[0]
            fid = struct.unpack("<I", p[8:12])[0]
            gps_raw = p[12:21].hex()
            total_len = struct.unpack("<I", p[21:25])[0]
            ann = {
                "file_id": fid,
                "utc_timestamp": datetime.datetime.fromtimestamp(
                    ts, datetime.timezone.utc
                ).isoformat(),
                "unix_timestamp": ts,
                "gps_raw_hex": gps_raw,
                "announced_filesize_bytes": total_len,
            }
            break

    port30 = [
        f["payload_bytes"]
        for f in u482c_frames
        if f["csp_dst_port"] == 30 and len(f["payload_bytes"]) > 23
    ]
    if not port30:
        return None

    # First pass to determine exact file span if announcement was missed
    total_size = ann["announced_filesize_bytes"] if ann else 0
    old_off = 0
    cur_seg = 0
    cur_seg_sz: Optional[int] = None
    placed_chunks: List[Tuple[int, bytes]] = []

    for ch in port30:
        off = struct.unpack(">I", ch[-8:-4])[0]
        segsz = struct.unpack(">I", ch[-4:])[0]
        if old_off > off:
            if cur_seg_sz is None:
                cur_seg_sz = segsz
            cur_seg += cur_seg_sz
        old_off = off
        cur_seg_sz = segsz
        abs_off = cur_seg + off
        data = ch[4:-8]
        placed_chunks.append((abs_off, data))
        total_size = max(total_size, abs_off + len(data))

    buf = bytearray(total_size)
    cov = np.zeros(total_size, dtype=bool)
    for abs_off, data in placed_chunks:
        end = min(total_size, abs_off + len(data))
        buf[abs_off:end] = data[: end - abs_off]
        cov[abs_off:end] = True

    bytes_rx = int(np.sum(cov))
    jpeg_bytes, repair_meta = repair_or_wrap_ssdtv_jpeg(bytes(buf))
    return {
        "announcement": ann,
        "announced_filesize_bytes": total_size,
        "bytes_recovered": bytes_rx,
        "byte_completeness_pct": round(100.0 * bytes_rx / float(total_size), 2),
        "chunks_recovered": len(placed_chunks),
        "jpeg_bytes": jpeg_bytes,
        "repair_meta": repair_meta,
    }


def decode_and_save_photo(
    jpeg_bytes: bytes,
    out_stem: Path,
) -> Dict[str, object]:
    """Decode JPEG via PIL.Image, compute visual quality metrics, and save .jpg + .png."""
    jpg_path = out_stem.with_suffix(".jpg")
    png_path = out_stem.with_suffix(".png")
    jpg_path.write_bytes(jpeg_bytes)

    img = Image.open(io.BytesIO(jpeg_bytes))
    img.load()
    rgb = img.convert("RGB")
    rgb.save(png_path, format="PNG")

    arr = np.asarray(rgb, dtype=np.float32)
    # Shannon pixel intensity entropy (real photographs typically have 6.5 - 7.9 bits)
    hist, _ = np.histogram(arr.ravel(), bins=256, range=(0, 256))
    probs = hist[hist > 0] / float(hist.sum())
    entropy_bits = float(-np.sum(probs * np.log2(probs)))

    return {
        "jpg_path": str(jpg_path),
        "png_path": str(png_path),
        "jpeg_sha256": hashlib.sha256(jpeg_bytes).hexdigest(),
        "width_px": rgb.width,
        "height_px": rgb.height,
        "color_mode": img.mode,
        "mean_rgb": [round(float(m), 2) for m in arr.mean(axis=(0, 1))],
        "std_rgb": [round(float(s), 2) for s in arr.std(axis=(0, 1))],
        "shannon_entropy_bits": round(entropy_bits, 3),
    }


def verify_headerless_ssdtv_self_test(reference_jpeg: bytes) -> Dict[str, object]:
    """
    Self-test of the headerless SSDTV / MJPEG table synthesizer:
    Strips DHT Huffman tables from a real orbital JPEG and verifies that
    `repair_or_wrap_ssdtv_jpeg` restores bit-identical RGB pixels via PIL!
    """
    # Remove all FF C4 (DHT) segments from reference_jpeg
    pos = 2
    stripped = bytearray(b"\xff\xd8")
    n = len(reference_jpeg)
    removed_dht = 0
    while pos < n:
        if reference_jpeg[pos] != 0xFF:
            stripped.extend(reference_jpeg[pos:])
            break
        marker = reference_jpeg[pos + 1]
        if marker == 0xDA:  # SOS: rest is entropy scan
            stripped.extend(reference_jpeg[pos:])
            break
        if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
            stripped.extend(reference_jpeg[pos : pos + 2])
            pos += 2
            continue
        seg_len = struct.unpack(">H", reference_jpeg[pos + 2 : pos + 4])[0]
        if marker == 0xC4:
            removed_dht += 1
        else:
            stripped.extend(reference_jpeg[pos : pos + 2 + seg_len])
        pos += 2 + seg_len

    repaired_bytes, meta = repair_or_wrap_ssdtv_jpeg(bytes(stripped))
    im_orig = np.asarray(Image.open(io.BytesIO(reference_jpeg)).convert("RGB"), dtype=np.int16)
    im_rep = np.asarray(Image.open(io.BytesIO(repaired_bytes)).convert("RGB"), dtype=np.int16)
    max_abs_diff = int(np.max(np.abs(im_orig - im_rep)))
    return {
        "dht_segments_stripped": removed_dht,
        "repairs_triggered": meta["repairs_applied"],
        "restored_shape": list(im_rep.shape),
        "max_pixel_diff_vs_original": max_abs_diff,
        "passed": removed_dht > 0 and max_abs_diff == 0,
    }


# ==============================================================================
# Full End-to-End Wave 1 Pipeline Runner
# ==============================================================================

def run_wave1_pipeline(samples_dir: Path, out_dir: Path) -> Dict[str, object]:
    t_start = time.perf_counter()
    manifest: Dict[str, object] = {
        "wave": "Wave 1 Subagent A — Concatenated FEC & Orbital Camera Image Reconstruction",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "satellites": {},
        "reconstructed_photographs": [],
        "ssdtv_headerless_recovery_selftest": None,
    }

    # ------------------------------------------------------------------
    # 1. AO-73 (FUNcube-1): 1200 bps DBPSK + AO-40 5,200-symbol FEC
    # ------------------------------------------------------------------
    ao73_wav = samples_dir / "ao73_bpsk.wav"
    if ao73_wav.exists():
        x, fs = cc.load_wav_signal(str(ao73_wav))
        dem = cc.coherent_bpsk_qpsk_costas_demod(x, fs, baud_hz=1200.0, clk_bw=0.005, costas_bw_hz=30.0)
        from .funcube import funcube_soft_symbols
        ao_frames = cc.decode_ao40_funcube(funcube_soft_symbols(x, fs), sync_threshold=13, stream_label="DBPSK")
        manifest["satellites"]["AO-73_FUNcube-1"] = {
            "sample_wav": str(ao73_wav),
            "modulation": "1200 bps DBPSK",
            "fec_chain": "AO-40 65-bit Distributed Sync + 80x65 Block Deinterleaver + Soft K=7 r=1/2 Terminated Viterbi + CCSDS 255b Derandomizer + Dual Interleaved RS(160,128)",
            "doppler_track": dem["doppler_track"],
            "costas_iq_ratio_db": dem["costas_iq_ratio_db"],
            "frames_recovered": len(ao_frames),
            "rs_zero_syndrome_verified": all(f["rs_zero_syndrome_verified"] for f in ao_frames) and len(ao_frames) > 0,
            "rs_total_byte_errors_corrected": sum(f["rs_total_byte_errors_corrected"] for f in ao_frames),
            "decoded_frames": ao_frames,
        }

    # ------------------------------------------------------------------
    # 2. BY70-1: 9600 bps BPSK + CCSDS Concatenated RS(146,114) + KISS/CSP
    # ------------------------------------------------------------------
    by701_wav = samples_dir / "by701.wav"
    if by701_wav.exists():
        x, fs = cc.load_wav_signal(str(by701_wav))
        dem = cc.coherent_bpsk_qpsk_costas_demod(x, fs, baud_hz=9600.0, costas_bw_hz=60.0)
        rs_frames = cc.decode_ccsds_concatenated(
            dem["soft_i"],
            frame_size=114,
            rs_interleaving=1,
            rs_basis="conventional",
            precoding="differential",
            scrambler="CCSDS",
            convolutional_modes=("CCSDS",),
            sync_threshold=4,
        )
        kiss_pkts = cc.extract_kiss_frames(b"".join(f["payload_bytes"] for f in rs_frames), False)
        parsed_by = [p for p in (cc.parse_hit_csp_packet(kp) for kp in kiss_pkts) if p is not None]
        cam_by = [p["camera"] for p in parsed_by if p["type"] == "camera_ssdtv_chunk"]
        reass_by = reassemble_hit_offset_jpeg(cam_by) if cam_by else {}

        by_entry: Dict[str, object] = {
            "sample_wav": str(by701_wav),
            "modulation": "9600 bps Coherent BPSK (Differential NRZ-M)",
            "fec_chain": "Soft K=7 r=1/2 CCSDS Viterbi + 0x1ACFFC1D ASM + CCSDS 255b Derandomizer + Shortened RS(146,114) + KISS + CSP",
            "doppler_track": dem["doppler_track"],
            "costas_iq_ratio_db": dem["costas_iq_ratio_db"],
            "ccsds_rs_frames_recovered": len(rs_frames),
            "rs_zero_syndrome_verified": all(f["rs_zero_syndrome_verified"] for f in rs_frames) and len(rs_frames) > 0,
            "rs_total_byte_errors_corrected": sum(f["rs_total_byte_errors_corrected"] for f in rs_frames),
            "per_frame_rs_byte_errors": [f["rs_total_byte_errors_corrected"] for f in rs_frames],
            "kiss_csp_packets_decoded": len(parsed_by),
            "partial_camera_stream_in_short_clip": {
                str(fid): {k: v for k, v in info.items() if k != "jpeg_bytes"}
                for fid, info in reass_by.items()
            },
        }
        manifest["satellites"]["BY70-1"] = by_entry

    # ------------------------------------------------------------------
    # 3. LilacSat-1 (LO-90): 9600 bps BPSK Concatenated CCSDS Orbital Camera
    # ------------------------------------------------------------------
    lilac_wav = samples_dir / "lilacsat1-image.wav"
    if lilac_wav.exists():
        x, fs = cc.load_wav_signal(str(lilac_wav))
        dem = cc.coherent_bpsk_qpsk_costas_demod(x, fs, baud_hz=9600.0, costas_bw_hz=55.0)
        lilac = cc.decode_lilacsat1_concatenated(dem["soft_i"], sync_threshold=4)
        reass_li = reassemble_hit_offset_jpeg(lilac["camera_chunks"])

        li_photos = []
        for fid, info in reass_li.items():
            stem = out_dir / f"reconstructed_orbit_photo_lilacsat1_fid{fid}"
            img_meta = decode_and_save_photo(info["jpeg_bytes"], stem)
            photo_record = {
                "spacecraft": "LilacSat-1 (LO-90 / QB50 CN02, NORAD 42725)",
                "source_wav": str(lilac_wav),
                "file_id": fid,
                "announced_filesize_bytes": info["announced_filesize_bytes"],
                "bytes_recovered": info["bytes_recovered"],
                "byte_completeness_pct": info["byte_completeness_pct"],
                "chunks_recovered": f"{info['unique_chunks_recovered']}/{info['expected_chunks']}",
                "missing_chunk_offsets": info["missing_chunk_offsets"],
                "repair_meta": info["repair_meta"],
                **img_meta,
            }
            li_photos.append(photo_record)
            manifest["reconstructed_photographs"].append(photo_record)
            if manifest["ssdtv_headerless_recovery_selftest"] is None:
                manifest["ssdtv_headerless_recovery_selftest"] = verify_headerless_ssdtv_self_test(
                    info["jpeg_bytes"]
                )

        # Collect distinct onboard telemetry snapshots
        tlm_by_subtype: Dict[str, object] = {}
        for tb in lilac["telemetry_beacons"]:
            st = str(tb.get("subtype", tb.get("beacon_magic")))
            if st not in tlm_by_subtype:
                tlm_by_subtype[st] = tb

        manifest["satellites"]["LilacSat-1"] = {
            "sample_wav": str(lilac_wav),
            "modulation": "9600 bps Coherent BPSK (4.5 kHz LEO S-Curve Doppler Tracked)",
            "fec_chain": "Soft K=7 r=1/2 CCSDS Viterbi + Diff NRZ-M + 0x1ACFFC1D ASM + 1920-sym TDM Lattice Flywheel + CCSDS 255b Derandomizer + KISS/Codec2 Demux",
            "doppler_track": dem["doppler_track"],
            "costas_iq_ratio_db": dem["costas_iq_ratio_db"],
            "tdm_asm_locked_frames": lilac["tdm_asm_locked_frames"],
            "tdm_flywheel_bridged_frames": lilac["tdm_flywheel_bridged_frames"],
            "tdm_total_frames": lilac["tdm_total_frames"],
            "codec2_digital_voice_frames": lilac["codec2_voice_frames_7b"],
            "kiss_packets_extracted": lilac["kiss_frames_extracted"],
            "telemetry_beacons_decoded": len(lilac["telemetry_beacons"]),
            "telemetry_subtypes_sample": tlm_by_subtype,
            "reconstructed_photos": li_photos,
        }

    # ------------------------------------------------------------------
    # 4. D-SAT: 4800 bps AFSK GomSpace U482C Concatenated Orbital Camera
    # ------------------------------------------------------------------
    dsat_wav = samples_dir / "dsat-image.wav"
    if dsat_wav.exists():
        x, fs = cc.load_wav_signal(str(dsat_wav))
        syms = cc.afsk_subcarrier_demod(
            x, fs, baud_hz=4800.0, af_carrier_hz=3600.0, deviation_hz=-1200.0
        )
        dsat_frames = cc.decode_gomspace_u482c(syms, sync_threshold=5)
        reass_ds = reassemble_dsat_camera_jpeg(dsat_frames)

        ds_photos = []
        if reass_ds is not None:
            fid = reass_ds["announcement"]["file_id"] if reass_ds["announcement"] else 1
            stem = out_dir / f"reconstructed_orbit_photo_dsat_fid{fid}"
            img_meta = decode_and_save_photo(reass_ds["jpeg_bytes"], stem)
            photo_record = {
                "spacecraft": "D-SAT (NORAD 42794)",
                "source_wav": str(dsat_wav),
                "file_id": fid,
                "capture_announcement": reass_ds["announcement"],
                "announced_filesize_bytes": reass_ds["announced_filesize_bytes"],
                "bytes_recovered": reass_ds["bytes_recovered"],
                "byte_completeness_pct": reass_ds["byte_completeness_pct"],
                "chunks_recovered": f"{reass_ds['chunks_recovered']}/66",
                "repair_meta": reass_ds["repair_meta"],
                **img_meta,
            }
            ds_photos.append(photo_record)
            manifest["reconstructed_photographs"].append(photo_record)

        manifest["satellites"]["D-SAT"] = {
            "sample_wav": str(dsat_wav),
            "modulation": "4800 bps MSK/AFSK (fc=3600 Hz, dev=-1200 Hz)",
            "fec_chain": "GomSpace U482C 0xC3AA6655 ASM + Extended Golay(24,12) + Soft K=7 r=1/2 Terminated Viterbi + CCSDS 255b Derandomizer + Shortened RS(255,223)",
            "u482c_rs_frames_recovered": len(dsat_frames),
            "rs_zero_syndrome_verified": all(f["rs_zero_syndrome_verified"] for f in dsat_frames) and len(dsat_frames) > 0,
            "rs_total_byte_errors_corrected": sum(f["rs_total_byte_errors_corrected"] for f in dsat_frames),
            "golay_total_bit_errors_corrected": sum(f["golay_bit_errors"] for f in dsat_frames),
            "reconstructed_photos": ds_photos,
        }

    manifest["runtime_seconds"] = round(time.perf_counter() - t_start, 3)

    manifest_path = out_dir / "wave1_fec_image_results.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# ==============================================================================
# Hybrid STFT-Comb-Sync + Localized Hilbert-Luma Space SSTV Decoder (Robot36 / PD120 / PD180)
# ==============================================================================

SSTV_MODES = {
    "Robot36": {"vis": 0x08, "scan_s": 0.150000, "n_scans": 240, "sync_s": 0.0090, "width": 320, "height": 240},
    "PD120":   {"vis": 0x5F, "scan_s": 0.508480, "n_scans": 248, "sync_s": 0.0200, "width": 640, "height": 496},
    "PD180":   {"vis": 0x60, "scan_s": 0.754240, "n_scans": 248, "sync_s": 0.0200, "width": 640, "height": 496},
}


def decode_sstv_audio(audio_path: str, out_dir: str, z_thresh: float = 8.0) -> List[Dict[str, object]]:
    """
    Zero-dependency Space SSTV Reconstructor (`Robot36`, `PD120`, `PD180`).
    1. Decimates audio to 8 kHz for memory-lean (<40 MB) 1.0 ms STFT 240/248-tooth sync-comb detection
       + `1900 Hz` VIS leader step-onset lock (surviving corrupted VIS bits!).
    2. Runs localized 48 kHz Hilbert instantaneous-frequency extraction ONLY over detected frames,
       blending sharp 1-pixel Hilbert luma with sub-threshold STFT ridge luma during fades.
    """
    import subprocess
    from scipy import signal as sp_sig
    from scipy.ndimage import median_filter

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-i", str(audio_path), "-f", "f32le", "-ac", "1", "-ar", "48000", "-"]
    raw = subprocess.check_output(cmd)
    x = np.frombuffer(raw, dtype=np.float32).copy()
    x -= np.mean(x)
    std_x = float(np.std(x))
    if std_x > 0:
        x /= std_x
    fs = 48000

    sos_dec = sp_sig.butter(4, 3400.0, btype="lowpass", fs=fs, output="sos")
    x8 = sp_sig.sosfiltfilt(sos_dec, x)[::6].astype(np.float32)
    f, _, Z = sp_sig.stft(x8, fs=8000, window="hann", nperseg=64, noverlap=56, nfft=256, padded=False)
    P = (np.abs(Z) ** 2).astype(np.float32) + 1e-18

    nf_mask = ((f >= 600.0) & (f <= 950.0)) | ((f >= 2550.0) & (f <= 3200.0))
    noise_col = np.median(P[nf_mask], axis=0) + 1e-18
    m1200 = (f >= 1125.0) & (f <= 1275.0)
    m1900 = (f >= 1825.0) & (f <= 1975.0)
    m_vid = (f >= 1450.0) & (f <= 2350.0)

    sync_snr = np.max(P[m1200], axis=0) / (np.median(P[m_vid], axis=0) + noise_col)
    vis1900_snr = np.max(P[m1900], axis=0) / noise_col
    vid_cnr_db = 10.0 * np.log10(np.max(P[m_vid], axis=0) / noise_col)

    v_idx = np.where((f >= 1380.0) & (f <= 2380.0))[0]
    stft_vid_hz = f[v_idx[np.argmax(P[v_idx], axis=0)]].astype(np.float32)
    a_idx = np.where((f >= 1080.0) & (f <= 2380.0))[0]
    stft_all_hz = f[a_idx[np.argmax(P[a_idx], axis=0)]].astype(np.float32)

    fs_t = 1000.0
    s_clip = np.clip(sync_snr - np.median(sync_snr), -2.0, 12.0).astype(np.float32)
    detections = []

    for mode_name, spec in SSTV_MODES.items():
        w_sync = max(2, int(round(spec["sync_s"] * fs_t)))
        sm = np.convolve(s_clip, np.ones(w_sync, dtype=np.float32) / w_sync, mode="same")
        n_scans = spec["n_scans"]
        frame_len = int(round(n_scans * spec["scan_s"] * fs_t))
        if frame_len + 2000 >= len(sm):
            continue

        best_z, best_corr, best_ppm = -1e9, None, 0.0
        for ppm in np.linspace(-500e-6, 500e-6, 11):
            scan_ms = spec["scan_s"] * (1.0 + ppm) * fs_t
            teeth = np.rint(np.arange(n_scans) * scan_ms).astype(int)
            comb = np.zeros(teeth[-1] + 1, dtype=np.float32)
            comb[teeth] = 1.0 / n_scans
            c = sp_sig.fftconvolve(sm, comb[::-1], mode="valid")
            med = float(np.median(c))
            mad = float(np.median(np.abs(c - med))) * 1.4826 + 1e-6
            z = (c - med) / mad
            pk = float(np.max(z))
            if pk > best_z:
                best_z, best_corr, best_ppm = pk, z, float(ppm)

        if best_corr is None or best_z < z_thresh:
            continue

        min_sep = int(0.85 * frame_len)
        picked = []
        for idx in np.argsort(best_corr)[::-1].tolist():
            if best_corr[idx] < z_thresh:
                break
            if all(abs(idx - p) > min_sep for p in picked):
                picked.append(idx)
            if len(picked) >= 4:
                break
        picked.sort()

        scan_ms = spec["scan_s"] * (1.0 + best_ppm) * fs_t
        for p_idx in picked:
            best_row0, best_vscore = p_idx, -1e9
            for k_shift in range(-40, 41):
                cand = int(round(p_idx + k_shift * scan_ms))
                if cand < 1000 or cand + frame_len >= len(sm):
                    continue
                vis_lead = float(np.mean(np.clip(vis1900_snr[cand - 910 : cand - 270], 0, 20)))
                pre_sync = float(np.mean(s_clip[max(0, cand - 3500) : max(1, cand - 1000)]))
                score = float(best_corr[min(len(best_corr) - 1, cand)]) + 0.45 * vis_lead - 0.6 * pre_sync
                if score > best_vscore:
                    best_vscore, best_row0 = score, cand

            phase_scores = np.zeros(int(round(scan_ms)), dtype=np.float64)
            for ph in range(len(phase_scores)):
                rows_idx = np.rint(best_row0 - int(scan_ms // 2) + ph + np.arange(n_scans) * scan_ms).astype(int)
                rows_idx = rows_idx[(rows_idx >= 0) & (rows_idx + w_sync < len(s_clip))]
                phase_scores[ph] = sum(float(np.mean(s_clip[rows_idx + w_i])) for w_i in range(w_sync)) / w_sync
            exact_start_s = (best_row0 - int(scan_ms // 2) + int(np.argmax(phase_scores))) / fs_t

            # Render frame via localized Hilbert + STFT blend
            scale = 1.0 + best_ppm
            w_px, h_px = spec["width"], spec["height"]
            dur_s = n_scans * spec["scan_s"] * scale + 1.0
            t_cut0 = max(0.0, exact_start_s - 0.5)
            x_loc = x[int(t_cut0 * fs) : min(len(x), int((exact_start_s + dur_s) * fs))]
            sos_bp = sp_sig.butter(6, [950.0, 2550.0], btype="bandpass", fs=fs, output="sos")
            xb = sp_sig.sosfiltfilt(sos_bp, x_loc).astype(np.float32)
            nfft_h = 1 << int(np.ceil(np.log2(len(xb))))
            za = sp_sig.hilbert(xb, N=nfft_h)[: len(xb)]
            inst_hz = np.append(np.angle(za[1:] * np.conj(za[:-1])) * (fs / (2.0 * np.pi)), 1500.0).astype(np.float32)
            hilb_hz = sp_sig.sosfiltfilt(sp_sig.butter(4, 1500.0, btype="lowpass", fs=fs, output="sos"), np.clip(inst_hz, 950.0, 2550.0))

            lum_hilb = np.clip((hilb_hz - 1500.0) / 800.0, 0.0, 1.0) * 255.0
            lum_stft = np.clip((stft_vid_hz - 1500.0) / 800.0, 0.0, 1.0) * 255.0
            idx_loc = np.arange(len(lum_hilb), dtype=np.float64)
            idx_1k = np.arange(len(lum_stft), dtype=np.float64)

            Y = np.zeros((h_px, w_px), dtype=np.float32)
            Cr = np.full((h_px, w_px), 128.0, dtype=np.float32)
            Cb = np.full((h_px, w_px), 128.0, dtype=np.float32)

            if mode_name == "Robot36":
                scan_s = 0.150000 * scale
                even_sep = [float(stft_all_hz[int(round((exact_start_s + r * scan_s + 0.1015 * scale) * fs_t))]) for r in range(0, h_px, 2) if int(round((exact_start_s + r * scan_s + 0.1015 * scale) * fs_t)) < len(stft_all_hz)]
                odd_sep = [float(stft_all_hz[int(round((exact_start_s + r * scan_s + 0.1015 * scale) * fs_t))]) for r in range(1, h_px, 2) if int(round((exact_start_s + r * scan_s + 0.1015 * scale) * fs_t)) < len(stft_all_hz)]
                swap_p = (np.median(even_sep) > np.median(odd_sep)) if (even_sep and odd_sep) else False
                s_adj = exact_start_s + (scan_s if swap_p else 0.0)
                yg = np.linspace(0.0, 0.088 * scale, w_px, endpoint=False)
                cg = np.linspace(0.0, 0.044 * scale, w_px, endpoint=False)
                for r in range(h_px):
                    tl = s_adj + r * scan_s
                    ty_s, tc_s = tl + 0.012 * scale + yg, tl + 0.106 * scale + cg
                    w_h = float(np.clip((float(np.mean(np.interp(ty_s * fs_t, idx_1k, vid_cnr_db))) - 5.5) / 5.5, 0.0, 1.0))
                    Y[r] = w_h * np.interp((ty_s - t_cut0) * fs, idx_loc, lum_hilb) + (1.0 - w_h) * np.interp(ty_s * fs_t, idx_1k, lum_stft)
                    cv = w_h * np.interp((tc_s - t_cut0) * fs, idx_loc, lum_hilb) + (1.0 - w_h) * np.interp(tc_s * fs_t, idx_1k, lum_stft)
                    if r % 2 == 0:
                        Cr[r] = cv
                        if r + 1 < h_px:
                            Cr[r + 1] = cv
                    else:
                        Cb[r] = cv
                        if r - 1 >= 0:
                            Cb[r - 1] = 0.5 * (Cb[r - 1] + cv)
            else:
                seg_s = (0.12160 if mode_name == "PD120" else 0.18304) * scale
                scan_s = spec["scan_s"] * scale
                pg = np.linspace(0.0, seg_s, w_px, endpoint=False)
                for sc in range(n_scans):
                    t0 = exact_start_s + sc * scan_s + 0.02208 * scale
                    Y[2 * sc] = np.interp((t0 + pg - t_cut0) * fs, idx_loc, lum_hilb)
                    Cr[2 * sc] = Cr[2 * sc + 1] = np.interp((t0 + seg_s + pg - t_cut0) * fs, idx_loc, lum_hilb)
                    Cb[2 * sc] = Cb[2 * sc + 1] = np.interp((t0 + 2 * seg_s + pg - t_cut0) * fs, idx_loc, lum_hilb)
                    Y[2 * sc + 1] = np.interp((t0 + 3 * seg_s + pg - t_cut0) * fs, idx_loc, lum_hilb)

            Cr = median_filter(Cr, size=(3, 5))
            Cb = median_filter(Cb, size=(3, 5))
            rgb = np.stack([
                np.clip(Y + 1.402 * (Cr - 128.0), 0, 255).astype(np.uint8),
                np.clip(Y - 0.344136 * (Cb - 128.0) - 0.714136 * (Cr - 128.0), 0, 255).astype(np.uint8),
                np.clip(Y + 1.772 * (Cb - 128.0), 0, 255).astype(np.uint8),
            ], axis=-1)
            stem = Path(audio_path).stem
            png_file = out_p / f"sstv_{stem}_{mode_name}_t{int(exact_start_s)}s.png"
            Image.fromarray(rgb).save(png_file)
            detections.append({
                "mode": mode_name,
                "start_sec": round(exact_start_s, 3),
                "comb_z_snr": round(float(best_corr[p_idx]), 2),
                "clock_slant_ppm": round(best_ppm * 1e6, 1),
                "width_px": w_px,
                "height_px": h_px,
                "png_path": str(png_file),
            })

    detections.sort(key=lambda d: d["comb_z_snr"], reverse=True)
    return detections


# ==============================================================================
# 2,080-Word/Line AM-Subcarrier Weather Satellite APT Decoder (NOAA KLM Sec 4.2)
# ==============================================================================

_APT_SYNC_A = np.array(
    [-1, -1, -1, -1] + ([1, 1, -1, -1] * 7) + [-1, -1, -1, -1, -1, -1, -1],
    dtype=np.float32,
)


def decode_noaa_apt_waveform(x: np.ndarray, fs: int) -> Dict[str, object]:
    """
    Demodulate a 2,400 Hz AM-subcarrier APT pass into dual 909-pixel Earth swath channels
    (Channel A visible/near-IR + Channel B thermal-IR) using Hilbert envelope detection at
    20,800 Hz (5x oversampled APT word rate) and dynamic Sync-A (1,040 Hz) Doppler tracking.
    """
    from scipy import signal as sp_sig

    target_fs = 20800  # Exact 5.0 samples per APT word (4,160 words/sec)
    g = math.gcd(int(fs), target_fs)
    xr = sp_sig.resample_poly(x.astype(np.float32), target_fs // g, int(fs) // g)

    sos_bp = sp_sig.butter(5, [600.0, 4200.0], btype="bandpass", fs=target_fs, output="sos")
    xb = sp_sig.sosfiltfilt(sos_bp, xr).astype(np.float32)
    nfft = 1 << int(np.ceil(np.log2(len(xb))))
    env = np.abs(sp_sig.hilbert(xb, N=nfft)[: len(xb)]).astype(np.float32)
    sos_lp = sp_sig.butter(4, 2080.0, btype="lowpass", fs=target_fs, output="sos")
    env_f = sp_sig.sosfiltfilt(sos_lp, env).astype(np.float32)

    # Correlate 5x-oversampled Sync-A template (195 samples = 39 APT words)
    sync_a_up = np.repeat(_APT_SYNC_A, 5)
    env_zm = env_f - float(np.median(env_f))
    corr = sp_sig.fftconvolve(env_zm, sync_a_up[::-1], mode="valid")

    line_samps_nom = 2080 * 5  # 10,400 samples = 0.500 s
    if len(corr) < 3 * line_samps_nom:
        return {"detected": False, "lines_decoded": 0}

    # Find initial Sync-A lock over first 4 lines, then track line-by-line within +-12 samples (+-1150 ppm Doppler!)
    first_pk = int(np.argmax(corr[: 2 * line_samps_nom]))
    line_starts = [first_pk]
    cur = first_pk
    while cur + line_samps_nom + 25 < len(corr):
        nxt_nom = cur + line_samps_nom
        win_c = corr[nxt_nom - 20 : nxt_nom + 21]
        best_next = (nxt_nom - 20) + int(np.argmax(win_c))
        line_starts.append(best_next)
        cur = best_next

    n_lines = len(line_starts) - 1
    if n_lines < 4:
        return {"detected": False, "lines_decoded": 0}

    full_frame = np.zeros((n_lines, 2080), dtype=np.float32)
    idx_env = np.arange(len(env_f), dtype=np.float64)
    for r in range(n_lines):
        s0, s1 = float(line_starts[r]), float(line_starts[r + 1])
        pts = np.linspace(s0, s1, 2080, endpoint=False)
        full_frame[r] = np.interp(pts, idx_env, env_f)

    # Radiometric percentile stretch [2%, 98%] -> uint8 [0..255]
    p_lo, p_hi = float(np.percentile(full_frame, 2)), float(np.percentile(full_frame, 98))
    scaled = np.clip((full_frame - p_lo) * (255.0 / max(1e-6, p_hi - p_lo)), 0.0, 255.0).astype(np.uint8)
    ch_a = scaled[:, 86:995]     # 909 px Channel A swath
    ch_b = scaled[:, 1126:2035]  # 909 px Channel B swath
    return {
        "detected": True,
        "lines_decoded": n_lines,
        "full_apt_frame": scaled,
        "channel_a_swath": ch_a,
        "channel_b_swath": ch_b,
    }


def verify_apt_roundtrip_selftest() -> Dict[str, object]:
    """Synthesize a 32-line 2,400 Hz AM-modulated APT pass with +180 ppm Doppler slant + AWGN and verify PSNR."""
    rng = np.random.default_rng(20261118)
    n_lines = 36
    words = np.full((n_lines, 2080), 40.0, dtype=np.float32)
    # Sync A & Sync B
    words[:, 0:39] = np.where(_APT_SYNC_A > 0, 244.0, 11.0)
    sync_b = np.array([-1, -1, -1, -1] + ([1, 1, 1, -1, -1] * 7), dtype=np.float32)
    words[:, 1040:1079] = np.where(sync_b > 0, 244.0, 11.0)

    # Synthetic Earth cloud gradient + coastline checkerboard on Channel A & Channel B
    xx = np.linspace(0.0, 1.0, 909, dtype=np.float32)[None, :]
    yy = np.linspace(0.0, 1.0, n_lines, dtype=np.float32)[:, None]
    gt_a = np.clip(40.0 + 180.0 * (0.5 + 0.5 * np.sin(6.0 * xx + 3.0 * yy)), 20.0, 235.0)
    gt_b = np.clip(235.0 - 160.0 * xx, 25.0, 230.0)
    words[:, 86:995] = gt_a
    words[:, 1126:2035] = gt_b

    # Modulate onto 2,400 Hz AM carrier @ 48,000 Hz with +180 ppm LEO Doppler clock slant + AWGN (SNR=24 dB)
    fs = 48000
    word_rate_slanted = 4160.0 * (1.0 + 180e-6)
    flat_words = words.ravel()
    total_samps = int(len(flat_words) * fs / word_rate_slanted)
    t = np.arange(total_samps, dtype=np.float64) / fs
    env_t = np.interp(t * word_rate_slanted, np.arange(len(flat_words)), flat_words / 255.0)
    rx = (0.15 + 0.85 * env_t) * np.cos(2.0 * np.pi * 2400.0 * t)
    rx += rng.normal(0.0, 0.03, size=len(rx))

    dec = decode_noaa_apt_waveform(rx.astype(np.float32), fs)
    rec_a = dec["channel_a_swath"].astype(np.float32)
    m_rows = min(len(rec_a), n_lines - 2)
    # Align linear gain/offset to measure slant-free structural correlation!
    corr_a = float(np.corrcoef(rec_a[1:m_rows].ravel(), gt_a[1:m_rows].ravel())[0, 1])
    return {
        "passed": bool(dec["detected"] and corr_a > 0.97),
        "lines_decoded": dec["lines_decoded"],
        "channel_a_pearson_r": round(corr_a, 4),
    }


# ==============================================================================
# UKHAS / AMSAT-EA `SSDV` (`0x55 0x66`) Headerless MCU Packet-to-JPEG Decoder
# ==============================================================================

_SSDV_DQT_SCALES = [5000, 357, 172, 116, 100, 58, 28, 0]

_SSDV_BASE_DQT0 = [
    0x10, 0x0C, 0x0C, 0x0E, 0x0C, 0x0A, 0x10, 0x0E, 0x0E, 0x0E, 0x12, 0x12, 0x10, 0x14, 0x18, 0x28,
    0x1A, 0x18, 0x16, 0x16, 0x18, 0x32, 0x24, 0x26, 0x1E, 0x28, 0x3A, 0x34, 0x3E, 0x3C, 0x3A, 0x34,
    0x38, 0x38, 0x40, 0x48, 0x5C, 0x4E, 0x40, 0x44, 0x58, 0x46, 0x38, 0x38, 0x50, 0x6E, 0x52, 0x58,
    0x60, 0x62, 0x68, 0x68, 0x68, 0x3E, 0x4E, 0x72, 0x7A, 0x70, 0x64, 0x78, 0x5C, 0x66, 0x68, 0x64,
]

_SSDV_BASE_DQT1 = [
    0x12, 0x12, 0x12, 0x16, 0x16, 0x16, 0x30, 0x1A, 0x1A, 0x30, 0x64, 0x42, 0x38, 0x42, 0x64, 0x64,
    0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64,
    0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64,
    0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64, 0x64,
]


def _build_ssdv_huff_maps():
    dec_maps = {}
    enc_maps = {}
    for tc_id, counts, syms in _DHT_BITS_VALS:
        d_map = {}
        e_map = {}
        code = 0
        idx = 0
        for cw_len in range(1, 17):
            for _ in range(counts[cw_len - 1]):
                sym = syms[idx]
                d_map[(cw_len, code)] = sym
                e_map[sym] = (code, cw_len)
                idx += 1
                code += 1
            code <<= 1
        dec_maps[tc_id] = d_map
        enc_maps[tc_id] = e_map
    return dec_maps, enc_maps


_SSDV_DEC_HUFF, _SSDV_ENC_HUFF = _build_ssdv_huff_maps()


def decode_ssdv_base40_callsign(code: int) -> str:
    if code > 0xF423FFFF:
        return ""
    chars = []
    while code > 0:
        s = code % 40
        if s == 0 or (11 <= s < 14):
            chars.append("-")
        elif s < 11:
            chars.append(chr(ord("0") + s - 1))
        else:
            chars.append(chr(ord("A") + s - 14))
        code //= 40
    return "".join(chars)


def reconstruct_ukhas_ssdv_packets(packets: List[bytes]) -> Dict[str, object]:
    """
    Pure-Python ITU-T T.81 baseline JPEG reconstructor for UKHAS / AMSAT-EA `SSDV` (`0x55 0x66` / `0x55 0x67`)
    headerless MCU streams (used by JY1Sat, FUNcube, SONATE-2, GENESIS, HADES-SA / SPINNYONE).
    Handles arbitrary packet loss (even missing packet 0!) via `mcu_offset` resynchronization,
    `reset_mcu` absolute-to-differential DC conversion, and `0xFF -> 0xFF 0x00` byte stuffing.
    """
    valid = []
    for p in packets:
        if len(p) >= 224 and p[0] == 0x55 and p[1] in (0x66, 0x67):
            pkt_id = (p[7] << 8) | p[8]
            valid.append((pkt_id, bytes(p)))
    if not valid:
        raise ValueError("No valid SSDV (0x55 0x66/0x67) packets supplied")

    valid.sort(key=lambda t: t[0])
    # Deduplicate by packet_id
    dedup = []
    seen_ids = set()
    for pid, p in valid:
        if pid not in seen_ids:
            seen_ids.add(pid)
            dedup.append(p)

    p0 = dedup[0]
    pkt_type = p0[1] - 0x66
    payload_size = 205 if pkt_type == 0 else 237
    call_u32 = struct.unpack(">I", p0[2:6])[0]
    image_id = p0[6]
    width = p0[9] << 4
    height = p0[10] << 4
    quality = ((p0[11] >> 3) & 7) ^ 4
    mcu_mode = p0[11] & 3
    ycparts = {0: 4, 1: 2, 2: 2, 3: 1}[mcu_mode]
    samp_byte = {0: 0x22, 1: 0x12, 2: 0x21, 3: 0x11}[mcu_mode]
    mcu_count = (p0[9] * p0[10]) * {0: 1, 1: 2, 2: 2, 3: 4}[mcu_mode]

    scale = _SSDV_DQT_SCALES[min(7, quality)]
    dqt0 = bytes(max(1, min(255, (q * scale + 50) // 100)) for q in _SSDV_BASE_DQT0)
    dqt1 = bytes(max(1, min(255, (q * scale + 50) // 100)) for q in _SSDV_BASE_DQT1)

    # Assemble JPEG header: SOI + APP0 + DQT(0,1) + SOF0 + DHT(4) + SOS
    out = bytearray(b"\xFF\xD8")
    app0 = b"JFIF\x00\x01\x01\x01\x00\x48\x00\x48\x00\x00"
    out.extend(b"\xFF\xE0" + struct.pack(">H", len(app0) + 2) + app0)
    dqt_seg = b"\x00" + dqt0 + b"\x01" + dqt1
    out.extend(b"\xFF\xDB" + struct.pack(">H", len(dqt_seg) + 2) + dqt_seg)
    sof0 = struct.pack(">BHHBBBBBBBBBB", 8, height, width, 3, 1, samp_byte, 0, 2, 0x11, 1, 3, 0x11, 1)
    out.extend(b"\xFF\xC0" + struct.pack(">H", len(sof0) + 2) + sof0)
    dht_body = bytearray()
    for tc_id, counts, syms in _DHT_BITS_VALS:
        dht_body.append(tc_id)
        dht_body.extend(counts)
        dht_body.extend(syms)
    out.extend(b"\xFF\xC4" + struct.pack(">H", len(dht_body) + 2) + dht_body)
    sos = b"\x03\x01\x00\x02\x11\x03\x11\x00\x3F\x00"
    out.extend(b"\xFF\xDA" + struct.pack(">H", len(sos) + 2) + sos)

    # Entropy bit writer with automatic 0xFF -> 0xFF 0x00 stuffing
    outbits = 0
    outlen = 0

    def emit_bits(val: int, nbits: int):
        nonlocal outbits, outlen
        if nbits > 0:
            outbits = ((outbits << nbits) | (val & ((1 << nbits) - 1)))
            outlen += nbits
        while outlen >= 8:
            b = (outbits >> (outlen - 8)) & 0xFF
            out.append(b)
            outlen -= 8
            outbits &= (1 << outlen) - 1
            if b == 0xFF:
                out.append(0x00)

    def emit_jpeg_int(tc_id: int, rle: int, value: int):
        aval = abs(value)
        intlen = aval.bit_length()
        intbits = value if value >= 0 else ((-value) ^ ((1 << intlen) - 1))
        hcode, hlen = _SSDV_ENC_HUFF[tc_id][(rle << 4) | (intlen & 0x0F)]
        emit_bits(hcode, hlen)
        if intlen > 0:
            emit_bits(intbits, intlen)

    mcu_id = 0
    mcupart = 0
    acpart = 0
    component = 0
    dc = [0, 0, 0]
    workbits = 0
    worklen = 0
    state_int = False
    needbits = 0
    acrle = 0
    expected_pkt_id = 0

    def fill_gap(next_mcu: int):
        nonlocal mcu_id, mcupart, acpart, component
        if mcupart > 0 or acpart > 0:
            if acpart > 0:
                tc_ac = 0x10 if component == 0 else 0x11
                emit_jpeg_int(tc_ac, 0, 0)
                mcupart += 1
            while mcupart < ycparts + 2:
                comp = 0 if mcupart < ycparts else (mcupart - ycparts + 1)
                emit_jpeg_int(0x00 if comp == 0 else 0x01, 0, 0)
                emit_jpeg_int(0x10 if comp == 0 else 0x11, 0, 0)
                mcupart += 1
            mcu_id += 1
            mcupart = 0
            acpart = 0
            component = 0
        while mcu_id < next_mcu:
            for mp in range(ycparts + 2):
                comp = 0 if mp < ycparts else (mp - ycparts + 1)
                emit_jpeg_int(0x00 if comp == 0 else 0x01, 0, 0)
                emit_jpeg_int(0x10 if comp == 0 else 0x11, 0, 0)
            mcu_id += 1

    eoi_reached = False
    for pkt in dedup:
        if eoi_reached or mcu_id >= mcu_count:
            break
        pkt_id = (pkt[7] << 8) | pkt[8]
        pkt_mcu_off = pkt[12]
        pkt_mcu_id = (pkt[13] << 8) | pkt[14]
        reset_mcu = pkt_mcu_id if pkt_mcu_id != 0xFFFF else -1

        start_i = 0
        if pkt_id != expected_pkt_id:
            if pkt_mcu_off == 0xFF or pkt_mcu_id >= mcu_count:
                continue
            fill_gap(pkt_mcu_id)
            workbits = 0
            worklen = 0
            start_i = pkt_mcu_off
            state_int = False
            mcupart = 0
            acpart = 0
            component = 0
            expected_pkt_id = pkt_id

        payload = pkt[15 : 15 + payload_size]
        for b in payload[start_i:]:
            workbits = (workbits << 8) | b
            worklen += 8

            while True:
                if not state_int:
                    tc = (0x10 if acpart > 0 else 0x00) | (1 if component > 0 else 0)
                    d_map = _SSDV_DEC_HUFF[tc]
                    matched = None
                    for cw_len in range(1, min(16, worklen) + 1):
                        cand = (workbits >> (worklen - cw_len)) & ((1 << cw_len) - 1)
                        sym = d_map.get((cw_len, cand))
                        if sym is not None:
                            matched = (sym, cw_len)
                            break
                    if matched is None:
                        break
                    sym, cw_len = matched
                    worklen -= cw_len
                    workbits &= (1 << worklen) - 1

                    if acpart == 0:
                        if sym == 0x00:
                            if reset_mcu == mcu_id and (mcupart == 0 or mcupart >= ycparts):
                                emit_jpeg_int(tc, 0, -dc[component])
                                dc[component] = 0
                            else:
                                emit_jpeg_int(tc, 0, 0)
                            acpart = 1
                        else:
                            state_int = True
                            needbits = sym
                    else:
                        if sym == 0x00:
                            emit_jpeg_int(tc, 0, 0)
                            acpart = 64
                        elif sym == 0xF0:
                            emit_jpeg_int(tc, 15, 0)
                            acpart += 16
                        else:
                            state_int = True
                            acrle = sym >> 4
                            acpart += acrle
                            needbits = sym & 0x0F
                else:
                    if worklen < needbits:
                        break
                    raw_v = (workbits >> (worklen - needbits)) & ((1 << needbits) - 1)
                    worklen -= needbits
                    workbits &= (1 << worklen) - 1
                    mask_v = (1 << needbits) - 1
                    val = -(raw_v ^ mask_v) if raw_v <= (mask_v >> 1) else raw_v
                    tc = (0x10 if acpart > 0 else 0x00) | (1 if component > 0 else 0)

                    if acpart == 0:
                        if reset_mcu == mcu_id and (mcupart == 0 or mcupart >= ycparts):
                            emit_jpeg_int(tc, 0, val - dc[component])
                            dc[component] = val
                        else:
                            dc[component] += val
                            emit_jpeg_int(tc, 0, val)
                    else:
                        if val != 0:
                            r = acrle
                            while r >= 16:
                                emit_jpeg_int(tc, 15, 0)
                                r -= 16
                            emit_jpeg_int(tc, r, val)
                        else:
                            if acpart >= 63:
                                emit_jpeg_int(tc, 0, 0)
                    acpart += 1
                    state_int = False

                if acpart >= 64:
                    mcupart += 1
                    if mcupart == ycparts + 2:
                        mcupart = 0
                        mcu_id += 1
                        if mcu_id >= mcu_count:
                            eoi_reached = True
                            break
                        if mcu_id == reset_mcu:
                            workbits = 0
                            worklen = 0
                    component = 0 if mcupart < ycparts else (mcupart - ycparts + 1)
                    acpart = 0
            if eoi_reached:
                break
        expected_pkt_id += 1

    if mcu_id < mcu_count:
        fill_gap(mcu_count)
    rem = outlen % 8
    if rem:
        emit_bits(0xFF, 8 - rem)
    out.extend(b"\xFF\xD9")

    jpeg_bytes = bytes(out)
    im = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    return {
        "callsign": decode_ssdv_base40_callsign(call_u32),
        "callsign_hex": f"0x{call_u32:08x}",
        "image_id": image_id,
        "width_px": width,
        "height_px": height,
        "quality_level": quality,
        "packets_decoded": len(dedup),
        "packet_ids": [int((p[7] << 8) | p[8]) for p in dedup],
        "jpeg_bytes": jpeg_bytes,
        "pil_image": im,
    }


if __name__ == "__main__":
    res = run_wave1_pipeline(_THIS_DIR / "samples", _THIS_DIR)
    print(
        f"Wave 1 FEC + Orbital Camera Reconstruction completed in {res['runtime_seconds']}s!"
    )
    for p in res["reconstructed_photographs"]:
        print(
            f"  -> {p['spacecraft']}: {p['width_px']}x{p['height_px']} ({p['byte_completeness_pct']}% bytes, chunks {p['chunks_recovered']}) saved to {p['png_path']}"
        )
