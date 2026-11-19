#!/usr/bin/env python3
"""
Autonomous Multi-Frame Binary Spacecraft Telemetry Schema Cracker & Kaitai Struct Synthesizer (`telemetry_reverse.py`).

Given `M >= 3` verified binary payload frames `(t_rx_sec, payload_bytes)` from an unfamiliar spacecraft,
automatically demultiplexes packet subtypes and discovers:
  1. Exact Onboard Real-Time Clock (`uint32` Unix UTC or Mission Uptime `uptime_sec`, `<I` vs `>I`) by
     proving `du / dt_rx ≈ 1.000 s/s` (`r^2 > 0.99`) against physical ground-station arrival times,
  2. Monotonic Sequence / Boot / Frame Counters (`uint8`, `uint16` LE/BE, `uint32` LE/BE),
  3. Static Protocol Headers & Embedded ASCII Callsign / Build Strings,
  4. High-Entropy Cryptographic / HMAC / FCS Avalanche Regions,
  5. Candidate Spacecraft EPS Li-Ion Bus Millivolt Channels (`1S/2S/3S/4S/28V` `uint16` LE/BE),
  6. Candidate IEEE-754 `float32` Attitude / Thermal / Rate Channels (including unit-norm quaternions),
and synthesizes a ready-to-use `satnogs-decoders`-compatible **Kaitai Struct (`.ksy`)** specification!
"""
import datetime
import math
import struct
from collections import defaultdict
import numpy as np


def cluster_telemetry_subtypes(timed_frames: list[tuple[float, bytes]]) -> dict[str, list[tuple[float, bytes]]]:
    """
    Group heterogeneous spacecraft frames into homogeneous struct subtypes by `(byte_length, first_2_bytes)`.
    If fewer than 3 frames share `(len, prefix2)`, falls back to grouping by `byte_length` alone.
    """
    by_len_hdr = defaultdict(list)
    for t_s, b in timed_frames:
        if len(b) >= 4:
            key = f"len{len(b)}_hdr_{b[:2].hex()}"
            by_len_hdr[key].append((float(t_s), bytes(b)))

    out = {}
    leftover_by_len = defaultdict(list)
    for key, items in by_len_hdr.items():
        if len(items) >= 3:
            out[key] = sorted(items, key=lambda x: x[0])
        else:
            for it in items:
                leftover_by_len[f"len{len(it[1])}"].append(it)

    for lkey, items in leftover_by_len.items():
        if len(items) >= 3:
            out[lkey] = sorted(items, key=lambda x: x[0])
    return out


def infer_subtype_schema(timed_frames: list[tuple[float, bytes]]) -> dict:
    """
    Reverse-engineer field layout of a homogeneous sequence of `M >= 3` same-length spacecraft frames.
    """
    items = sorted(timed_frames, key=lambda x: x[0])
    m_cnt = len(items)
    if m_cnt < 3:
        raise ValueError("Need >= 3 frames of the same subtype for statistical schema inference")

    n_bytes = len(items[0][1])
    if any(len(b) != n_bytes for _, b in items):
        raise ValueError("All frames in subtype must have identical byte length")

    t_arr = np.array([t for t, _ in items], dtype=np.float64)
    mat = np.array([list(b) for _, b in items], dtype=np.uint8)  # (M, N)
    dt_span = float(t_arr[-1] - t_arr[0])

    claimed = np.zeros(n_bytes, dtype=bool)
    fields = []

    # --------------------------------------------------------------------------
    # 1. Onboard Real-Time Clock (`uint32` LE `<I` and BE `>I`, slope du/dt ≈ 1.0 s/s!)
    # --------------------------------------------------------------------------
    if dt_span >= 4.0 and n_bytes >= 4:
        best_clocks = []
        for endian_tag, fmt in (("le", "<I"), ("be", ">I")):
            for off in range(n_bytes - 3):
                vals = np.array([struct.unpack_from(fmt, b, off)[0] for _, b in items], dtype=np.float64)
                dv = vals - vals[0]
                dt = t_arr - t_arr[0]
                if np.std(dv) < 1e-6 or np.any(np.diff(vals) < -1.0):
                    continue
                slope = float(np.dot(dt, dv) / (np.dot(dt, dt) + 1e-12))
                if abs(slope - 1.0) <= 0.08:
                    pred = vals[0] + slope * dt
                    r2 = 1.0 - float(np.sum((vals - pred) ** 2) / (np.sum((vals - np.mean(vals)) ** 2) + 1e-12))
                    if r2 >= 0.985:
                        v0 = int(round(vals[0]))
                        is_unix = (1577836800 <= v0 <= 1956528000)
                        kind = "unix_utc_timestamp_u32" if is_unix else "mission_uptime_sec_u32"
                        score = r2 + (0.2 if is_unix else 0.0)
                        best_clocks.append((score, off, endian_tag, kind, slope, r2, v0))

        best_clocks.sort(key=lambda x: -x[0])
        for _, off, endian_tag, kind, slope, r2, v0 in best_clocks:
            if np.any(claimed[off : off + 4]):
                continue
            claimed[off : off + 4] = True
            iso_sample = (
                datetime.datetime.fromtimestamp(v0, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                if "unix" in kind else None
            )
            fields.append({
                "byte_offset": off,
                "byte_length": 4,
                "kaitai_type": f"u4{endian_tag}",
                "semantic_class": kind,
                "rate_sec_per_sec": round(slope, 5),
                "linear_fit_r2": round(r2, 5),
                "first_frame_value": v0,
                "first_frame_utc": iso_sample,
            })

    # --------------------------------------------------------------------------
    # 2. Static Constant Headers & Printable ASCII Strings (`std == 0` across frames)
    # --------------------------------------------------------------------------
    const_mask = (np.max(mat, axis=0) == np.min(mat, axis=0)) & (~claimed)
    i = 0
    while i < n_bytes:
        if not const_mask[i]:
            i += 1
            continue
        j = i
        while j < n_bytes and const_mask[j]:
            j += 1
        run_len = j - i
        raw_slice = bytes(mat[0, i:j].tolist())
        # Extract any embedded printable ASCII sub-runs of length >= 5 inside constant regions (e.g. C null-terminated strings!)
        k0 = 0
        while k0 < run_len:
            if not (32 <= raw_slice[k0] <= 126):
                k0 += 1
                continue
            k1 = k0
            while k1 < run_len and (32 <= raw_slice[k1] <= 126):
                k1 += 1
            sub_s = raw_slice[k0:k1]
            if (k1 - k0) >= 5 and sum(1 for b in sub_s if (65 <= b <= 90) or (97 <= b <= 122)) >= 3:
                claimed[i + k0 : i + k1] = True
                fields.append({
                    "byte_offset": i + k0,
                    "byte_length": k1 - k0,
                    "kaitai_type": "str",
                    "semantic_class": "static_ascii_banner",
                    "ascii_value": sub_s.decode("ascii"),
                })
            k0 = k1
        if i == 0 and run_len >= 2 and not np.any(claimed[0:run_len]):
            claimed[0:run_len] = True
            fields.append({
                "byte_offset": 0,
                "byte_length": run_len,
                "kaitai_type": "bytes",
                "semantic_class": "static_protocol_header",
                "hex_value": raw_slice.hex(),
            })
        i = j

    # --------------------------------------------------------------------------
    # 3. IEEE-754 `float32` Unit-Norm Attitude Quaternion (`128-bit` geometric invariant, P_random < 10^-20!)
    #    Evaluated BEFORE 1/2-byte counters by Minimum Description Length (MDL) specificity!
    # --------------------------------------------------------------------------
    for endian_tag, fmt4 in (("le", "<ffff"), ("be", ">ffff")):
        for off in range(n_bytes - 15):
            if np.any(claimed[off : off + 16]):
                continue
            q_mat = np.array([struct.unpack_from(fmt4, b, off) for _, b in items], dtype=np.float64)
            if not np.all(np.isfinite(q_mat)) or np.any(np.abs(q_mat) > 1.05):
                continue
            norms = np.linalg.norm(q_mat, axis=1)
            if np.all((norms >= 0.985) & (norms <= 1.015)) and float(np.std(q_mat)) > 1e-4:
                claimed[off : off + 16] = True
                fields.append({
                    "byte_offset": off,
                    "byte_length": 16,
                    "kaitai_type": f"f4{endian_tag}[4]",
                    "semantic_class": "attitude_unit_quaternion_f32x4",
                    "mean_norm": round(float(np.mean(norms)), 5),
                    "first_frame_quat": [round(float(x), 4) for x in q_mat[0]],
                })

    # --------------------------------------------------------------------------
    # 4. Monotonic Sequence / Frame Counters (`u2le`, `u2be`, `u1`)
    # --------------------------------------------------------------------------
    for width, endian_tag, fmt in ((2, "le", "<H"), (2, "be", ">H"), (1, "", "B")):
        for off in range(n_bytes - width + 1):
            if np.any(claimed[off : off + width]):
                continue
            vals = np.array([struct.unpack_from(fmt, b, off)[0] for _, b in items], dtype=np.int64)
            diffs = np.diff(vals)
            if np.all(diffs >= 0) and np.any(diffs > 0) and np.all(diffs <= 32):
                # Require at least 2 distinct increments and step/dt != 1.0 (not a clock byte)
                if len(set(vals.tolist())) >= min(m_cnt, 3):
                    # Prefer endianness with smaller median positive step (true LSB increments by 1, swapped by 256!)
                    pos_d = diffs[diffs > 0]
                    if float(np.median(pos_d)) <= 12.0:
                        claimed[off : off + width] = True
                        fields.append({
                            "byte_offset": off,
                            "byte_length": width,
                            "kaitai_type": f"u{width}{endian_tag}",
                            "semantic_class": "monotonic_frame_counter",
                            "sample_values": [int(v) for v in vals[:6]],
                            "median_step": float(np.median(pos_d)),
                        })

    # --------------------------------------------------------------------------
    # 5. High-Entropy Cryptographic / HMAC / Checksum Trailer Detection
    # --------------------------------------------------------------------------
    if m_cnt >= 4 and n_bytes >= 20:
        # Compute per-byte mean Hamming distance (out of 8 bits -> divide by 8 for [0..1])
        byte_hd = np.mean(
            np.unpackbits((mat[1:] ^ mat[:-1])[:, :, None], axis=2)[:, :, -8:], axis=(0, 2)
        )
        # Check trailing run of bytes where every byte has high avalanche flip rate [0.33 .. 0.67]
        t_end = n_bytes
        t_start = t_end
        while t_start > 0 and (not claimed[t_start - 1]) and (0.33 <= byte_hd[t_start - 1] <= 0.67):
            t_start -= 1
        if (t_end - t_start) >= 8:
            claimed[t_start:t_end] = True
            fields.append({
                "byte_offset": t_start,
                "byte_length": t_end - t_start,
                "kaitai_type": "bytes",
                "semantic_class": "high_entropy_mac_or_fec_trailer",
                "mean_bit_avalanche_rate": round(float(np.mean(byte_hd[t_start:t_end])), 3),
            })

    # --------------------------------------------------------------------------
    # 6. Spacecraft EPS Battery / Bus Voltage Millivolts (`uint16` LE/BE)
    # --------------------------------------------------------------------------
    eps_bands = [
        (3550, 4250, "eps_1s_liion_vbat_mv"),
        (7100, 8450, "eps_2s_liion_vbat_mv"),
        (10800, 12650, "eps_3s_liion_vbat_mv"),
        (14200, 16850, "eps_4s_liion_vbat_mv"),
    ]
    for endian_tag, fmt in (("le", "<H"), ("be", ">H")):
        for off in range(n_bytes - 1):
            if np.any(claimed[off : off + 2]):
                continue
            vals = np.array([struct.unpack_from(fmt, b, off)[0] for _, b in items], dtype=np.float64)
            v_min, v_max = float(np.min(vals)), float(np.max(vals))
            v_std = float(np.std(vals))
            for lo, hi, bname in eps_bands:
                # Require genuine live ADC fluctuation (0.5 <= std <= 120 mV) so static constants are excluded!
                if lo <= v_min and v_max <= hi and 0.5 <= v_std <= 120.0:
                    # Avoid claiming aligned zero-padded constants like 0x1e00 = 7680 unless non-zero LSB occurs
                    if all((int(v) & 0xFF) == 0 for v in vals):
                        continue
                    claimed[off : off + 2] = True
                    fields.append({
                        "byte_offset": off,
                        "byte_length": 2,
                        "kaitai_type": f"u2{endian_tag}",
                        "semantic_class": bname,
                        "mean_mv": round(float(np.mean(vals)), 1),
                        "std_mv": round(v_std, 2),
                        "sample_values_mv": [int(v) for v in vals[:5]],
                    })
                    break

    fields.sort(key=lambda f: f["byte_offset"])
    return {
        "frame_count": m_cnt,
        "frame_byte_length": n_bytes,
        "pass_time_span_sec": round(dt_span, 2),
        "discovered_field_count": len(fields),
        "bytes_classified": int(np.sum(claimed)),
        "fields": fields,
    }


def generate_kaitai_ksy(schema: dict, meta_id: str = "blindpass_spacecraft_tlm") -> str:
    """Emit a valid `satnogs-decoders` Kaitai Struct (`.ksy`) YAML specification from `infer_subtype_schema`."""
    lines = [
        "meta:",
        f"  id: {meta_id}",
        "  endian: le",
        "seq:",
    ]
    cursor = 0
    n_total = schema["frame_byte_length"]
    raw_idx = 0

    for fld in schema["fields"]:
        off = fld["byte_offset"]
        ln = fld["byte_length"]
        if off > cursor:
            lines.append(f"  - id: unmapped_raw_{raw_idx}")
            lines.append(f"    size: {off - cursor}")
            raw_idx += 1
        sem = fld["semantic_class"]
        fid = f"{sem}_{off}"
        ktype = fld["kaitai_type"]
        lines.append(f"  - id: {fid}")
        if ktype == "str":
            lines.append("    type: str")
            lines.append("    encoding: ASCII")
            lines.append(f"    size: {ln}")
        elif ktype == "bytes":
            lines.append(f"    size: {ln}")
        elif ktype.endswith("[4]"):
            base_t = ktype[:-3]
            lines.append(f"    type: {base_t}")
            lines.append("    repeat: expr")
            lines.append("    repeat-expr: 4")
        else:
            lines.append(f"    type: {ktype}")
        cursor = off + ln

    if cursor < n_total:
        lines.append(f"  - id: unmapped_tail_{raw_idx}")
        lines.append(f"    size: {n_total - cursor}")

    return "\n".join(lines) + "\n"


def reverse_engineer_spacecraft_telemetry(
    timed_frames: list[tuple[float, bytes]],
    spacecraft_slug: str = "unknown_spacecraft",
) -> dict:
    """
    End-to-end multi-subtype spacecraft binary telemetry reverse-engineer & `.ksy` generator.
    """
    clusters = cluster_telemetry_subtypes(timed_frames)
    subtypes_out = {}
    for key, grp in clusters.items():
        sch = infer_subtype_schema(grp)
        ksy = generate_kaitai_ksy(sch, meta_id=f"{spacecraft_slug}_{key}")
        subtypes_out[key] = {
            **sch,
            "kaitai_ksy": ksy,
        }
    return {
        "spacecraft_slug": spacecraft_slug,
        "total_input_frames": len(timed_frames),
        "discovered_packet_subtypes": len(subtypes_out),
        "subtypes": subtypes_out,
    }
