#!/usr/bin/env python3
"""
Waterfall Spectrogram Burst & Off-TLE Residual Doppler Extractor.
Parses SatNOGS waterfall PNGs directly to catch spacecraft bursts that fell outside
gr-satnogs's narrowband audio filter due to stale/cross-tagged TLEs or orbital maneuvers.
"""
import numpy as np
from PIL import Image


def analyze_waterfall_png(png_path, f_span_khz=48.0, pass_duration_sec=220.0):
    """
    Detect localized spectral bursts and off-center residual Doppler offsets in a waterfall PNG.
    """
    im = Image.open(png_path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    H, W, _ = arr.shape

    # Locate plot bounding box automatically (viridis dark purple/blue interior vs white margins)
    is_white = (arr[:, :, 0] > 245) & (arr[:, :, 1] > 245) & (arr[:, :, 2] > 245)
    col_nonwhite = 1.0 - np.mean(is_white, axis=0)
    row_nonwhite = 1.0 - np.mean(is_white, axis=1)

    # Main spectrogram block is the widest contiguous non-white X region (excluding colorbar on right)
    active_cols = np.where(col_nonwhite > 0.5)[0]
    splits = np.where(np.diff(active_cols) > 5)[0]
    if len(splits) > 0:
        x0, x1 = int(active_cols[0]), int(active_cols[splits[0]])
    else:
        x0, x1 = int(active_cols[0]), int(active_cols[-1])
    active_rows = np.where(row_nonwhite > 0.4)[0]
    y0, y1 = int(active_rows[0]) + 4, int(active_rows[-1]) - 4
    x0, x1 = x0 + 4, x1 - 4

    spec_rgb = arr[y0:y1, x0:x1, :]
    # In Viridis colormap, power increases monotonically with green channel G (from ~1 to ~231)!
    power_proxy = spec_rgb[:, :, 1]
    sh, sw = power_proxy.shape

    # Trim outer 12% rolloff edges on left/right
    margin = int(0.12 * sw)
    inner = power_proxy[:, margin : sw - margin]
    f_axis_khz = np.linspace(-0.5 * f_span_khz, +0.5 * f_span_khz, sw)[margin : sw - margin]
    # Note: image top y=0 is END of pass, bottom y=sh-1 is START of pass!
    t_axis_sec = np.linspace(pass_duration_sec, 0.0, sh)

    # Normalize against per-column slow background + per-row noise floor to isolate compact bursts
    col_med = np.median(inner, axis=0, keepdims=True)
    resid = inner - col_med
    row_mad = np.median(np.abs(resid - np.median(resid, axis=1, keepdims=True)), axis=1, keepdims=True) * 1.4826 + 1.0
    z_map = resid / row_mad

    # Smooth over 3 time rows x 9 freq bins (~packet bandwidth) to detect burst islands
    from scipy.ndimage import uniform_filter
    z_smooth = uniform_filter(z_map, size=(3, 9))

    # Find burst rows exceeding z > 2.8 (excluding wideband horizontal static crashes covering >60% of band)
    row_peak_z = np.max(z_smooth, axis=1)
    row_wide_frac = np.mean(z_smooth > 2.0, axis=1)
    valid_burst_rows = np.where((row_peak_z > 2.8) & (row_wide_frac < 0.45))[0]

    # Group contiguous burst rows
    bursts = []
    if len(valid_burst_rows) > 0:
        groups = np.split(valid_burst_rows, np.where(np.diff(valid_burst_rows) > 6)[0] + 1)
        for g in groups:
            best_r = int(g[np.argmax(row_peak_z[g])])
            best_c = int(np.argmax(z_smooth[best_r]))
            bursts.append({
                "t_sec": round(float(t_axis_sec[best_r]), 1),
                "freq_offset_khz": round(float(f_axis_khz[best_c]), 2),
                "burst_snr_z": round(float(row_peak_z[best_r]), 2),
            })

    bursts.sort(key=lambda b: b["t_sec"])
    off_tle_anomaly = False
    drift_khz = 0.0
    if len(bursts) >= 2:
        offsets = [b["freq_offset_khz"] for b in bursts]
        max_abs_khz = max(abs(v) for v in offsets)
        drift_khz = offsets[-1] - offsets[0]
        if max_abs_khz >= 3.0:
            off_tle_anomaly = True

    return {
        "burst_count": len(bursts),
        "off_tle_doppler_anomaly": off_tle_anomaly,
        "net_frequency_drift_khz": round(float(drift_khz), 2),
        "bursts": bursts[:15],
    }
