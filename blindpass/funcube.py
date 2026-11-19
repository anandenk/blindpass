"""FUNcube-1 DBPSK carrier and symbol timing recovery for mono station audio."""
import numpy as np
from scipy import ndimage, signal

from .concatenated_fec import AO40_MIN_OBSERVED_SYMBOLS, design_rrc_taps

BAUD = 1200
SAMPLES_PER_SYMBOL = 8


def _carrier_track(analytic, fs):
    # Squaring removes BPSK sign transitions. Search the positive audio band
    # after unwrapping the doubled frequency, including high station IFs.
    window = min(2 * fs, len(analytic))
    nfft = min(8192, window)
    frequency = np.arange(nfft) * fs / (2 * nfft)
    candidates = np.flatnonzero((frequency >= 450) & (frequency <= 0.47 * fs))
    starts = np.arange(0, len(analytic) - window + 1, fs)
    peaks = np.empty(len(starts))
    quality = np.empty(len(starts))
    for i, start in enumerate(starts):
        segment = analytic[start:start + window]
        _, power = signal.welch(segment**2, fs, nperseg=nfft, return_onesided=False)
        peak = candidates[np.argmax(power[candidates])]
        peaks[i] = frequency[peak]
        nearby = power[max(0, peak - 100):peak + 101]
        quality[i] = power[peak] / (np.median(nearby) + 1e-30)

    # Weight recurring peaks across the pass. Limit individual weights so one
    # loud transient cannot set the carrier for an entire recording.
    reliable = quality > 5
    if not reliable.any():
        reliable[:] = True
    bin_width = BAUD / 4
    edges = np.arange(0, fs / 2 + bin_width, bin_width)
    votes, _ = np.histogram(peaks[reliable], edges, weights=np.minimum(quality[reliable], 100))
    center = (np.argmax(ndimage.convolve1d(votes, np.ones(3), mode="constant")) + 0.5) * bin_width
    keep = reliable & (np.abs(peaks - center) < 0.75 * BAUD)
    if not keep.any():
        keep = reliable
    track = ndimage.median_filter(peaks[keep], size=min(5, int(keep.sum())), mode="nearest")
    return np.interp(np.arange(len(analytic)), starts[keep] + window / 2, track)


def _sample_symbols(matched):
    # Oerder–Meyr timing: the phase of the symbol-rate spectral line in the
    # matched-filter output energy gives the sample position within a symbol.
    sps = SAMPLES_PER_SYMBOL
    blocks = matched[:len(matched) // sps * sps].reshape(-1, sps)
    clock = (np.abs(blocks)**2) @ np.exp(-2j * np.pi * np.arange(sps) / sps)
    nfft = 65536
    f, power = signal.welch(clock, fs=BAUD, nperseg=min(len(clock), nfft),
                            nfft=nfft, return_onesided=False)
    nearby = np.flatnonzero(np.abs(f) < 0.01 * BAUD)
    offset = f[nearby[np.argmax(power[nearby])]]
    ticks = np.arange(len(clock))
    clock *= np.exp(-2j * np.pi * offset / BAUD * ticks)

    # Remove the measured rate error before averaging the residual clock phase
    # over one second. Invert the resulting clock to interpolate the symbols.
    smooth = ndimage.uniform_filter1d(clock, size=min(BAUD, len(clock)), mode="nearest")
    knots = np.unique(np.r_[ticks[::BAUD // 8], ticks[-1]])
    cycles = knots * (1 + offset / BAUD) + np.unwrap(np.angle(smooth[knots])) / (2 * np.pi)
    whole = np.arange(np.ceil(cycles[0]), np.floor(cycles[-1]) + 1)
    positions = sps * np.interp(whole, cycles, knots)
    indices = positions.astype(int)
    frac = positions - indices
    return matched[indices] * (1 - frac) + matched[indices + 1] * frac, positions


def funcube_soft_symbols(audio, fs, *, diagnostics=None):
    """Return signed differential-symbol reliabilities, positive for bit one.

    If requested, record the receiver's carrier and actual symbol timestamps.
    """
    if fs < 2 * BAUD or len(audio) < AO40_MIN_OBSERVED_SYMBOLS * fs / (BAUD * 1.01):
        return np.empty(0, dtype=np.float32)
    analytic = signal.hilbert(np.asarray(audio, dtype=np.float32))
    frequency = _carrier_track(analytic, fs)
    phase = (2 * np.pi / fs) * np.cumsum(frequency)
    baseband = (analytic * np.exp(-1j * phase)).astype(np.complex64)
    baseband = signal.resample_poly(baseband, BAUD * SAMPLES_PER_SYMBOL, fs)
    matched = signal.fftconvolve(baseband, design_rrc_taps(SAMPLES_PER_SYMBOL), mode="same")
    symbols, positions = _sample_symbols(matched)
    if diagnostics is not None:
        track_indices = np.unique(np.r_[0:len(audio):max(1, fs // 2), len(audio) - 1])
        diagnostics["carrier"] = np.column_stack((track_indices / fs, frequency[track_indices]))
        diagnostics["symbol_seconds"] = positions[1:] / (BAUD * SAMPLES_PER_SYMBOL)
    # A local BPSK phase estimate is ambiguous by pi. Differential decoding
    # cancels that ambiguity. Confidence is limited by the weaker of the pair.
    phase = 0.5 * np.unwrap(np.angle(ndimage.uniform_filter1d(symbols**2, size=25, mode="nearest")))
    coherent = (symbols * np.exp(-1j * phase)).real
    reliability = np.minimum(np.abs(coherent[1:]), np.abs(coherent[:-1]))
    return (np.sign(coherent[1:] * coherent[:-1]) * reliability).astype(np.float32)
