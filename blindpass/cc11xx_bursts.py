"""Fixed-phase burst acquisition for the registered 9,600-baud CC11xx decoder."""

import numpy as np
from scipy.ndimage import uniform_filter1d

from .plugins import plugin_ti_cc112x_pn9_crc16 as protocol

PLUGIN_FILE = "plugin_ti_cc112x_pn9_crc16.py"
BAUD = protocol.PLUGIN_META["baud_bps"]
SYNC = bytes.fromhex(protocol.PLUGIN_META["sync_word_hex"])
PATTERN = np.unpackbits(np.frombuffer(SYNC, dtype=np.uint8)).tobytes()
# Sync + length byte + maximum accepted payload + CRC-16.
MAX_BITS = 8 * (len(SYNC) + 1 + 252 + 2)


def recover(audio, fs):
    """Scan both polarities at all integer sample phases, then verify length and CRC.

    A short burst can retain a nearly constant sampling phase even when a clock
    loop tracking the entire noisy pass is unlocked. The receiver supplies 48 kHz
    discriminator audio, i.e. five samples per symbol.
    """
    if fs % BAUD or fs < BAUD or len(audio) < 120 * (fs // BAUD):
        return []
    step = fs // BAUD
    block = 4 * fs
    margin = 64 * step
    frames = {}
    for start in range(0, len(audio), block):
        left = max(0, start - margin)
        chunk = audio[left:start + block + MAX_BITS * step + margin]
        centered = uniform_filter1d(chunk, step) - uniform_filter1d(chunk, 64 * step)
        for phase in range(step):
            sliced = (centered[phase::step] > 0).astype(np.uint8)
            for bits in (sliced, 1 - sliced):
                raw = bits.tobytes()
                offset = raw.find(PATTERN)
                while offset >= 0:
                    sample = left + phase + offset * step
                    if start <= sample < start + block:
                        # The existing decoder checks sync, PN9, length and CRC.
                        # Keep only the frame beginning at this sync candidate.
                        for frame in protocol.decode_bits(bits[offset:offset + MAX_BITS]):
                            first, end = frame["raw_bit_span"]
                            if first:
                                continue
                            key = frame["frame_bytes_hex"]
                            # Adjacent sampling phases can see the same burst.
                            recovered = frames.setdefault(key, [])
                            if any(abs(sample - item["audio_sample_span"][0]) <= step for item in recovered):
                                continue
                            end_sample = min(len(audio), sample + end * step)
                            frame.update(audio_sample_span=[sample, end_sample],
                                         raw_bit_span=[sample // step, sample // step + end],
                                         acquisition="fixed_phase_burst")
                            recovered.append(frame)
                    offset = raw.find(PATTERN, offset + 1)
    return sorted((f for group in frames.values() for f in group), key=lambda f: f["audio_sample_span"][0])


def supplement(hits, audio, fs):
    """Add newly recovered payloads, retaining the existing clock-loop output."""
    frames = recover(audio, fs)
    if not frames:
        return
    hit = next((h for h in hits if h["plugin_file"] == PLUGIN_FILE), None)
    if hit is None:
        hits.append({"plugin_file": PLUGIN_FILE, "plugin_meta": protocol.PLUGIN_META,
                     "verified_frame_count": len(frames), "frames": frames})
        return
    # Across acquisition methods only payload identity is comparable. The
    # original demodulator's bit positions use its recovered clock.
    existing = {f["frame_bytes_hex"] for f in hit["frames"]}
    hit["frames"].extend(frame for frame in frames if frame["frame_bytes_hex"] not in existing)
    hit["verified_frame_count"] = len(hit["frames"])
