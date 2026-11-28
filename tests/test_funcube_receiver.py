"""Regress audio-IF acquisition, clock drift and FUNcube packet recovery."""
import hashlib
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import signal

PROTO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROTO))
from blindpass.concatenated_fec import design_rrc_taps
from blindpass.funcube import funcube_soft_symbols
from blindpass.plugins.plugin_ao40_funcube_viterbi_rs import decode_soft
from blindpass.triage import load_audio_mono


class TestFuncubeReceiver(unittest.TestCase):
    def test_differential_symbols_at_low_and_high_audio_if(self):
        rng = np.random.default_rng(39444)
        bits = rng.choice([-1.0, 1.0], size=15000)
        shaped = signal.upfirdn(design_rrc_taps(40), np.cumprod(bits), up=40)
        # Receive a signal with a 0.2% symbol-clock offset and a 75 Hz carrier drift.
        baseband = signal.resample_poly(shaped, 500, 501)
        fs = 48000
        time = np.arange(len(baseband)) / fs
        noise = rng.normal(0, 0.07, len(time))
        for carrier in (1500, 11700):
            with self.subTest(carrier=carrier):
                phase = 2 * np.pi * (carrier * time + 0.5 * 75 / time[-1] * time**2)
                soft = funcube_soft_symbols(baseband * np.cos(phase) + noise, fs)
                recovered = np.sign(soft)
                corr = signal.correlate(recovered, bits, mode="full", method="fft")
                offset = int(np.argmax(corr)) - len(bits) + 1
                first = max(0, -offset) + 100
                last = min(len(bits), len(recovered) - offset) - 100
                self.assertGreater(last - first, 14500)
                errors = recovered[first + offset:last + offset] != bits[first:last]
                self.assertLess(float(np.mean(errors)), 0.005)

    def test_short_audio_returns_empty_symbols(self):
        self.assertEqual(funcube_soft_symbols(np.zeros(48000), 48000).size, 0)

    def test_weak_frame_matches_separate_station(self):
        # Symbols from observation 15398104, offset 65659. The expected hash
        # is of packet 066 downloaded independently from observation 15390643.
        fixture = Path(__file__).with_name("fixtures") / "funcube_15398104_65659.npy"
        (packet,) = decode_soft(np.load(fixture, allow_pickle=False))
        payload = bytes.fromhex(packet["frame_bytes_hex"])
        self.assertEqual(hashlib.sha256(payload).hexdigest(),
                         "b558e66b61d25e0c6a88f34ae7a88239dece763818acb4b3976dea1e0a29e00f")
        self.assertEqual(packet["decoded_summary"]["reliability_weighting"], "squared")

    def test_clipped_control_frame_preserves_payload_and_observed_span(self):
        # The first six seconds contain one complete station-referenced frame.
        audio, fs = load_audio_mono(str(PROTO / "demo/15410969.ogg"), max_seconds=6.2)
        symbols = funcube_soft_symbols(audio, fs)
        (full,) = decode_soft(symbols)
        self.assertEqual(hashlib.sha256(bytes.fromhex(full["frame_bytes_hex"])).hexdigest(),
                         "d7798fa19afd969472f0b7b2395740757d237a768ab890a9059598080e5b56a5")
        start, end = full["raw_bit_span"]
        self.assertNotIn("untrimmed_symbol_offset", full["decoded_summary"])
        for clip_leading, clip_trailing in ((341, 0), (0, 341), (325, 325)):
            with self.subTest(leading=clip_leading, trailing=clip_trailing):
                first = start + clip_leading if clip_leading else 0
                last = end - clip_trailing if clip_trailing else len(symbols)
                (partial,) = decode_soft(symbols[first:last])
                self.assertEqual(partial["frame_bytes_hex"], full["frame_bytes_hex"])
                self.assertEqual(partial["raw_bit_span"], [max(0, start - first), min(last, end) - first])
                summary = partial["decoded_summary"]
                self.assertEqual(summary["untrimmed_symbol_offset"], start - first)
                self.assertEqual(summary["missing_leading_symbols"], clip_leading)
                self.assertEqual(summary["missing_trailing_symbols"], clip_trailing)

        self.assertEqual(decode_soft(symbols[start + 651 : end]), [])
        noise = np.random.default_rng(39444).normal(size=4880)
        self.assertEqual(decode_soft(noise), [])

        # A full copy takes precedence when the same payload is also clipped.
        clipped = symbols[start + 341 : end]
        repeated = np.r_[clipped, symbols]
        (deduplicated,) = decode_soft(repeated)
        self.assertEqual(deduplicated["raw_bit_span"], [len(clipped) + start, len(clipped) + end])

        # A capture shorter than one frame should still reach the demodulator.
        samples_per_symbol = fs / 1200
        cropped_audio = audio[int((start + 200) * samples_per_symbol) : int((end - 200) * samples_per_symbol)]
        recorded = funcube_soft_symbols(cropped_audio, fs)
        (partial,) = decode_soft(recorded)
        self.assertEqual(partial["frame_bytes_hex"], full["frame_bytes_hex"])
        self.assertEqual(partial["raw_bit_span"], [0, len(recorded)])
