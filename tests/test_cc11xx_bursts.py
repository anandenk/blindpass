"""Check burst acquisition against an independent SatNOGS station payload."""

from pathlib import Path
import unittest

import numpy as np
from scipy.io import wavfile

from blindpass.cc11xx_bursts import recover

DEMO = Path(__file__).resolve().parents[1] / "demo"


class TestBurstAcquisition(unittest.TestCase):
    def test_station_payload_across_block_boundary(self):
        fs, raw = wavfile.read(DEMO / "reaktor-8101462.wav")
        stored = (DEMO / "reaktor-8101462-payload.bin").read_bytes()
        # The packet begins two seconds into the excerpt. Move its sync just
        # before a four-second processing boundary and invert the discriminator.
        audio = np.r_[np.zeros(2 * fs - 80, dtype=np.float32), -raw.astype(np.float32)]
        matches = [frame for frame in recover(audio, fs)
                   if bytes.fromhex(frame["frame_bytes_hex"])[1:-2] == stored]
        self.assertEqual(len(matches), 1)
        frame = matches[0]
        start, end = frame["audio_sample_span"]
        self.assertLess(start, 4 * fs)
        self.assertGreater(end, 4 * fs)
        self.assertLessEqual(end, len(audio))

    def test_noise_emits_no_packets(self):
        rng = np.random.default_rng(20261126)
        self.assertEqual(recover(rng.standard_normal(5 * 48000).astype(np.float32), 48000), [])
