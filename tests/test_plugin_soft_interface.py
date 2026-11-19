"""Regression tests for the registered plugin decoder interface."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blindpass import synthesizer
from blindpass.plugin_verifier import verify_plugin


PLUGIN_HEADER = """
import numpy as np

PLUGIN_META = {"name": "fixture", "allows_error_correction": True}
FRAME = {"verified": True, "frame_bytes_hex": "8900000000000001", "raw_bit_span": [0, 128]}
EXPECTED_BITS = (np.arange(128) % 7 < 3).astype(np.uint8)
"""

HARD_PLUGIN = """
def demodulate_bits(path):
    return EXPECTED_BITS

def decode_bits(bits):
    assert bits.dtype == np.uint8
    assert np.all((bits == 0) | (bits == 1))
    return [FRAME] if np.array_equal(bits, EXPECTED_BITS) else []

def demodulate_soft(path):
    raise AssertionError("An unpaired soft method was selected")
"""

SOFT_PLUGIN = """
MAGNITUDES = np.arange(1, 129, dtype=np.float32) / 10
EXPECTED_SOFT = np.where(EXPECTED_BITS, MAGNITUDES, -MAGNITUDES)

def demodulate_bits(path):
    raise AssertionError("The client selected the hard demodulator")

def decode_bits(bits):
    raise AssertionError("The client selected the hard decoder")

def demodulate_soft(path):
    return EXPECTED_SOFT

def decode_soft(symbols):
    assert symbols.dtype == np.float32
    np.testing.assert_array_equal(np.sort(np.abs(symbols)), MAGNITUDES)
    return [FRAME] if np.array_equal(symbols, EXPECTED_SOFT) else []
"""


class PluginSoftInterfaceTests(unittest.TestCase):
    def check_plugin(self, source):
        with TemporaryDirectory() as directory:
            plugin = Path(directory) / "plugin_fixture.py"
            plugin.write_text(PLUGIN_HEADER + source)
            with patch.object(synthesizer, "PLUGINS_DIR", directory):
                hits = synthesizer.run_registered_plugins("unused.wav")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["verified_frame_count"], 1)

            result = verify_plugin(plugin, "unused.wav", n_perm=5, n_rand=5)
            self.assertTrue(result["passed_all_gates"], result)
            self.assertEqual(result["gate2_false_positives"], 0)
            self.assertEqual(result["gate3_mutation_trials"], 16)
            self.assertEqual(result["gate1_frames"], hits[0]["frames"])

    def test_soft_pair_preserves_magnitudes_during_verification(self):
        self.check_plugin(SOFT_PLUGIN)

    def test_unpaired_soft_method_uses_hard_path(self):
        self.check_plugin(HARD_PLUGIN)


if __name__ == "__main__":
    unittest.main()
