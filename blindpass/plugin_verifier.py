#!/usr/bin/env python3
"""
3-Gate Anti-Cheat Verifier for Agent-Synthesized Spacecraft Protocol Plugins.

Prevents LLM reward-hacking (cf. Sakana CUDA Engineer / weak checksum illusions) by enforcing
three mathematical gates on every candidate decoder plugin module before registration:
  Gate 1 (Live Signal Recovery):
    `plugin.decode_wav(wav_path)` must return >= 1 verified frame dict containing:
      - `frame_bytes_hex` (str, >= 8 bytes)
      - `raw_bit_span` ([start_bit_idx, end_bit_idx] in the demodulated bitstream returned by `plugin.demodulate_bits(wav_path)`)
      - `integrity_type` (str, e.g. 'CRC-16-IBM', 'CRC-16-CCITT', 'CRC-32', 'RS(255,223)')
      - `verified` == True
  Gate 2 (1,000-Trial Permutation & Uniform-Noise Null Falsification, p < 0.001):
    Runs `plugin.decode_bits(null_bits)` across:
      - 500 independent 8-bit-block permutations of the real demodulated bitstream, and
      - 500 independent uniform i.i.d. Bernoulli(0.5) random bitstreams of identical length.
    PASS REQUIREMENT: Exactly 0 false-positive frames across all 1,000 trials (`fp_count == 0`).
  Gate 3 (Single-Bit Corruption Sensitivity Proof):
    For every frame recovered in Gate 1, injects 32 single-bit flips at distinct positions inside
    `raw_bit_span` (`start_bit_idx .. end_bit_idx - 1`) and re-runs `plugin.decode_bits(mutated_bits)`.
    For pure error-detecting CRC protocols (`allows_error_correction == False`), 100% of single-bit
    mutations must reject that exact `frame_bytes_hex` (`rejection_rate == 1.0`). For algebraic FEC
    protocols (`allows_error_correction == True`, e.g. Reed-Solomon/Golay/Viterbi), corrupting `t_max + 2`
    bytes must reject 100% of trials.
"""
import importlib.util
import json
import sys
import numpy as np


def load_plugin_from_path(plugin_path):
    spec = importlib.util.spec_from_file_location("candidate_plugin", plugin_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def plugin_decoder_methods(plugin):
    """Select the paired signed soft-symbol API when a plugin supplies it."""
    demodulate_soft = getattr(plugin, "demodulate_soft", None)
    decode_soft = getattr(plugin, "decode_soft", None)
    if callable(demodulate_soft) and callable(decode_soft):
        return demodulate_soft, decode_soft, True
    return plugin.demodulate_bits, plugin.decode_bits, False


def _flip_symbols(symbols, positions, soft):
    if soft:
        symbols[positions] = -symbols[positions]
    else:
        symbols[positions] ^= 1


def verify_plugin(plugin_path, wav_path, n_perm=500, n_rand=500, seed=20261118):
    mod = load_plugin_from_path(plugin_path)
    for req_attr in ("PLUGIN_META", "demodulate_bits", "decode_bits"):
        if not hasattr(mod, req_attr):
            return {"passed_all_gates": False, "error": f"Missing required attribute: {req_attr}"}

    demodulate, decode, soft = plugin_decoder_methods(mod)
    bits = np.asarray(demodulate(wav_path), dtype=None if soft else np.uint8).ravel()
    if len(bits) < 128:
        return {"passed_all_gates": False, "error": f"Demodulated bitstream too short ({len(bits)} bits)"}

    # Gate 1: Real spacecraft recovery
    frames = decode(bits)
    verified_frames = [f for f in frames if f.get("verified") is True]
    if len(verified_frames) == 0:
        return {"passed_all_gates": False, "gate1_passed": False, "error": "0 verified frames recovered on target WAV"}

    for f in verified_frames:
        raw_hex = f.get("frame_bytes_hex", "")
        span = f.get("raw_bit_span")
        if len(raw_hex) < 16 or not isinstance(span, (list, tuple)) or len(span) != 2:
            return {"passed_all_gates": False, "gate1_passed": False, "error": "Invalid frame_bytes_hex or raw_bit_span"}
        s0, s1 = int(span[0]), int(span[1])
        if not (0 <= s0 < s1 <= len(bits)) or (s1 - s0) < 64:
            return {"passed_all_gates": False, "gate1_passed": False, "error": f"Invalid raw_bit_span [{s0}, {s1}] for len={len(bits)}"}

    # Gate 2: 1,000x Permutation + i.i.d. Random Noise Falsification
    rng = np.random.default_rng(seed)
    fp_perm = 0
    n_blocks = len(bits) // 8
    trimmed = bits[: n_blocks * 8].reshape(n_blocks, 8)
    tail = bits[n_blocks * 8 :]

    for _ in range(n_perm):
        perm_idx = rng.permutation(n_blocks)
        p_bits = np.concatenate([trimmed[perm_idx].ravel(), tail])
        res_p = [f for f in decode(p_bits) if f.get("verified") is True]
        fp_perm += len(res_p)
        if fp_perm > 0:
            break

    fp_rand = 0
    if fp_perm == 0:
        magnitudes = np.abs(bits) if soft else None
        for _ in range(n_rand):
            r_bits = rng.integers(0, 2, size=len(bits), dtype=np.uint8)
            if soft:
                r_bits = np.where(r_bits, magnitudes, -magnitudes)
            res_r = [f for f in decode(r_bits) if f.get("verified") is True]
            fp_rand += len(res_r)
            if fp_rand > 0:
                break

    gate2_passed = (fp_perm == 0) and (fp_rand == 0)

    # Gate 3: Bit-Flip Corruption Rejection Proof
    allows_fec = bool(mod.PLUGIN_META.get("allows_error_correction", False))
    total_mutations = 0
    rejected_mutations = 0

    for f in verified_frames:
        s0, s1 = int(f["raw_bit_span"][0]), int(f["raw_bit_span"][1])
        orig_hex = f["frame_bytes_hex"]
        span_len = s1 - s0
        if not allows_fec:
            # Pure CRC / checksum: EVERY single-bit flip inside raw_bit_span MUST reject this frame!
            test_offsets = np.linspace(0, span_len - 1, min(32, span_len), dtype=int)
            for off in test_offsets:
                mut = bits.copy()
                _flip_symbols(mut, s0 + int(off), soft)
                mut_frames = [
                    mf for mf in decode(mut)
                    if mf.get("verified") is True and mf.get("frame_bytes_hex") == orig_hex and mf.get("raw_bit_span") == f["raw_bit_span"]
                ]
                total_mutations += 1
                if len(mut_frames) == 0:
                    rejected_mutations += 1
        else:
            # FEC protocol: corrupting >= 33% of bits in raw_bit_span must reject that span 100% of trials
            for _ in range(16):
                mut = bits.copy()
                flip_pos = rng.choice(np.arange(s0, s1), size=max(24, span_len // 3), replace=False)
                _flip_symbols(mut, flip_pos, soft)
                mut_frames = [
                    mf for mf in decode(mut)
                    if mf.get("verified") is True
                    and mf.get("frame_bytes_hex") == orig_hex
                    and not (int(mf["raw_bit_span"][1]) <= s0 or int(mf["raw_bit_span"][0]) >= s1)
                ]
                total_mutations += 1
                if len(mut_frames) == 0:
                    rejected_mutations += 1

    rejection_rate = rejected_mutations / max(1, total_mutations)
    gate3_passed = (rejection_rate == 1.0)

    return {
        "passed_all_gates": bool(gate2_passed and gate3_passed),
        "plugin_meta": mod.PLUGIN_META,
        "gate1_passed": True,
        "gate1_verified_frame_count": len(verified_frames),
        "gate1_frames": verified_frames,
        "gate2_passed": gate2_passed,
        "gate2_perm_trials": n_perm,
        "gate2_rand_trials": n_rand,
        "gate2_false_positives": fp_perm + fp_rand,
        "gate2_empirical_p_upper_bound": round(1.0 / (n_perm + n_rand + 1), 6),
        "gate3_passed": gate3_passed,
        "gate3_mutation_trials": total_mutations,
        "gate3_corruption_rejection_rate": round(rejection_rate, 4),
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: plugin_verifier.py <plugin.py> <target.wav>")
        sys.exit(2)
    res = verify_plugin(sys.argv[1], sys.argv[2])
    print(json.dumps(res, indent=2))
    sys.exit(0 if res.get("passed_all_gates") else 1)
