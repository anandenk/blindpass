#!/usr/bin/env python3
"""
Closed-Loop Autonomous Protocol Plugin Synthesizer (`synthesizer.py`).
When Stage-1/2 detects an active physical spacecraft transmission (`interesting == True`)
that yields `0` verified frames across all registered plugins in `blindpass/plugins/`,
this orchestrator:
  1. Generates a structured `SignalDiagnosticBrief` (triage metrics, cyclostationary symbol
     rate candidates, statistically significant sync markers, and bit-periodicity lags).
  2. Invokes a headless CLI frontier reasoning session (`agy --print --effort high` or `codex exec`)
     inside an isolated scratch workdir to iteratively hypothesize, test, and write a candidate
     zero-dependency Python decoder plugin.
  3. Evaluates the candidate against `plugin_verifier.verify_plugin()` (requiring Gate 1 real
     frame recovery, Gate 2 0/1,000 permutation + uniform-noise false positives, and Gate 3
     100% bit-flip corruption rejection).
  4. Promotes passing plugins into `blindpass/plugins/` with an immutable verification certificate.
"""
from contextlib import contextmanager
import glob
import importlib.util
import json
import os
import shutil
import subprocess
from .triage import triage_pass, load_audio_mono
from .demod_and_crack import analyze_and_crack_file
from .plugin_verifier import plugin_decoder_methods, verify_plugin

PLUGINS_DIR = os.path.join(os.path.dirname(__file__), "plugins")


@contextmanager
def plugin_audio_path(audio_path):
    """Yield the WAV input used by registered plugins."""
    import tempfile
    import wave
    import numpy as np

    if audio_path.lower().endswith(".wav"):
        yield audio_path
        return

    x, fs = load_audio_mono(audio_path, target_fs=48000, max_seconds=900.0)
    if len(x) == 0:
        raise ValueError("The recording has no audio samples.")
    with tempfile.TemporaryDirectory(prefix="blindpass_plugin_") as directory:
        wav_target = os.path.join(directory, "audio.wav")
        scale = max(1.0, float(np.max(np.abs(x))))
        pcm16 = np.clip((x / scale) * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(wav_target, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(fs)
            w.writeframes(pcm16.tobytes())
        del x, pcm16
        yield wav_target


def run_registered_plugins(audio_path):
    """Run the registered protocol plugins using their shared audio preparation."""
    hits = []
    with plugin_audio_path(audio_path) as wav_target:
        for p_path in sorted(glob.glob(os.path.join(PLUGINS_DIR, "plugin_*.py"))):
            spec = importlib.util.spec_from_file_location(os.path.basename(p_path)[:-3], p_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            demodulate, decode, _ = plugin_decoder_methods(mod)
            frames = [f for f in decode(demodulate(wav_target)) if f.get("verified") is True]
            if frames:
                hits.append({
                    "plugin_file": os.path.basename(p_path),
                    "plugin_meta": mod.PLUGIN_META,
                    "verified_frame_count": len(frames),
                    "frames": frames,
                })
    return hits


def register_verified_plugin(candidate_plugin_path, target_wav_path, plugin_slug):
    """Verify candidate against all 3 anti-cheat gates and install into `blindpass/plugins/`."""
    cert = verify_plugin(candidate_plugin_path, target_wav_path)
    if not cert.get("passed_all_gates"):
        raise RuntimeError(f"Candidate plugin failed 3-gate verification: {json.dumps(cert, indent=2)}")

    os.makedirs(PLUGINS_DIR, exist_ok=True)
    dst_py = os.path.join(PLUGINS_DIR, f"plugin_{plugin_slug}.py")
    dst_cert = os.path.join(PLUGINS_DIR, f"plugin_{plugin_slug}.cert.json")
    if os.path.abspath(candidate_plugin_path) != os.path.abspath(dst_py):
        shutil.copy2(candidate_plugin_path, dst_py)
    with open(dst_cert, "w") as f:
        json.dump(cert, f, indent=2)
    return {"installed_plugin": dst_py, "certificate_path": dst_cert, "certificate": cert}


def build_synthesis_prompt(wav_path, workdir):
    """Build the headless CLI agent prompt for autonomous protocol reverse-engineering."""
    tr = triage_pass(wav_path)
    diag = analyze_and_crack_file(
        wav_path,
        hint_baud=tr["metrics"].get("best_cyclostationary_baud_bps"),
        hint_bpsk_fc=tr["metrics"].get("bpsk_squaring_fc_hz"),
    )
    verifier_py = os.path.join(os.path.dirname(__file__), "plugin_verifier.py")
    cand_py = os.path.join(workdir, "candidate_plugin.py")
    brief = {
        "target_wav": os.path.abspath(wav_path),
        "stage1_triage": tr,
        "stage2_blind_diagnostics": diag["blind_diagnostics"],
        "required_output_plugin": cand_py,
        "verifier_command": f"{os.sys.executable} {verifier_py} {cand_py} {os.path.abspath(wav_path)}",
    }
    prompt = (
        "Autonomous Spacecraft Protocol Synthesis Task:\n"
        f"Diagnostic Brief:\n{json.dumps(brief, indent=2)}\n\n"
        "Iteratively inspect the raw waveform using Python (`numpy`, `scipy`), identify modulation, baud rate, "
        "preamble, sync word, whitening LFSR, framing, and hardware CRC/FEC, write `candidate_plugin.py` "
        "implementing `PLUGIN_META`, `demodulate_bits(wav_path)`, and `decode_bits(bits)`, and run `verifier_command` "
        "until `passed_all_gates == true` (Gate 1 real recovery, Gate 2 0/1000 permutation+random false positives, "
        "Gate 3 100% bit-flip corruption rejection)."
    )
    return prompt, cand_py


def synthesize_via_cli(wav_path, plugin_slug, workdir, harness="agy"):
    """Invoke subscription-backed `agy` or `codex` CLI to synthesize and certify a new plugin."""
    os.makedirs(workdir, exist_ok=True)
    prompt, cand_py = build_synthesis_prompt(wav_path, workdir)
    if harness == "agy":
        cmd = ["agy", "--print", "--effort", "high", "--mode", "auto", "--add-dir", workdir, prompt]
    elif harness == "codex":
        cmd = ["codex", "exec", "-C", workdir, prompt]
    else:
        raise ValueError(f"Unsupported CLI harness: {harness}")

    subprocess.run(cmd, check=True)
    return register_verified_plugin(cand_py, wav_path, plugin_slug)
