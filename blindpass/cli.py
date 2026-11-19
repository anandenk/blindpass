#!/usr/bin/env python3
"""
Unified Command-Line Entrypoint for BlindPass (`python -m blindpass.cli`).
Commands:
  triage <file_or_dir>              Run Stage-1 multi-modal pass triage (<0.3s/pass)
  crack <audio_file>                Run C99 demodulators + all 3-gate-certified plugins in `blindpass/plugins/`
  synthesize <wav> --slug <name>    Autonomously synthesize, 3-gate certify & register a new protocol plugin via `agy`/`codex`
  verify-plugin <py> <wav>          Run the 3-Gate Permutation (1,000x) & Single-Bit Mutation Verifier on a plugin
  sstv <audio_file> [--out-dir D]   Reconstruct Space Station / CubeSat SSTV (`Robot36`, `PD120`, `PD180`) photographs
  cw <audio_file>                   Decode spacecraft CW Morse telemetry (USB audio tone & FM-quieting inversion)
  lora <sigmf_path>                 Demodulate sub-noise-floor (`-17 dB`) Space LoRa CSS & measure LEO Doppler
  spin <audio_file>                 Extract spacecraft attitude spin / tumbling rate (RPM & 500x permutation p-value)
  forensics                         Run 3-station live CelesTrak J2/drag orbital re-entry & cross-tag forensics
  waterfall <waterfall_png>         Detect bursts & off-TLE residual Doppler anomalies directly from waterfall PNGs
  channelize <sigmf_path>           Channelize & decode multiple simultaneous spacecraft from a wideband SigMF IQ capture
  fetch-unknown [--limit N]         Pull & triage live completed `status=unknown, demod_cnt=0` orbital passes from SatNOGS
"""
import argparse
import glob
import json
import os
import sys
import urllib.request
import numpy as np
from scipy import signal

from .triage import triage_pass, load_audio_mono
from .demod_and_crack import analyze_and_crack_file
from .waterfall_anomaly import analyze_waterfall_png
from .plugin_verifier import verify_plugin
from .synthesizer import synthesize_via_cli
from .tle_forensics import run_60209_multistation_forensics
from .imaging import decode_sstv_audio
from .cw_morse import decode_spacecraft_cw_morse
from .lora_space import demodulate_space_lora_iq
from .passive_radar import load_sigmf_iq
from .spin_dynamics import analyze_spin_modulation
from .wideband_channelizer import channelize_and_decode_wideband_iq


def cmd_triage(args):
    paths = [args.target] if os.path.isfile(args.target) else sorted(
        glob.glob(os.path.join(args.target, "*.wav")) + glob.glob(os.path.join(args.target, "*.ogg"))
    )
    out = [triage_pass(p) for p in paths]
    print(json.dumps(out, indent=2))


def cmd_crack(args):
    tr = triage_pass(args.audio)
    metrics = tr.get("metrics", {})
    res = analyze_and_crack_file(
        args.audio,
        hint_baud=metrics.get("best_cyclostationary_baud_bps"),
        hint_bpsk_fc=metrics.get("bpsk_squaring_fc_hz"),
    )
    print(json.dumps({"triage": tr, "crack_result": res}, indent=2))


def cmd_synthesize(args):
    out = synthesize_via_cli(args.audio, args.slug, args.workdir, harness=args.harness)
    print(json.dumps(out, indent=2))


def cmd_verify_plugin(args):
    res = verify_plugin(args.plugin, args.audio)
    print(json.dumps(res, indent=2))
    sys.exit(0 if res.get("passed_all_gates") else 1)


def cmd_sstv(args):
    dets = decode_sstv_audio(args.audio, args.out_dir, z_thresh=args.z_thresh)
    print(json.dumps({"audio": args.audio, "reconstructed_images": dets}, indent=2))


def cmd_cw(args):
    print(json.dumps(decode_spacecraft_cw_morse(args.audio), indent=2))


def cmd_lora(args):
    iq, fs, _, _ = load_sigmf_iq(args.sigmf)
    res = demodulate_space_lora_iq(iq, bw_hz=fs, sf=args.sf)
    if "payload_bytes" in res:
        res = {k: v for k, v in res.items() if k != "payload_bytes"}
    print(json.dumps(res, indent=2))


def cmd_spin(args):
    x, fs = load_audio_mono(args.audio, target_fs=48000)
    f, t, Z = signal.stft(x, fs=fs, nperseg=4096, noverlap=0)
    P_db = 10.0 * np.log10(np.abs(Z) ** 2 + 1e-18)
    in_m = (f >= 250.0) & (f <= 4500.0)
    snr_db = np.max(P_db[in_m], axis=0) - np.median(P_db[in_m], axis=0)
    act = snr_db >= 9.0
    res = analyze_spin_modulation(t[act], snr_db[act]) if np.sum(act) >= 16 else {"detected": False, "reason": "insufficient_active_carrier"}
    print(json.dumps(res, indent=2))


def cmd_forensics(_args):
    print(json.dumps(run_60209_multistation_forensics(), indent=2))


def cmd_waterfall(args):
    print(json.dumps(analyze_waterfall_png(args.png, f_span_khz=args.span_khz, pass_duration_sec=args.duration), indent=2))


def cmd_channelize(args):
    res = channelize_and_decode_wideband_iq(args.sigmf, fs=args.fs if args.fs > 0 else None, rf_center_hz=args.center_hz)
    print(json.dumps(res, indent=2))


def cmd_fetch_unknown(args):
    os.makedirs(args.out_dir, exist_ok=True)
    url = "https://network.satnogs.org/api/observations/?status=unknown&format=json"
    req = urllib.request.Request(url, headers={"User-Agent": "BlindPass/1.0"})
    obs = json.loads(urllib.request.urlopen(req, timeout=15).read().decode())
    cands = [o for o in obs if o.get("payload") and len(o.get("demoddata", [])) == 0][: args.limit]
    summary = []
    for o in cands:
        oid = o["id"]
        ogg_p = os.path.join(args.out_dir, f"{oid}.ogg")
        wf_p = os.path.join(args.out_dir, f"{oid}_wf.png")
        urllib.request.urlretrieve(o["payload"], ogg_p)
        if o.get("waterfall"):
            urllib.request.urlretrieve(o["waterfall"], wf_p)
        tr = triage_pass(ogg_p)
        wf = analyze_waterfall_png(wf_p, pass_duration_sec=tr["duration_sec"]) if os.path.exists(wf_p) else None
        summary.append({
            "obs_id": oid,
            "norad_cat_id": o["norad_cat_id"],
            "station": o.get("station_name"),
            "start": o.get("start"),
            "triage": tr,
            "waterfall": wf,
        })
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser(prog="blindpass", description="BlindPass — Autonomous Spacecraft RF, Protocol Synthesis & Orbital Intelligence Engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("triage", help="Stage-1 physical signal triage on .wav/.ogg file or directory")
    p_tr.add_argument("target")
    p_tr.set_defaults(func=cmd_triage)

    p_cr = sub.add_parser("crack", help="C99 multi-family blind demodulation + registered 3-gate plugin decoding")
    p_cr.add_argument("audio")
    p_cr.set_defaults(func=cmd_crack)

    p_sy = sub.add_parser("synthesize", help="Invoke `agy`/`codex` to synthesize, 3-gate certify & install a new protocol plugin")
    p_sy.add_argument("audio")
    p_sy.add_argument("--slug", required=True)
    p_sy.add_argument("--workdir", default="/tmp/blindpass_synth_work")
    p_sy.add_argument("--harness", choices=["agy", "codex"], default="agy")
    p_sy.set_defaults(func=cmd_synthesize)

    p_vp = sub.add_parser("verify-plugin", help="Run 3-Gate Permutation (1,000x) & Single-Bit Mutation Verifier")
    p_vp.add_argument("plugin")
    p_vp.add_argument("audio")
    p_vp.set_defaults(func=cmd_verify_plugin)

    p_ss = sub.add_parser("sstv", help="Reconstruct Space Station / CubeSat SSTV photographs from audio")
    p_ss.add_argument("audio")
    p_ss.add_argument("--out-dir", default=".")
    p_ss.add_argument("--z-thresh", type=float, default=8.0)
    p_ss.set_defaults(func=cmd_sstv)

    p_cw = sub.add_parser("cw", help="Decode spacecraft CW Morse telemetry (USB audio tone + FM-quieting inversion)")
    p_cw.add_argument("audio")
    p_cw.set_defaults(func=cmd_cw)

    p_lo = sub.add_parser("lora", help="Demodulate sub-noise-floor Space LoRa CSS IQ capture & recover LEO Doppler")
    p_lo.add_argument("sigmf")
    p_lo.add_argument("--sf", type=int, default=10)
    p_lo.set_defaults(func=cmd_lora)

    p_sp = sub.add_parser("spin", help="Extract spacecraft attitude spin / tumbling rate from RF pass envelope")
    p_sp.add_argument("audio")
    p_sp.set_defaults(func=cmd_spin)

    p_fo = sub.add_parser("forensics", help="Run 3-station live CelesTrak J2/drag orbital re-entry & cross-tag forensics")
    p_fo.set_defaults(func=cmd_forensics)

    p_wf = sub.add_parser("waterfall", help="Extract missed bursts and off-TLE residual Doppler from SatNOGS waterfall PNG")
    p_wf.add_argument("png")
    p_wf.add_argument("--span-khz", type=float, default=48.0)
    p_wf.add_argument("--duration", type=float, default=220.0)
    p_wf.set_defaults(func=cmd_waterfall)

    p_ch = sub.add_parser("channelize", help="Discover, Doppler-derotate & decode multiple simultaneous spacecraft from wideband SigMF IQ")
    p_ch.add_argument("sigmf")
    p_ch.add_argument("--fs", type=float, default=0.0)
    p_ch.add_argument("--center-hz", type=float, default=0.0)
    p_ch.set_defaults(func=cmd_channelize)

    p_fe = sub.add_parser("fetch-unknown", help="Pull & triage live undecoded (`status=unknown`) SatNOGS passes")
    p_fe.add_argument("--limit", type=int, default=5)
    p_fe.add_argument("--out-dir", default="/tmp/blindpass_live")
    p_fe.set_defaults(func=cmd_fetch_unknown)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
