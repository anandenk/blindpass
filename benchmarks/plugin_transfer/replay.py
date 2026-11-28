"""Replay the locked two-decoder trial. The decoder receives only a WAV path."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))

from blindpass.plugins import plugin_si446x_4k8_pn9_offset8_crc16 as lucky
from blindpass.plugins import plugin_ti_cc112x_pn9_crc16 as reaktor
from blindpass.synthesizer import plugin_audio_path

PLUGINS = {"Lucky-7": lucky, "Reaktor Hello World": reaktor}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def obtain(path, url, expected=None):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            download = Path(tmp) / "download"
            with urlopen(url, timeout=90) as response, download.open("wb") as out:
                shutil.copyfileobj(response, out)
            if expected and digest(download.read_bytes()) != expected:
                raise ValueError(f"Download checksum mismatch: {url}")
            download.replace(path)
    checksum = digest(path.read_bytes())
    if expected and checksum != expected:
        raise ValueError(f"Cached input checksum mismatch: {path}")
    return checksum


def payload_bytes(frame, family):
    if family == "Reaktor Hello World":
        if len(frame) < 3 or frame[0] != len(frame) - 3:
            raise ValueError("Invalid Reaktor length prefix")
        return frame[1:-2]
    if len(frame) != 37:
        raise ValueError("Invalid Lucky-7 frame length")
    return frame[:-2]


def replay(case, directory, expected, repaired):
    directory = directory / str(case["id"])
    source = directory / "input.ogg"
    hashes = {"audio": obtain(source, case["audio"], expected.get("audio"))}
    frames = {}
    with plugin_audio_path(str(source)) as wav:
        for name, plugin in PLUGINS.items():
            records = plugin.decode_bits(plugin.demodulate_bits(wav))
            frames[name] = {bytes.fromhex(r["frame_bytes_hex"]) for r in records if r["verified"]}

    if repaired:
        from blindpass.cc11xx_bursts import recover
        from blindpass.triage import load_audio_mono
        audio, fs = load_audio_mono(str(source))
        frames["Reaktor Hello World"].update(bytes.fromhex(f["frame_bytes_hex"]) for f in recover(audio, fs))

    refs = set()
    hashes["references"] = []
    def reference(item):
        i, url = item
        path = directory / "references" / f"{i:03}.bin"
        known = expected["references"][i] if expected else None
        return obtain(path, url, known), path.read_bytes()

    with ThreadPoolExecutor(max_workers=4) as pool:
        for checksum, packet in pool.map(reference, enumerate(case["references"])):
            hashes["references"].append(checksum)
            refs.add(packet)
    results = {}
    for name, wire in frames.items():
        payloads = {payload_bytes(frame, name) for frame in wire}
        matched = (wire | payloads) & refs
        results[name] = {
            "distinct_frames": len(wire),
            "exact_wire": len(wire & refs),
            "exact_payload": len(payloads & refs),
            "matched_references": sorted(map(digest, matched)),
            "missed_references": sorted(map(digest, refs - matched)),
            "wire_sha256": sorted(map(digest, wire)),
        }
    return {"id": case["id"], "station": case["station"], "input_sha256": hashes,
            "distinct_references": len(refs), "decoders": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="directory for downloaded recordings and station packets")
    parser.add_argument("--cohort", choices=["original", "holdout", "extension"], default="original")
    parser.add_argument("--repaired", action="store_true", help="also run the frozen CC11xx burst acquisition")
    args = parser.parse_args()
    lock = json.loads((HERE / "selection.json").read_text())
    checksums = dict(lock["receiver_sha256"])
    cohort_path = HERE / ("selection.json" if args.cohort == "original" else f"{args.cohort}.json")
    if args.repaired:
        freeze = json.loads((HERE / "repair-freeze.json").read_text())
        if digest((HERE / "holdout.json").read_bytes()) != freeze["holdout_sha256"]:
            raise ValueError("Holdout selection changed")
        if args.cohort == "extension":
            lock_hash = json.loads(cohort_path.read_text())["repair_freeze_sha256"]
            if digest((HERE / "repair-freeze.json").read_bytes()) != lock_hash:
                raise ValueError("Extended cohort requires the original repair freeze")
        checksums.update(freeze["receiver_sha256"])
    for path, checksum in checksums.items():
        if digest((PROJECT / "blindpass" / path).read_bytes()) != checksum:
            raise ValueError(f"Frozen receiver changed: {path}")
    previous = HERE / ("scores.json" if args.cohort == "original" else f"{args.cohort}-scores.json")
    expected = {s["id"]: s["input_sha256"] for s in json.loads(previous.read_text())["cases"]} if previous.exists() else {}
    cases = [replay(case, args.cache, expected.get(case["id"], {}), args.repaired)
             for case in json.loads(cohort_path.read_text())["cases"]]
    print(json.dumps({"selection_sha256": digest(cohort_path.read_bytes()), "cases": cases}, indent=2))


if __name__ == "__main__":
    main()
