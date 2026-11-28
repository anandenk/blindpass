"""Build a standalone browser replay from the two bundled SatNOGS recordings."""

import argparse
from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.io import wavfile

from .cc11xx_bursts import recover

from .funcube_explorer import Archive, COMPARE_PASS, DEMO, WEB


def data_url(mime, content):
    return f"data:{mime};base64,{b64encode(content).decode('ascii')}"


def replay_document():
    archive = Archive(DEMO)
    catalog = archive.catalog()
    if not catalog:
        raise ValueError(f"No archived recordings found in {DEMO}")

    recordings = {}
    for info in catalog:
        ident = info["id"]
        with TemporaryDirectory() as scratch:
            directory = Path(scratch)
            result = archive.replay(ident, directory)
            # Use the original Ogg audio. Compress only the display raster.
            with Image.open(directory / "waterfall.png") as image, BytesIO() as buf:
                image.convert("RGB").save(buf, format="WEBP", quality=86)
                plot = data_url("image/webp", buf.getvalue())
            source = archive.directory / archive.index[ident]["audio"]
            result["media"] = {"plot": plot, "audio": data_url("audio/ogg", source.read_bytes())}
            recordings[ident] = result

    payload = {"passes": catalog, "compare": COMPARE_PASS, "recordings": recordings}
    # Escape HTML delimiters even inside the non-executable JSON script.
    packed = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    document = (WEB / "index.html").read_text()
    resources = [
        ('/favicon.svg', data_url("image/svg+xml", (WEB / "favicon.svg").read_bytes())),
        ('<link rel="stylesheet" href="/explorer.css">',
         f'<style>{(WEB / "explorer.css").read_text()}</style>'),
        ('<script type="module" src="/explorer.js"></script>',
         f'<script type="application/json" id="saved-replay">{packed}</script>\n'
         f'<script type="module">{(WEB / "explorer.js").read_text()}</script>'),
    ]
    for reference, embedded in resources:
        if reference not in document:
            raise ValueError(f"Missing explorer asset reference: {reference}")
        document = document.replace(reference, embedded)
    return document


def project_document():
    """Put the decoded Reaktor excerpt and transfer scores beside the FUNcube case."""
    excerpt = DEMO / "reaktor-8101462.wav"
    fs, pcm = wavfile.read(excerpt)
    audio = pcm.astype(np.float32) / 32768
    reference = (DEMO / "reaktor-8101462-payload.bin").read_bytes()
    matched, = (frame for frame in recover(audio, fs)
                if bytes.fromhex(frame["frame_bytes_hex"])[1:-2] == reference)
    signal_data = {
        "payload": bytes.fromhex(matched["frame_bytes_hex"])[1:-2].hex(),
        "reference": reference.hex(),
        "span": [t / len(audio) for t in matched["audio_sample_span"]],
        "envelope": [[round(float(b.min()), 4), round(float(b.max()), 4)]
                     for b in np.array_split(audio, 1200)],
    }
    benchmark = DEMO.parent / "benchmarks" / "plugin_transfer"
    groups = [("selection", "scores"), ("selection", "repaired-scores"),
              ("holdout", "holdout-scores"), ("extension", "extension-scores")]
    tables = []
    for cohort, scores in groups:
        identities = {case["id"]: case["spacecraft"]
                      for case in json.loads((benchmark / f"{cohort}.json").read_text())["cases"]}
        total = {}
        for case in json.loads((benchmark / f"{scores}.json").read_text())["cases"]:
            family = identities[case["id"]]
            pair = total.setdefault(family, [0, 0])
            pair[0] += len(case["decoders"][family]["matched_references"])
            pair[1] += case["distinct_references"]
        tables.append(total)
    rows = []
    for family in ("Reaktor Hello World", "Lucky-7"):
        pre, dev, first, extended = [table[family] for table in tables]
        combined = [a + b for a, b in zip(first, extended)]
        cells = "".join(f"<td>{hits} / {count}</td>" for hits, count in (pre, dev, combined))
        rows.append(f"<tr><th scope='row'>{family}</th>{cells}</tr>")
    template = (WEB / "project.html").read_text()
    template = template.replace("__AUDIO__", data_url("audio/wav", excerpt.read_bytes()))
    template = template.replace("__SCORES__", "".join(rows)).replace("__DATA__", json.dumps(signal_data))
    embedded = json.dumps(replay_document(), ensure_ascii=False).replace("<", r"\u003c")
    return template.replace("__CASE__", embedded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="destination HTML file")
    output = parser.parse_args().output
    page = project_document()
    with TemporaryDirectory(dir=output.parent) as scratch:
        pending = Path(scratch) / "replay.html"
        pending.write_text(page, encoding="utf-8")
        pending.replace(output)


if __name__ == "__main__":
    main()
