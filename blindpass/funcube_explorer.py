"""Loopback FUNcube-1 pass explorer. Run with python -m blindpass.funcube_explorer."""

import argparse
from collections import OrderedDict
from hashlib import sha256
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import unquote, urlsplit
from uuid import uuid4

import numpy as np
from PIL import Image
from scipy import fft, signal

from .concatenated_fec import AO40_FRAME_SYMBOLS, load_wav_signal
from .funcube import BAUD, funcube_soft_symbols
from .plugins.plugin_ao40_funcube_viterbi_rs import decode_soft
from .synthesizer import plugin_audio_path

WEB = Path(__file__).with_name("funcube_web")
DEMO = Path(__file__).resolve().parents[1] / "demo"
COMPARE_PASS = "15410969"
MAX_SECONDS = 900
UPLOAD_CACHE = 3


class Archive:
    def __init__(self, directory):
        self.directory = directory
        manifest = directory / "manifest.json"
        passes = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else []
        self.index = {entry["info"]["id"]: entry for entry in passes}

    def catalog(self):
        return [entry["info"] for entry in self.index.values()]

    def replay(self, ident, target):
        entry = self.index[ident]
        source = self.directory / entry["audio"]
        with source.open("rb") as audio:
            if sha256_digest(audio) != entry["sha256"]:
                raise ValueError("The saved audio no longer matches its archived checksum.")
        with plugin_audio_path(str(source)) as wav:
            return decode_pass(wav, entry["info"], target, self.references(entry))

    def references(self, entry):
        station = {sha256(bytes.fromhex(packet)).hexdigest(): packet for packet in entry["station_packets"]}
        return station, entry["other_stations"], entry["historic_count"], entry["info"]["stationId"], entry["evidence"]


def waterfall(audio, fs, carrier, path):
    """Save a time-frequency raster with one FFT centered in each time column."""
    if fs > 48000:
        divisor = math.gcd(fs, 48000)
        audio = signal.resample_poly(audio, 48000 // divisor, fs // divisor)
        fs = 48000
    nfft = 4096
    padded = np.pad(audio, (nfft // 2, nfft // 2))
    count = min(4800, max(2, math.ceil(len(audio) / fs * 9)))
    starts = ((np.arange(count) + 0.5) / count * len(audio)).astype(int)
    sampling_grid = np.arange(nfft)
    window = signal.windows.hann(nfft, sym=False).astype(np.float32)
    magnitude = np.empty((count, nfft // 2 + 1), dtype=np.float32)
    for start in range(0, count, 96):
        windows = padded[starts[start:start + 96, None] + sampling_grid] * window
        magnitude[start:start + 96] = np.abs(fft.rfft(windows)) * (2 / window.sum())
    power = 20 * np.log10(np.maximum(magnitude, 1e-7))
    nyquist = fs / 2
    center = float(np.median(carrier[:, 1])) if len(carrier) else None
    band = (max(0, center - 2300), min(nyquist, center + 2300)) if center is not None else (0, nyquist)
    bins = slice(int(band[0] / nyquist * (nfft // 2)), int(band[1] / nyquist * (nfft // 2)) + 1)
    base, peak = np.percentile(power[:, bins], [48, 99.6])
    top = float(max(peak, base + 15))
    floor = float(max(base - 8, top - 56))
    intensity = np.clip((power - floor) / (top - floor) * 255, 0, 255).astype(np.uint8)
    # Dark blue through teal and pale gold. Palette indexes are linear in dB.
    anchors = [0, 45, 92, 145, 199, 255]
    colors = [(6, 11, 24), (16, 29, 65), (30, 57, 110), (31, 105, 140), (77, 186, 174), (252, 229, 150)]
    palette = np.stack([np.interp(np.arange(256), anchors, channel) for channel in zip(*colors)], axis=-1)
    image = Image.fromarray(intensity.T[::-1]).convert("P")
    image.putpalette(palette.astype(np.uint8).flatten().tolist())
    image.save(path)
    return {"nyquist": nyquist, "band": band, "lowDb": round(floor), "highDb": round(top)}


def decode_pass(wav, info, target, references):
    audio, fs = load_wav_signal(wav)
    if not len(audio) or not np.isfinite(audio).all() or not 1000 <= fs <= 192000:
        raise ValueError("The recording needs finite audio samples at a supported sample rate.")
    if len(audio) > MAX_SECONDS * fs:
        raise ValueError("The recording is longer than 15 minutes. Trim it and try again.")
    diagnostics = {}
    soft = funcube_soft_symbols(audio, fs, diagnostics=diagnostics)
    time = diagnostics.get("symbol_seconds", np.empty(0))
    carrier = diagnostics.get("carrier", np.empty((0, 2)))
    station, other_stations, historic, station_id, ledger = references
    frames = []
    for frame in sorted(decode_soft(soft), key=lambda frame: frame["raw_bit_span"]):
        summary = frame["decoded_summary"]
        payload = frame["frame_bytes_hex"]
        digest = sha256(bytes.fromhex(payload)).hexdigest()
        start, end = frame["raw_bit_span"]
        leading = summary.get("missing_leading_symbols", 0)
        trailing = summary.get("missing_trailing_symbols", 0)
        evidence = [tag for tag in ledger.get(digest, []) if tag not in ("station", "simultaneous_other_stations")]
        matches = other_stations.get(digest, []).copy()
        if digest in station:
            matches.insert(0, {"hex": station[digest], "station": station_id, "observation": info["id"]})
            evidence.insert(0, "station")
        if digest in other_stations:
            evidence.insert(0, "simultaneous_other_stations")
        frames.append({
            "id": len(frames) + 1, "hex": payload, "sha256": digest,
            "start": float(time[start] - leading / BAUD), "end": float(time[end - 1] + (1 + trailing) / BAUD),
            "observed": [start, end], "leading": leading, "trailing": trailing,
            "summary": summary, "evidence": evidence, "matches": matches,
        })
    spectrum = waterfall(audio, fs, carrier, target / "waterfall.png")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "wav", "-i", str(wav), "-map", "0:a:0",
                    "-ac", "1", "-ar", "48000", "-c:a", "libmp3lame", "-b:a", "128k", str(target / "audio.mp3")],
                   capture_output=True, check=True, timeout=35)
    matched = len({frame["sha256"] for frame in frames} & station.keys())
    return {
        "info": info, "duration": len(audio) / fs, "baud": BAUD, "frameSymbols": AO40_FRAME_SYMBOLS,
        "spectrum": spectrum, "carrier": np.round(carrier, 3).tolist(), "packets": frames,
        "stationCount": len(station), "stationMatches": matched, "historicCount": historic,
        "media": {"plot": f'/media/{info["id"]}/waterfall.png', "audio": f'/media/{info["id"]}/audio.mp3'},
    }


class Explorer(ThreadingHTTPServer):
    def __init__(self, port, data_dir, workspace):
        self.archive = Archive(data_dir)
        self.workspace = workspace
        self.cache = {}
        self.uploads = OrderedDict()
        self.jobs = Lock()
        self.assets = Lock()
        super().__init__(("127.0.0.1", port), Handler)

    def replay(self, ident):
        if ident in self.cache:
            return self.cache[ident]
        target = self.workspace / ident
        target.mkdir(exist_ok=True)
        try:
            result = self.archive.replay(ident, target)
        except Exception:
            shutil.rmtree(target, ignore_errors=True)
            raise
        with self.assets:
            self.cache[ident] = result
        return result

    def upload(self, source, name):
        ident = uuid4().hex
        info = {"id": ident, "title": name, "group": "Local recording"}
        target = self.workspace / ident
        target.mkdir()
        try:
            with plugin_audio_path(str(source)) as wav:
                result = decode_pass(wav, info, target, ({}, {}, None, None, {}))
        except Exception:
            shutil.rmtree(target, ignore_errors=True)
            raise
        with self.assets:
            self.cache[ident] = result
            self.uploads[ident] = None
            if len(self.uploads) > UPLOAD_CACHE:
                oldest, _ = self.uploads.popitem(last=False)
                self.cache.pop(oldest, None)
                shutil.rmtree(self.workspace / oldest)
        return result


def sha256_digest(stream):
    digest = sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


class Handler(BaseHTTPRequestHandler):
    server: Explorer

    def setup(self):
        self.request.settimeout(25)
        super().setup()

    def respond(self, status, content_type, length, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        for key, value in (headers or {}).items():
            self.send_header(key, str(value))
        self.end_headers()

    def json(self, data, status=HTTPStatus.OK):
        body = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
        self.respond(status, "application/json", len(body))
        self.wfile.write(body)

    def local_request(self):
        port = self.server.server_port
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        if host in allowed and origin in (None, f"http://{host}"):
            return True
        self.json({"error": "Open the explorer through its localhost address."}, HTTPStatus.FORBIDDEN)
        return False

    def do_GET(self):
        self.get_resource()

    def do_HEAD(self):
        self.get_resource(head=True)

    def get_resource(self, head=False):
        if not self.local_request():
            return
        path = urlsplit(self.path).path
        static = {"/": ("index.html", "text/html; charset=utf-8"),
                  "/explorer.css": ("explorer.css", "text/css"),
                  "/explorer.js": ("explorer.js", "text/javascript"),
                  "/favicon.svg": ("favicon.svg", "image/svg+xml")}
        if path in static:
            name, content_type = static[path]
            with (WEB / name).open("rb") as file:
                self.serve_file(file, content_type, head)
            return
        media = re.fullmatch(r"/media/([a-z0-9]+)/(waterfall\.png|audio\.mp3)", path)
        if media:
            ident, name = media.groups()
            with self.server.assets:
                file = (self.server.workspace / ident / name).open("rb") if ident in self.server.cache else None
            if file is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            with file:
                self.serve_file(file, "audio/mpeg" if name.endswith("mp3") else "image/png", head)
            return
        if path == "/api/passes" and not head:
            self.json({"passes": self.server.archive.catalog(), "compare": COMPARE_PASS})
            return
        if path.startswith("/api/passes/") and not head:
            ident = path.removeprefix("/api/passes/")
            if ident in self.server.archive.index:
                self.run_job(lambda: self.server.replay(ident))
                return
        self.send_error(HTTPStatus.NOT_FOUND)

    def serve_file(self, file, content_type, head):
        size = file.seek(0, 2)
        start, end = 0, size - 1
        headers = {"Accept-Ranges": "bytes"}
        status = HTTPStatus.OK
        requested = self.headers.get("Range")
        if requested:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
            if match and match[1]:
                start = int(match[1])
                end = min(end, int(match[2])) if match[2] else end
            elif match and match[2]:
                start = max(0, size - int(match[2]))
            else:
                start = size
            if start > end:
                self.respond(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, content_type, 0,
                             {"Content-Range": f"bytes */{size}"})
                return
            status = HTTPStatus.PARTIAL_CONTENT
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        remaining = end - start + 1
        self.respond(status, content_type, remaining, headers)
        if not head:
            file.seek(start)
            try:
                while remaining:
                    chunk = file.read(min(remaining, 64 * 1024))
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass  # The browser can abandon a media range after seeking.

    def do_POST(self):
        if not self.local_request():
            return
        if self.path != "/api/decode":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        name = Path(unquote(self.headers.get("X-Audio-Name", ""))).name
        suffix = Path(name).suffix.lower()
        length = self.headers.get("Content-Length", "")
        if suffix not in {".wav", ".ogg"} or not length.isdecimal() or int(length) < 12:
            self.json({"error": "Choose a .wav or .ogg recording."}, HTTPStatus.BAD_REQUEST)
            return
        self.run_job(lambda: self.receive_audio(name, suffix, int(length)))

    def receive_audio(self, name, suffix, remaining):
        header = self.rfile.read(12)
        is_wav = header[:4] in (b"RIFF", b"RIFX", b"RF64") and header[8:12] == b"WAVE"
        if (suffix == ".wav" and not is_wav) or (suffix == ".ogg" and header[:4] != b"OggS"):
            raise ValueError("The file contents don’t match the selected audio format.")
        remaining -= len(header)
        with TemporaryDirectory(dir=self.server.workspace) as folder:
            source = Path(folder) / f"recording{suffix}"
            with source.open("wb") as out:
                out.write(header)
                while remaining:
                    chunk = self.rfile.read(min(256 * 1024, remaining))
                    if not chunk:
                        raise ValueError("The recording upload ended unexpectedly.")
                    out.write(chunk)
                    remaining -= len(chunk)
            return self.server.upload(source, name[:180])

    def run_job(self, job):
        if not self.server.jobs.acquire(blocking=False):
            self.json({"error": "A recording is already being decoded. Wait for it to finish and try again."},
                      HTTPStatus.SERVICE_UNAVAILABLE)
            return
        status = HTTPStatus.OK
        try:
            payload = job()
        except ValueError as error:
            status, payload = HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(error)}
        except (subprocess.SubprocessError, EOFError) as error:
            self.log_error("Audio processing failed: %s", error)
            status, payload = HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "The recording could not be read as audio."}
        except OSError as error:
            self.log_error("Explorer file error: %s", error)
            status, payload = HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Could not read or save the recording data."}
        finally:
            self.server.jobs.release()
        try:
            self.json(payload, status)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=DEMO,
                        help="directory containing the demo manifest and recordings")
    args = parser.parse_args()
    if not shutil.which("ffmpeg"):
        parser.error("FFmpeg is required on PATH for audio decoding and playback.")
    with TemporaryDirectory(prefix="blindpass-explorer-") as directory:
        with Explorer(args.port, args.data_dir, Path(directory)) as server:
            print(f"FUNcube-1 Pass Explorer · http://127.0.0.1:{server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
