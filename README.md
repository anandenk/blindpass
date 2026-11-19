# BlindPass

BlindPass turns public amateur-satellite recordings into inspectable telemetry. The FUNcube-1 Pass Explorer shows the recording, the recovered packets, and a byte-for-byte comparison with what ground stations published. The receiver runs locally with Python and C signal processing.

On the default recording, BlindPass recovered **45 packets** and matched **all 40** packets published by the recording station. The opening transmission began **341 symbols before the recording started**. BlindPass treated the missing symbols as erasures and recovered the same 256 bytes that two other stations published. [Capture and validation details](demo/README.md)

![BlindPass Pass Explorer showing the received signal, a partially recorded frame, and recovered spacecraft telemetry](demo/explorer.png)

## Run the demo

From a clone, use Python 3.14, a C compiler (Apple Command Line Tools on macOS), and FFmpeg with MP3 encoding on your PATH. The demo recordings are included.

```sh
git clone https://github.com/anandenk/blindpass.git
cd blindpass
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m blindpass.funcube_explorer
```

Open [the Pass Explorer](http://127.0.0.1:8765). Start with **Listen to this message**, then open **See how we checked** to compare the recovered bytes. **See what improved** opens the recording where the earlier receiver returned zero packets and the current receiver recovered all 84 published reference packets. You can also open your own FUNcube-1 WAV or Ogg file.

```sh
python -m unittest discover -s tests -v
python -m blindpass.cli crack demo/15398104.ogg
```

The pass explorer uses the dedicated FUNcube receiver. The broader `crack` command also tries other registered satellite decoders and prints JSON. Some research checks require the original local recordings. The demo and its evidence run from the files in this repo.

## How it works

- [Signal acquisition](blindpass/funcube.py) estimates the carrier from recurring spectral peaks, tracks drift, and recovers timing for the 1,200-baud differential BPSK signal.
- [Frame decoding](blindpass/plugins/plugin_ao40_funcube_viterbi_rs.py) passes soft symbol confidence to a [Viterbi and Reed–Solomon decoder](blindpass/concatenated_fec.py). Frames can survive a cropped recording edge or weak symbols.
- [Verification](blindpass/plugin_verifier.py) runs known-frame, randomized null, and corruption checks for decoder candidates. The explorer compares complete 256-byte payloads with station references.

FUNcube-1 uses a known protocol. The validation covers recordings from multiple stations and conditions for that protocol. [Results and packet hashes](demo/README.md)

## What I’d build with Devin

I’d use Devin for a multi-pass receiver development task. Start with a publicly documented amateur-satellite downlink that BlindPass does not support, implement a decoder plugin from development recordings, and run it against a frozen test set from other stations. The deliverable is a reviewable PR with the decoder, replay fixtures, and a report that shows which reference packets it recovered and what it accepted on negative controls.

The research question is whether the same development and verification loop transfers to another modulation or framing scheme. The FUNcube demo gives Devin a working receiver, a plugin interface, and a concrete benchmark to use as a starting point. Once merged, the new decoder would run locally like the FUNcube receiver.
