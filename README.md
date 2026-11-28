# BlindPass

BlindPass investigates what can be learned from an unfamiliar satellite radio recording. The goal is a local system that detects a transmission, develops a reusable decoder when existing receivers miss it, and checks the recovered packets on later passes. A second research track uses changes in received frequency across passes to estimate orbital motion.

**[Open the standalone BlindPass project demo](demo/BlindPass.html)** in a browser. Download the HTML first when viewing it on GitHub. The recordings, benchmark results and packet comparisons work offline.

## Where development stands

| Research question | Current evidence |
| --- | --- |
| Can a decoder be developed from an unfamiliar recording? | Two agent-developed plugins recovered four checksum-valid frames on the Reaktor Hello World development clip and nine on the Lucky-7 clip. Each rejected all 1,000 shuffled or random bitstream controls. [Reaktor certificate](blindpass/plugins/plugin_ti_cc112x_pn9_crc16.cert.json) · [Lucky-7 certificate](blindpass/plugins/plugin_si446x_4k8_pn9_offset8_crc16.cert.json) |
| Will the same decoder work at another station? | Across four subsequent passes per spacecraft, the Reaktor repair matched **17/18** published packets (original **10/18**). Lucky-7 matched **0/342**. [Cross-station benchmark](benchmarks/plugin_transfer/README.md) |
| Can a receiver explain and repair a missed packet? | FUNcube-1 provides a reproducible example with two real recordings, an earlier receiver failure and a clipped packet corroborated by two other stations. [Interactive replay](demo/BlindPass.html) · [Seven-pass evaluation](demo/README.md#seven-recording-evaluation) |
| What can the signal say about motion? | The prototype includes Doppler fitting and multipass orbit estimation. Accuracy on new passes with independent orbital references remains an open validation task. [Orbit model](blindpass/astrodynamics.py) |

The end-to-end milestone is an unattended run that starts with an unlabeled public downlink, records what the existing receiver missed, produces a new decoder, and recovers independently verifiable bytes on a pass reserved before development. Multi-pass orbital inference has its own accuracy test. The wider instrument roadmap also includes local SDR acquisition and passive-radar experiments.

## Run BlindPass

Use Python 3.14, a C compiler and FFmpeg. From the repository directory on macOS or Linux, install the dependencies and analyze the included Reaktor pass excerpt. The CLI runs signal triage and tries the registered decoder families. It takes the audio path as its only input.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m blindpass.cli crack demo/reaktor-8101462.wav
```

The station’s published packet is bundled with the excerpt. The [cross-station experiment](benchmarks/plugin_transfer/README.md) explains the byte comparison and includes instructions for reproducing the full-pass results.

To run the regression suite:

```sh
python -m unittest discover -s tests -v
```

## Case study · FUNcube-1

On one pass the ground station started recording 0.284 seconds into a transmission. BlindPass recovered the full 256-byte packet. Two other ground stations published identical bytes.

Select **Open the FUNcube case study** in the project demo to inspect the two recordings and their signal plots.

![The BlindPass explorer showing the recorded signal, the partially recorded message and the spacecraft readings](demo/explorer.png)

Select **See how we checked** for the byte comparison or **See what improved** to replay the original receiver failure. The [case study](demo/README.md) describes both recordings, the seven-pass evaluation and the limits of the result.

To use the FUNcube explorer on your own WAV or Ogg, run the following command and open [the local explorer](http://127.0.0.1:8765). FFmpeg needs MP3 encoding for playback.

```sh
python -m blindpass.funcube_explorer
```

To rebuild the standalone replay, run `python -m blindpass.export_replay demo/BlindPass.html`. Recording credits and data licensing are in the [demo attribution](demo/README.md#attribution) and the [Reaktor excerpt record](benchmarks/plugin_transfer/README.md#recording-credits).
