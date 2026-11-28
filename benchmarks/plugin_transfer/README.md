# Do generated decoders transfer to other stations?

The original Reaktor Hello World and Lucky-7 decoders recovered four and nine checksum-valid frames on their respective development clips. Each passed 1,000 shuffled and random bitstream trials. This experiment asks whether they can also recover packets published by independent stations on other passes. Both spacecraft used GFSK radio signals with different framing. The receivers were given station audio under a neutral WAV filename. The evaluator used the spacecraft labels to score their outputs.

| Spacecraft and cohort | Recordings | Original exact matches | Revised exact matches |
| --- | ---: | ---: | ---: |
| Reaktor · original trial | 2 | 1 / 8 | 8 / 8 |
| Reaktor · first reserved pass | 1 | 0 / 1 | 0 / 1 |
| Reaktor · additional evaluation | 3 | 10 / 17 | 17 / 17 |
| Lucky-7 · original trial | 2 | 0 / 13 | 0 / 13 |
| Lucky-7 · first reserved pass | 1 | 0 / 1 | 0 / 1 |
| Lucky-7 · additional evaluation | 3 | 0 / 341 | 0 / 341 |

The original four passes were selected before decoding and became available for diagnosis. One development pass from each family informed the investigation. The next two passes were reserved before opening their recordings. Both missed their single reference. A further six observations were then selected using a fixed rule on different archive dates. The same revised code processed both rounds. Selection required published station packets, so these scores describe this cohort only. Different station IDs can share an operator.

## What changed

The original Reaktor decoder ran a timing loop across a whole recording. The added acquisition path searches for the known sync word at each of five possible sampling phases and both polarities. For each candidate burst it applies the existing length, dewhitening and CRC checks. It runs through the normal multi-protocol CLI and accepts no spacecraft or station identifier. The Lucky-7 decoder is unchanged. Its failure on station-referenced recordings is unresolved. [Acquisition code](../../blindpass/cc11xx_bursts.py) · [Receiver freeze](repair-freeze.json)

The revised Reaktor receiver matched **17 of 18** published packets on four subsequent passes, compared with **10 of 18** from the original. It emitted three other distinct checksum-valid frames on those passes without an exact match in the same stations’ published packets. The Lucky-7 receiver matched **0 of 342** on its four subsequent passes. These are tests of previously developed decoder families. A blind synthesis trial still needs to start from an unsupported recording and generate the decoder during the run.

## Reproduce the comparison

From the project root with the dependencies installed, these commands download the selected Ogg recordings and station packets into a reusable cache. Run once without the repair and once with it. The scorer checks source-file hashes and downloaded file hashes and outputs per-pass packet hashes and misses.

```sh
for cohort in original holdout extension
do
  python benchmarks/plugin_transfer/replay.py /tmp/blindpass-transfer --cohort "$cohort"
  python benchmarks/plugin_transfer/replay.py /tmp/blindpass-transfer --cohort "$cohort" --repaired
done
```

Each decoder runs on every recording before the scorer opens the station packets. Both receive identical audio. Scoring deduplicates within an observation and checks full-frame equality and full-payload equality separately. For Reaktor the published payload excludes the length byte and two CRC bytes. For Lucky-7 it excludes the two CRC bytes. One Lucky-7 station published 337 attachments containing 336 distinct payloads. Source code, score definitions, selection rules, URLs and checksums are retained with the trial.

| Cohort | Selection | Original results | Revised results |
| --- | --- | --- | --- |
| Original | [Four passes](selection.json) | [Frozen plugins](scores.json) | [Development replay](repaired-scores.json) |
| First holdout | [Two passes](holdout.json) | [Original](holdout-baseline.json) | [Revised](holdout-scores.json) |
| Extension | [Six passes](extension.json) | [Original](extension-baseline.json) | [Revised](extension-scores.json) |

## Recording credits

The bundled Reaktor example uses the PE0SAT-12 recording of observation 8101462. The excerpt contains samples 2,800,732 through 2,997,531 of its decoded 48 kHz audio, peak-normalized and converted to 16-bit mono PCM. The adjacent 113-byte binary is the station’s published payload. Its SHA-256 is `8610c3690b0eff266fe173612217ce64c62d49dd359c2320abfda091018423c7`. The audio, derived waveform and station packet are provided under CC BY-SA 4.0. Each benchmark manifest identifies its contributing stations. [Original observation](https://network.satnogs.org/observations/8101462/) · [Published packet](https://s3.eu-central-1.wasabisys.com/satnogs-network/data_obs/2023/8/31/11/8101462/data_8101462_2023-08-31T11-58-54_g0) · [License](https://creativecommons.org/licenses/by-sa/4.0/)
