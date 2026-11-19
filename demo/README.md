# FUNcube-1 demo data and validation

The included recordings come from two SatNOGS ground stations. The Pass Explorer checks each recording's SHA-256 before decoding it and compares complete 256-byte payloads. The demo manifest includes the source audio URLs, station packet bytes, and matching packets from overlapping observations.

| Recording | Source station | Result |
| --- | --- | --- |
| [15398104](https://network.satnogs.org/observations/15398104/) | DL7NDR VHF+UHF (4768) | 45 recovered packets, including all 40 the recording station published |
| [15410969](https://network.satnogs.org/observations/15410969/) | EU1AEM (2202) | 84/84 published packets recovered. The archived earlier BlindPass run reported zero. |

The first frame in recording 15398104 has 4,859 observed symbols and 341 leading erasures. The decoded packet hash is `e82d103f913a7e71ab9fe919a9dd4555606ab9c4969e5101cc1da20ad29c5270`. Two stations published identical bytes during overlapping passes. [Observation 15390636, station 2192](https://network.satnogs.org/observations/15390636/) · [Observation 15390643, station 5296](https://network.satnogs.org/observations/15390643/)

## Seven-recording evaluation

The frozen receiver initially hit all 88 complete station reference packets and all 168 packets from the fixed independent receiver on six held-out recordings. The independent comparison used gr-satellites 5.9.0 with 1,500 and 12,000 Hz audio offsets. Packet counts overlap across reference sources. A missing station reference gives no station denominator.

The six recordings then informed two changes, recording-edge erasures and a second pass for weak soft symbols. A seventh recording was reserved before the recording-edge build was frozen. The final receiver emitted 228 distinct packets counted within observations, matching all 115 station references and all 192 fixed independent-decoder packets. Of the 228, 222 have station or independent end-to-end corroboration. A separate error-correction decoder reproduced the remaining six using BlindPass's symbol estimates. The recording where both receivers returned zero had no station reference, so the number of transmitted packets there is unknown. [Per-observation counts and packet hashes](validation.json)

| SatNOGS observation | BlindPass packets | Station matches | Fixed independent matches | Station or independent end-to-end corroboration |
| --- | ---: | ---: | ---: | ---: |
| [15398104](https://network.satnogs.org/observations/15398104/) | 45 | 40/40 | 38/38 | 44 |
| [15392736](https://network.satnogs.org/observations/15392736/) | 30 | 27/27 | 24/24 | 28 |
| [15386164](https://network.satnogs.org/observations/15386164/) | 0 | — | 0 | 0 |
| [15398819](https://network.satnogs.org/observations/15398819/) | 38 | — | 35/35 | 36 |
| [15398212](https://network.satnogs.org/observations/15398212/) | 42 | — | 40/40 | 42 |
| [15390635](https://network.satnogs.org/observations/15390635/) | 12 | 3/3 | 2/2 | 12 |
| [15394449](https://network.satnogs.org/observations/15394449/) | 61 | 45/45 | 53/53 | 60 |

The first table's current results can be replayed with the included Ogg files. The earlier zero-packet count and the full seven-recording comparison are archived results. The official FUNcube Dashboard is an existing implementation of automatic FUNcube telemetry reception. [FUNcube Dashboard](https://funcube.org.uk/ground-segment/gui/)

## Attribution

SatNOGS Network contributors recorded the Ogg files and published the station packets under Creative Commons Attribution-ShareAlike. The Ogg files are byte-identical to the downloads. The manifest encodes station packets as hex. The regression fixture in `tests/fixtures` contains soft symbols derived from observation 15398104 under the same data license. The saved plugin certificates retain frame hashes in place of raw packet bytes. The explorer screenshot derives from observation 15398104 and is shared under the same data license. [SatNOGS data terms](https://network.satnogs.org/about/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) · [Recording and packet manifest](manifest.json)
