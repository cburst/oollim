# Public development leaders

[Full ranked ablation](full-ablation.csv) · [Corpus-level tables](README.md)

Each row specifies one deployed profile. Entries show the selected blocks and macro points out of 300. See [all first places](all-leaders.csv) for penalties, calibration coefficients, metrics and ties. The three-source accuracy ties use XEUS baseline by lexical block order.

|Profile|Accuracy|Fluency|Prosody|
|---|---|---|---|
| raw-speechocean | xlsr:block12+xeus:block15+phoneticxeus:baseline+ipa 220.103 | xlsr:block12+ipa 233.351 | xlsr:block16+ipa 236.334 |
| raw-korean | xlsr:block14 257.875 | xlsr:block14+ipa 263.197 | xlsr:block14+ipa 267.282 |
| raw-aesop | xlsr:block19 242.753 | xlsr:block19 235.366 | xlsr:block19 245.306 |
| raw-koreanocean | xlsr:block12 267.307 | xlsr:block12+ipa 278.885 | xlsr:block12+ipa 278.372 |
| raw-aesopocean | xlsr:block16+xeus:block15+phoneticxeus:block19+ipa 283.673 | xeus:block15+phoneticxeus:baseline+ipa 283.063 | xlsr:block16+xeus:block15+phoneticxeus:block19+ipa 285.760 |
| raw-koreanaesop | xlsr:block16+phoneticxeus:block15+ipa 270.009 | xlsr:block14+xeus:block11+phoneticxeus:block17+ipa 269.245 | xlsr:block16+phoneticxeus:block15+ipa 273.831 |
| raw-aesopkoreanocean | xlsr:block12+xeus:baseline+phoneticxeus:block19+ipa 293.947 | xlsr:block14+xeus:block15+phoneticxeus:block17+ipa 292.691 | xlsr:block16+xeus:block17+phoneticxeus:block19+ipa 293.496 |
| calibrated-speechocean | xlsr:block19 225.349 | xlsr:block16+xeus:block6 239.335 | xlsr:block16+xeus:block6 241.536 |
| calibrated-korean | xlsr:block14 259.135 | xlsr:block14+ipa 263.210 | xlsr:block14+ipa 267.795 |
| calibrated-aesop | xlsr:block19 244.051 | xlsr:block19 237.140 | xlsr:block19 246.969 |
| calibrated-koreanocean | xlsr:block12+ipa 268.677 | xlsr:block12+ipa 278.891 | xlsr:block12+ipa 278.475 |
| calibrated-aesopocean | xlsr:block16+xeus:block15+phoneticxeus:block19+ipa 284.357 | xlsr:block22+xeus:block11+phoneticxeus:baseline+ipa 284.044 | xlsr:block19+xeus:block15+phoneticxeus:block19+ipa 286.714 |
| calibrated-koreanaesop | xlsr:block16+phoneticxeus:block15+ipa 270.124 | xlsr:block14+xeus:block11+phoneticxeus:block17+ipa 269.742 | xlsr:block16+phoneticxeus:block15+ipa 274.016 |
| calibrated-aesopkoreanocean | xlsr:block12+xeus:baseline+phoneticxeus:block19+ipa 294.408 | xlsr:block14+xeus:block15+phoneticxeus:block17+ipa 293.181 | xlsr:block16+xeus:block17+phoneticxeus:block19+ipa 294.023 |
| nested-speechocean | xlsr:block19 225.973 | xlsr:block16+xeus:block6 240.574 | xlsr:block16+xeus:block6 242.213 |
| nested-korean | xlsr:block14 260.778 | xlsr:block14+ipa 263.210 | xlsr:block14+ipa 267.795 |
| nested-aesop | xlsr:block19 244.051 | xlsr:block19 237.140 | xlsr:block19 246.969 |
| nested-koreanocean | xlsr:block12 271.180 | xlsr:block12+ipa 280.622 | xlsr:block12+ipa 280.753 |
| nested-aesopocean | xlsr:block16+xeus:block15+phoneticxeus:block19+ipa 284.460 | xlsr:block19+xeus:block11+phoneticxeus:baseline+ipa 284.223 | xlsr:block19+xeus:block15+phoneticxeus:block19+ipa 286.752 |
| nested-koreanaesop | xlsr:block16+phoneticxeus:block15+ipa 270.118 | xlsr:block14+xeus:block11+phoneticxeus:block17+ipa 269.742 | xlsr:block16+phoneticxeus:block15+ipa 274.134 |
| nested-aesopkoreanocean | xlsr:block12+xeus:baseline+phoneticxeus:block19+ipa 294.559 | xlsr:block14+xeus:block15+phoneticxeus:block17+ipa 293.353 | xlsr:block16+xeus:block17+phoneticxeus:block19+ipa 294.213 |
