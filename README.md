# <img src="assets/oollim.png" width="40" alt="Studio microphone" align="absmiddle"> oollim

**Expert L2 English speech evaluation on a gaming PC**

*oollim* takes its name from the Korean **울림**: the resonance of a voice and the impression that remains.

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Apple Silicon](https://img.shields.io/badge/macOS-Apple_Silicon-000000?logo=apple&logoColor=white)
![Windows AMD64](https://img.shields.io/badge/Windows-AMD64-0078D4)
![Local inference](https://img.shields.io/badge/Inference-local_CPU-success)
[![License](https://img.shields.io/badge/License-source--available-orange)](LICENSE.md)

[![Paper DOI](https://img.shields.io/badge/Paper_DOI-10.48550%2FarXiv.2610.26406-blue)](https://doi.org/10.48550/arXiv.2610.26406)
[![Software DOI](https://img.shields.io/badge/Software_DOI-10.5281%2Fzenodo.24580947-blue)](https://doi.org/10.5281/zenodo.24580947)

## 🚀 Install

Download an installer from the [latest release](https://github.com/cburst/oollim/releases/latest).

| Platform | Download |
|---|---|
| 🍎 Apple Silicon Mac | [oollim-mac.zip](https://github.com/cburst/oollim/releases/latest/download/oollim-mac.zip) |
| 🪟 Windows Intel/AMD 64-bit | [oollim-windows.exe](https://github.com/cburst/oollim/releases/latest/download/oollim-windows.exe) |

### 🍎 macOS

1. Extract **oollim-mac.zip** and open **Install oollim.app**.
2. Follow the instructions and keep Terminal open while dependencies and models download.
3. The evaluation window opens when setup finishes. Reopen oollim from **~/Applications** afterward.

The previously published Mac package was Developer ID signed and notarized by Apple. Newly built packages require fresh signing and notarization before publication. macOS may ask you to confirm opening a downloaded app. **Homebrew is required** for the Pango PDF library: if setup reports that Homebrew is missing, install it from [brew.sh](https://brew.sh), then reopen oollim. Setup installs Pango when Homebrew is available.

### 🪟 Windows

1. Run **oollim-windows.exe** and follow the installer.
2. Open the **oollim desktop or Start menu shortcut**.
3. Keep the setup window open while dependencies and models download.

The Windows installer is **unsigned**. If SmartScreen displays “Windows protected your PC,” choose **More info → Run anyway** after confirming the download came from this repository. Managed computers may restrict this option.

### 💾 Setup, privacy, and troubleshooting

- Allow approximately **10 GB** for dependencies and models, plus temporary download space. Initial setup needs internet access; speech evaluation runs locally.
- Recordings are not sent to a cloud scoring service. Application files, environments, caches, models, and default results are stored under **oollim in your home folder**.
- First setup takes longer than later launches. If setup fails, resolve the displayed error and reopen oollim to retry. Removing a shortcut does not remove downloaded models or results.
- Start with a short recording: memory use rises sharply with duration, and CPU inference is not real time. Close memory-heavy applications if needed.
- For support, include your operating system, error message, and relevant setup log. Do not post private recordings or credentials.

Earlier releases passed native Mac GUI and interactive **Windows Server 2022** short-audio/PDF tests. Release-specific results are recorded with each installer. See [validation details](docs/VALIDATION.md). **Windows 11 has not been independently verified.** The rebuilt Mac installer requires author signing and notarization before publication; test the signed package before publishing. See [installation troubleshooting](docs/INSTALL.md) and [native build notes](packaging/README.md).

### 🧰 Install from source

Install native **64-bit Python 3.11** from [python.org](https://www.python.org/downloads/), extract this repository into a writable folder, and open a terminal there.

```sh
# macOS
python3.11 install.py
python3.11 oollim.py --gui
```

```powershell
# Windows
py -3.11 install.py
py -3.11 oollim.py --gui
```

The installer creates a `.venv`, installs dependencies and FFmpeg, and downloads pinned speech encoders with progress indicators. PDF export uses WeasyPrint 70.0 with Homebrew Pango on Mac and a verified standalone runtime on Windows. Omit `--gui` for terminal prompts and the Rich dashboard.

Use `install.py --plan` to preview setup, `--skip-models` to defer model downloads, or `--current` to use the invoking Python environment. Do not run the source installer with sudo or administrator privileges.

## 🖥️ Desktop interface

Select **Audio**, browse to a plain-text **Reference text** file, choose the **Results** location, and click **Evaluate**. **Current leaders** is the default: the selected accuracy, fluency, and prosody models can differ. Click **Advanced options** between Evaluate and Cancel to reveal separate family, ridge method, layer, and neural-network controls for each construct. Only trained combinations are offered. **Simple options** returns to the current-leaders profile. Click **Open PDF** when processing finishes. The GUI handles one recording at a time; folder processing is available through the command line.

The CSV contains whole-recording scores. The PDF includes sentence-level accuracy, fluency, and prosody, plus **experimental, uncalibrated word-accuracy highlights**. Word highlights are phone-support scores, not validated diagnoses of individual pronunciation errors. See the sentence and word report notes below.

## 🎧 Score a recording or folder

A reference transcript is required. On macOS:

```sh
# 🎵 One recording and its transcript
python3.11 oollim.py --audio "recording.m4a" --transcript "reference.txt" --output scores.csv

# 📁 A folder sharing one reference text
python3.11 oollim.py --folder "audio" --transcript "reference.txt" --output scores.csv

# 📝 A folder with a matching .txt transcript beside each recording
python3.11 oollim.py --folder "audio" --recursive --output scores.csv

# 🧪 Choose any family and public-development selection rule
python3.11 oollim.py --folder "audio" --transcript "reference.txt" --family korean --selection historical_grid_damae --output korean-historical.csv
```

🪟 On Windows, replace `python3.11` with `py -3.11` in these commands.

- 🎬 FFmpeg decodes supported audio and video containers automatically.
- ⏱️ Whole recordings must be **0.25–120 seconds** and no larger than **400 MiB**.
- 📊 Output includes accuracy, fluency, and prosody scores on the trained **0–10 scale**. Raw ridge predictions can exceed those endpoints; no silent clipping or calibration is applied.
- 🔄 Keep the CSV and its `.state.json` companion to resume. Rerun the same command; add `--retry-failed` to retry failures.
- 🩺 Run `oollim.py --doctor` with the same Python launcher to check dependencies and model assets.

## 🧠 What produces the scores?

Frozen **XLS-R**, **XEUS**, and **PhoneticXeus** representations combine with reference-phone diagnostics and supervised **ridge regression**. The encoders remain fixed; the scoring coefficients are trained. Each construct can use its own representation combination and training family.

| 🎯 Construct | 🧩 Current-leaders representation |
|---|---|
| Accuracy | XEUS + PhoneticXeus + 17 reference-phone diagnostics |
| Fluency | XEUS block 17 + XLS-R block 16 |
| Prosody | XEUS + XLS-R |

👪 Seven training families are available: `speechocean`, `korean`, `aesop`, `koreanocean`, `aesopocean`, `koreanaesop`, and `aesopkoreanocean`. The five ridge methods are retained with final-layer and supported intermediate-layer alternatives. Prosody uses final layers. Advanced choices select existing weights; changing a menu does not retrain a model.

| Method | Selection on public development data | Legacy CLI selection |
|---|---|---|
| **1G-S** | 1-grid, construct-specific Spearman | `spearman` |
| **1G-AMAE** | 1-grid, pronunciation-accuracy MAE | `damae` |
| **5G-AMAE** | 5-grid, pronunciation-accuracy MAE | `historical_grid_damae` |
| **3RB-C** | Three-ratio banded, construct-specific correlation | `banded_3ratio_spearman` |
| **3RB-A** | Three-ratio banded, pronunciation-accuracy MAE | `banded_3ratio_accuracy_mae` |

**Version 0.5.0 defaults to Current leaders:** final-layer **koreanocean / 1G-S** accuracy, intermediate-layer **aesopocean / 3RB-C** fluency, and final-layer **koreanocean / 5G-AMAE** prosody. The layer experiment improved fluency agreement and error; the previous accuracy model is retained because the proposed replacement increased error.

The versioned default is `models/current-leaders-v1/family.json`; portable advanced bundles are in `models/layer-options-v1/`. Evaluated coefficients are copied unchanged. Earlier bundles remain available in `models/selection-comparison-v1/`, `models/banded-3ratio-v1/`, and `models/<family>/`. To reproduce the original deployed SpeechOcean model, use `--model models/speechocean/family.json`. CSVs and resume fingerprints distinguish model versions. Use a separate output filename for each configuration.

“Construct-wise correlation” means development Spearman for each construct. “Pronunciation-accuracy error” means development accuracy-construct MAE; fluency and prosody retain their own output coefficients.

The **1-grid** is `[0.001, 0.01, 0.1, 1, 10, 100]`; the **5-grid** is `[0.00005, 0.0005, 0.005, 0.05, 0.5, 5]`. **Three-ratio banded ridge** tests XLS-R/XEUS penalty ratios `1/4, 1, 4` for fluency and prosody. Its accuracy head is the corresponding refined scalar-ridge head, not a banded accuracy fit. See [the full protocol](experiments/grid-options-v1/PROTOCOL.md) for the scalar search and equal-penalty fallback.

For accuracy-MAE conditions, accuracy selects the penalty for each representation combination; fluency and prosody share the penalty chosen for their common features but retain separate output coefficients. These rules describe training-time selection, not live adaptation to your recording.

## 🔬 Reproduce the work

### ⚡ Fast tests and published tables

These checks require **no corpus, encoder weights, API credential, GPU, or paid service**. From the repository folder on macOS:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[test,evaluation]'
.venv/bin/python -m pytest -q
.venv/bin/python -m reproduce.tables
.venv/bin/python -m reproduce.layer_leader_tables --output output/leaders
```

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[test,evaluation]'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m reproduce.tables
.\.venv\Scripts\python.exe -m reproduce.layer_leader_tables --output output/leaders
```

📊 [Completed development tables](results/seven-families-v1.md) report all 63 aggregate comparisons; the underlying data are in `results/seven-families-v1.json`.

### 🏋️ Corpus preparation, extraction, and training

Follow the [experiment reproduction guide](docs/REPRODUCE.md) for acquisition, corpus preparation, feature extraction, training, and evaluation. Using your environment’s Python:

```sh
python -m reproduce.prepare --help
python -m reproduce.extract --help
python -m reproduce.train --help
```

🗂️ `reproduce/` provides portable entry points, `speech/pronunciation/` contains encoder and scoring implementations, and `models/` holds the trained ridge bundles. `speech/scripts/` preserves historical research runners with their experiment-specific layouts.

✅ The original five-method comparison contains **35 family/selection configurations**. The layer update compares these with **35 intermediate-layer alternatives** for accuracy and fluency, while prosody retains its final-layer configurations. [Layer evaluation aggregates](results/layer-release-v1/two-reference-all.csv) include Spearman, QWK and MAE against the matched two-rater references. The revised main table reports construct-specific leaders and ties, with uncertainty documented in the supplementary tables. The expanded paired analysis covers **510 contrasts**, including all banded configurations versus human and Azure baselines and previous S/D/H leaders. See [four-approach results](results/four-ridges-v1/README.md) and [paired protocol](results/paired-four-ridges-v1/PROTOCOL.md). The separate **315-configuration representation ablation** retains its **.01 promotion threshold** and public-development selections; see `results/ablation-mac-v1/`.

🔎 The portable solver is checked against direct normal equations and the historical solver, with synthetic integration tests. A complete clean-environment raw-corpus → encoder → seven-family rerun has **not** been performed for this release. Pinned source and model manifests support that verification; see [validation details](docs/VALIDATION.md).

### 🧾 Contributor validation update

Six contributor PRs are integrated with their histories preserved. They add official SpeechOcean test results for the earlier configuration, runtime equivalence checks, pronunciation coverage, pause features, segment scoring, and rater/age diagnostics. The current scoring heads and application predictions are unchanged. See the [review and test report](docs/reviews/december-2026-contributions.md) and Appendix I of the [updated local paper](paper/oollim-arxiv.pdf). The local manuscripts include these additions; the linked arXiv version may precede this update.

## 🧑‍🏫 Independent evaluation

Evaluation runs locally through `oollim.py`. The repository provides analysis code for Spearman correlation, QWK, and paired-bootstrap comparisons, alongside aggregate results for reconstructing the published tables. Independently recomputing the external evaluation statistics requires recording-level human ratings and system predictions, which are private and not included in the release.

## 📌 Scope and provenance

- 🔒 No private recordings, row-level ratings, credentials, or dataset archives are included; private evaluation data are not used for training or calibration.
- 📦 Small ridge heads for all seven families are released with permissions confirmed by the author, under the [non-commercial weight terms](models/WEIGHTS-LICENSE.md). Encoders download separately. See [rights and restrictions](docs/RIGHTS.md).
- 🧭 Development partitions guide model choices. The original scoring-head selection excluded the official SpeechOcean test; contributor analyses subsequently evaluated an earlier configuration on that partition, as documented in Appendix I. Private evaluation recordings remain excluded from fitting and tuning.
- 🔍 Speaker-disjoint splits do not resolve possible pretrained-model exposure to evaluation corpora.


## 📄 Paper and supplementary materials

- 📚 [arXiv paper with all appendices](https://arxiv.org/abs/2610.26406) · [PDF](https://arxiv.org/pdf/2610.26406) · [LaTeX source](paper/oollim-arxiv.tex)
- 🎤 [Interspeech-format paper](paper/oollim-interspeech.pdf) · [LaTeX source](paper/oollim-interspeech.tex)
- 📎 [Interspeech supplement](paper/oollim-interspeech-supplementary.pdf) · [LaTeX source](paper/oollim-interspeech-supplementary.tex)

To build the complete arXiv-format edition with a LaTeX installation:

```sh
cd paper
pdflatex -interaction=nonstopmode -halt-on-error oollim-arxiv.tex
pdflatex -interaction=nonstopmode -halt-on-error oollim-arxiv.tex
```

📝 These are manuscript drafts supplied with the reproduction package; inclusion does not imply publication or acceptance.

## ⚖️ License

Original code and documentation are **source-available** under the [Custom Source-Available License (Non-Production Use Only)](LICENSE.md), copyright 2026 R ROSE. Production use requires a separate license. Third-party model and dataset terms remain separate; the author’s license does not grant rights to those resources.

## ⚙️ Runtime and release history

The runtime retains the 0.4.1 inference improvements and runs with reduced attention-memory retention, inference-only scaled-dot-product attention, and process-local checksum reuse. See [release notes](docs/RELEASE-0.4.1.md) for validation and limitations. The independent [resource audit](contrib/E2/AUDIT.md) and [official SpeechOcean test evaluation](contrib/X4/README.md) are included as additional reproduction evidence.

The layer update and its evaluation are documented in [release 0.5.0](docs/RELEASE-0.5.0.md). Private recordings and ratings remain excluded from this repository.
