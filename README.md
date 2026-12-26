# <img src="assets/oollim.png" width="40" alt="Studio microphone" align="absmiddle"> oollim

**Expert L2 English speech evaluation on a gaming PC**

## Oollim 0.6.0 · Speech assessment and validation

[All 21 profiles](results/exhaustive/LEADERS.md) · [First places including ties](results/exhaustive/all-leaders.csv) · [Reproduction protocol](experiments/scalar-v2/PROTOCOL.md)

The default whole-recording model uses the raw three-source leaders. Choose a training subset with `--family` and add `--selection calibrated` or `--selection nested` for the two public-training calibration procedures. The earlier 52-configuration comparison remains available with `--selection scalar_mse`. Advanced per-construct menus retain historical options. Each current profile has separate accuracy, fluency and prosody heads. Calibration is embedded in the weights and applied once. CPU and CUDA use the same checkpoints.

The public development sets served for selection. We report the three modes separately because the small differences between them need independent validation.

*oollim* takes its name from the Korean **울림**: the resonance of a voice and the impression that remains.

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Apple Silicon](https://img.shields.io/badge/macOS-Apple_Silicon-000000?logo=apple&logoColor=white)
![Windows AMD64](https://img.shields.io/badge/Windows-AMD64-0078D4)
![Local inference](https://img.shields.io/badge/Inference-CPU_and_CUDA-success)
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

# 🧪 Choose a training family
python3.11 oollim.py --folder "audio" --transcript "reference.txt" --family korean --output korean.csv
```

🪟 On Windows, replace `python3.11` with `py -3.11` in these commands.

- 🎬 FFmpeg decodes supported audio and video containers automatically.
- ⏱️ Whole recordings must be **0.25–120 seconds** and no larger than **400 MiB**.
- 📊 Output includes accuracy, fluency, and prosody scores on the trained **0–10 scale**. Raw ridge predictions can exceed those endpoints; the selected profile determines calibration.
- 🔄 Keep the CSV and its `.state.json` companion to resume. Rerun the same command; add `--retry-failed` to retry failures.
- 🩺 Run `oollim.py --doctor` with the same Python launcher to check dependencies and model assets.

## Public-corpus models

This branch uses one scalar ridge penalty per construct. Five speaker-disjoint folds select the penalty by mean squared error. The three public source corpora receive equal weight in representation selection and in the pooled default. The seven nonempty training subsets are available through `--family`. Previously released installers may still use earlier heads. Install from this checkout to reproduce these scores.

| Target | Selected features |
|---|---|
| Accuracy | XLS-R 16, XEUS final, PhoneticXeus 15, phone diagnostics |
| Fluency | XEUS 17, PhoneticXeus final |
| Prosody | XLS-R final, XEUS final, PhoneticXeus 17, phone diagnostics |

The pinned dictionary is consulted first. The fallback handles normalization, compounds and predicted pronunciations. Use `--strict-reference` for dictionary-only assessment. Check reference status when interpreting unfamiliar words.

For NVIDIA whole-recording inference on x86-64 Windows or Linux, use `python install.py --cuda` and add `--device cuda` to a CLI scoring command. The GUI and granular analysis use CPU. The [API adapter](service_current/README.md) provides CPU and CUDA workers with the same heads.

## Reproduction and papers

- [Source preparation](docs/REPRODUCE.md) and [current analysis protocol](experiments/scalar-v2/PROTOCOL.md)
- [Full ablation CSV](results/exhaustive/full-ablation.csv) · [All 275,184 source evaluations and column definitions](results/exhaustive/README.md)
- [Interspeech manuscript](paper/oollim-interspeech.pdf), [supplement](paper/oollim-interspeech-supplementary.pdf) and [combined manuscript](paper/oollim-arxiv.pdf)

[Stella as deployed](results/stella-060/Stella305-0.6.0-out-of-box-profiles.html) · [Stella with local recalibration](results/stella-060/Stella305-0.6.0-calibrated-profiles.html) · [Paired bootstrap](results/stella-060/Stella305-0.6.0-paired-bootstrap.csv)

Open the HTML files locally. Each contains three separate public selection modes. The paired analysis covers the raw mode with and without subsequent Stella calibration. Historical model files remain available for replication. The paper and current profiles use the exhaustive scalar ridge analysis.

## Paired English scoring

OpenPronounce 1.1.0 is a declared dependency of the 0.6.0 project and runtime installer. After installation, run the following from the repository root in the Oollim environment.

```sh
python -m oollim_app.ensemble recording.wav reference.txt
```

The command takes one English audio unit and its UTF-8 reference. It emits JSON with both scores and their unrounded equal mean on the 100-point scale. It reports reliability and reference coverage. Use the same command per sentence to reproduce clip-level scoring. Average matched clips for a recording. The standalone CLI and API continue to score with Oollim alone. No local Stella calibration is embedded.

Select a public profile with `--family aesopocean --selection nested`, or use the raw three-corpus default. Add `--cuda` to accelerate Oollim on a supported GPU. The separate OpenPronounce scorer may need to download its pretrained weights on first use. Its fastdtw dependency may require a native compiler. The comparison used the English scripted scores at OpenPronounce revision d1be23a959205150433f8282983b7251fa62c9ec. The installer uses PyPI 1.1.0.

[OpenPronounce](https://github.com/OpenPronounce/OpenPronounce) is separately distributed under AGPL-3.0-or-later. Its code and pretrained weights are not bundled. Review upstream terms before deployment or redistribution.

## ⚖️ License

Original code and documentation are **source-available** under the [Custom Source-Available License (Non-Production Use Only)](LICENSE.md), copyright 2026 R ROSE. Production use requires a separate license. Third-party model and dataset terms remain separate; the author’s license does not grant rights to those resources.
