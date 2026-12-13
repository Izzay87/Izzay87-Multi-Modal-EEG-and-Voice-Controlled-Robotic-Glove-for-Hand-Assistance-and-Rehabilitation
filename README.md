# Izzay87-Multi-Modal-EEG-and-Voice-Controlled-Robotic-Glove-for-Hand-Assistance-and-Rehabilitation
# Multimodal EEG- and Voice-Controlled Robotic Glove (Stage 1–3 Digital Twin & Arduino Simulation Suite)

**NUST Islamabad — Department of Mathematics | BS Mathematics Final Year Project (Session 2026)**  
**Team:** Taiba Riaz, Talal Ahmad, Muhammad Izhan  
**Supervisory Committee:** Dr. Hayat Ali Shah (Supervisor), Dr. Shams Ul Arifeen (Co-Supervisor)

---

## Overview

This self-contained repository runs the complete **multimodal neuro-rehabilitation glove pipeline** across both:
1. **Python Terminal Dashboards + 3D Articulated Hand Digital Twin** (`terminal_simulations/`),
2. **Wokwi Virtual Circuit & Physical Arduino Uno Firmware** (`arduino_simulations/` and `glove_controller/`), and
3. **Full Dataset Preprocessing & ML/DL Benchmarking Notebooks** (`*.ipynb`).

The controller couples cortical motor-imagery EEG decoding (**4 public EEG corpora**, six physical object grasp postures: *Glass, Spoon, Bottle, Ball, Card, Cube*) via Pure-NumPy Riemannian SPD tangent-space geometry + Filter-Bank CSP + LFTD with denoised offline voice keyword spotting (**Pure-NumPy BatchNorm-folded 2D-CNN**, `<6 ms` inference) inside an **Asymmetric Bayesian Safety Gate** (`Priority-0 Emergency Stop`, `Artifact Veto`, `0` unintended false grasps).

---

## Repository Structure

```text
├── terminal_simulations/
│   ├── 01_eeg_terminal_sim.py             # Stage 1: 4-Corpus EEG decoder + 6-object 3D twin
│   ├── 02_voice_terminal_sim.py           # Stage 2: Voice KWS (CSV.gz + live Windows mic) + 3D twin
│   ├── 03_multimodal_terminal_sim.py      # Stage 3: Full Bayesian EEG+Voice Safety Gate + UART bridge
│   ├── bci_voice_core.py                  # Core DSP, Riemannian SPD+LFTD, SVM, Pure-NumPy CNN & Gate
│   ├── hand_3d_viewer.py                  # 60 FPS vectorized 3D articulated robotic hand viewer
│   ├── extract_preprocessed_voice_csv.py  # Feature extractor for Google Speech Commands audio
│   ├── prepare_custom_voice_audio.py      # Helper to prepare custom voice samples
│   ├── preprocess_nm000233_and_sync.py    # NM000233 grasp preprocessing & sync script
│   ├── train_voice_cnn.py                 # Voice 2D-CNN training & weight export script
│   ├── voice_cnn_weights.npz              # Exported BN-folded Pure-NumPy 2D-CNN weights (0.16 MB)
│   ├── run_stage1_eeg.bat                 # One-click Windows launcher (Stage 1)
│   ├── run_stage2_voice.bat               # One-click Windows launcher (Stage 2)
│   └── run_stage3_multimodal.bat          # One-click Windows launcher (Stage 3)
├── arduino_simulations/
│   ├── 01_eeg_modality_sim/               # Wokwi wiring (diagram.json) + EEG serial sketch (.ino)
│   ├── 02_voice_modality_sim/             # Wokwi wiring (diagram.json) + Voice serial sketch (.ino)
│   └── 03_multimodal_integrated_glove/    # Wokwi wiring + Full Bayesian UART + Pin D2 E-Stop (.ino)
├── glove_controller/
│   └── glove_controller.ino               # Standalone servo test / hardware controller sketch
├── *.ipynb                                # 6 preprocessing & ML/DL evaluation notebooks
├── Preprocessed *.csv.gz                  # Gzip-compressed runtime showcase slices (all < 6 MB)
├── requirements.txt
├── CITATION.cff
└── .gitignore
```

---

## Quick-Start: Python Terminal & 3D Simulations

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch Interactive Simulators (with 3D Hand Window)
From the repository root folder:
```bash
# Stage 1 — Multi-Corpus EEG + 6-Object Grasping Twin
python terminal_simulations/01_eeg_terminal_sim.py

# Stage 2 — Acoustic Keyword Spotting (.csv.gz + Optional Live Mic)
python terminal_simulations/02_voice_terminal_sim.py --mic

# Stage 3 — Integrated Multimodal Asymmetric Bayesian Safety Gate + Arduino Serial Bridge
python terminal_simulations/03_multimodal_terminal_sim.py --auto-serial --mic
```
On Windows, you can also double-click `run_stage1_eeg.bat`, `run_stage2_voice.bat`, or `run_stage3_multimodal.bat` inside `terminal_simulations/`.

### 3. Run Non-Interactive Automated Safety & Decoding Verification
```bash
python terminal_simulations/01_eeg_terminal_sim.py --auto-test 8 --no-3d --ascii
python terminal_simulations/02_voice_terminal_sim.py --auto-test 8 --no-3d --ascii
python terminal_simulations/03_multimodal_terminal_sim.py --auto-test 24 --no-3d --ascii
```

---

## Quick-Start: Arduino & Wokwi Browser Simulations

Each folder inside `arduino_simulations/` contains an Arduino sketch (`.ino`) and a **Wokwi circuit wiring file** (`diagram.json`) with 5 tendon servos (`D3, D5, D6, D9, D10`), a hardware Emergency Stop push-button on **`Pin D2` (`INT0`)**, an FSR load potentiometer on **`A0`**, and a status LED on **`D13`**.

1. Go to **[wokwi.com/projects/new/arduino-uno](https://wokwi.com/projects/new/arduino-uno)**.
2. Paste the `.ino` code (start with `arduino_simulations/03_multimodal_integrated_glove/03_multimodal_integrated_glove.ino`) into the `sketch.ino` tab.
3. Click the **`diagram.json`** tab and replace its contents with the matching `diagram.json`.
4. Click **Start Simulation (▶)** and test via the Serial Monitor (`115200` baud), or connect a physical Arduino Uno via USB using `--auto-serial` in Stage 3.

> **Physical Wiring Safety Note:** Never power five MG996R/SG90 servos from the Arduino `5V` USB pin. Use a dedicated external **5–6 V (`≥ 3 A`) UBEC** for the servo rail with a shared common ground to the microcontroller.

---

## Bundled Runtime Data & Official Dataset Portals

Lightweight gzip-compressed showcase slices (`Preprocessed nm000178 Data set.csv.gz`, `Preprocessed nm000233 Grasp Data set.csv.gz`, `Preprocessed BCI IV 2a Data set.csv.gz`, `Preprocessed BCI IV 2b Data set.csv.gz`, and `Preprocessed Voice Signals Data set.csv.gz`, totaling `17.50 MB` across all 5 files) are bundled so the terminal simulators load and train automatically out of the box without downloading gigabytes of raw recordings.

Full raw datasets are available from their official repositories:
1. **BCI Competition IV 2a & 2b:** [bbci.de/competition/iv/](https://www.bbci.de/competition/iv/)
2. **BNCI Horizon 2020 (`2020-001` / `nm000178` — Gel, Water & Dry Reach-and-Grasp):** [bnci-horizon-2020.eu/database/data-sets](http://bnci-horizon-2020.eu/database/data-sets)
3. **BCI Competition 2020 Track 4 (`nm000233` — Upper-Limb Grasp Imagery):** [nemar.org/data/dataset/nm000233](https://nemar.org/data/dataset/nm000233)
4. **Google Speech Commands Dataset v2:** [tensorflow.org/datasets/catalog/speech_commands](https://www.tensorflow.org/datasets/catalog/speech_commands)
