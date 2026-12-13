# Multimodal EEG + Voice Robotic Glove — Arduino Live Simulation & Hardware Suite

This folder provides a **3-stage progressive Arduino simulation and firmware suite** designed for the **Multimodal EEG- and Voice-Controlled Robotic Glove** FYP (BS Mathematics, NUST).  
Each stage works in **three environments** without modifying code:
1. **Wokwi Browser Simulator** (live animated 5-servo robotic hand + LEDs + interactive buttons/potentiometers — zero hardware required)
2. **Arduino IDE Serial Monitor & Serial Plotter** (connected via USB at **115200 baud**)
3. **Physical Robotic Glove Hardware** (Arduino Uno/Nano or ESP32 driving 5 tendon servos + Hardware Emergency Stop interrupt)

---

## Folder Structure (Progressive Modal Testing -> Integration)

| Stage | Folder | Purpose |
|---|---|---|
| **Stage 1** | `01_eeg_modality_sim/` | **EEG Modality Only**: Real-time 250 Hz `C3, Cz, C4` signal synthesis/ingestion, 2nd-order Butterworth 8–30 Hz bandpass filter, sliding-window RMS & Lateralization Index $\log(\text{Var}(C_4)/\text{Var}(C_3))$, EOG blink guard (`1023`), and Left (`769` Pinch) vs Right (`770` Grasp) decoding. |
| **Stage 2** | `02_voice_modality_sim/` | **Voice Modality Only**: Acoustic Keyword Spotter aligned to `Voice Signals Pre-Processed Data.ipynb` (`up/pinch`, `down`, `left`, `right/grasp`, `grasp/yes`, `release/off/open`, `stop/halt`, `run/go/reset`, plus `_unknown_` / `_silence_` rejection), ambient SNR potentiometer (`A0`), asymmetric notebook thresholds (`VOICE_STOP_THRESHOLD = 0.50`, `VOICE_CONF_THRESHOLD = 0.85`), and non-maskable Pin 2 `INT0` hardware emergency interrupt (`< 50 ms`). |
| **Stage 3** | `03_multimodal_integrated_glove/` | **Integrated Multimodal System**: Unifies EEG (`C3, Cz, C4`) + Voice (`UP`, `DOWN`, `LEFT`, `RIGHT`, `GRASP`/`YES`, `RELEASE`/`OFF`/`OPEN`, `STOP`, `RUN`/`GO`/`RESET`) via Bayesian posterior fusion & asymmetric safety gating (`Joint Concordance`, `Voice High-Conf Override >= 0.85`, `STOP >= 0.50`, `EEG-Only Safety Hold`, `Modality Conflict Hold`, `Unconditional E-Stop`) + 2500 ms host-stream watchdog. |

---

## Quick Start in Wokwi (No Physical Hardware Needed)

1. Go to [wokwi.com](https://wokwi.com) and create a new **Arduino Uno** project.
2. Copy the contents of any stage's `.ino` file into the code editor tab.
3. Click the **`diagram.json`** tab in Wokwi and replace it with the matching `diagram.json` from that stage's folder.
4. Click **Start Simulation** (Green Play button).
   - **Auto Demo** begins immediately (`MODE_AUTO`), cycling through all cortical/voice/fusion test cases so you can watch the 5 servos, LEDs, and Serial Monitor live.
   - Click the on-screen **Pushbuttons** or turn the **Potentiometer** at any time to switch to interactive `MANUAL` control.
   - Type commands in the bottom **Serial Monitor** box (e.g. `LEFT`, `RIGHT`, `BLINK`, `VOICE GRASP`, `STOP`, `RESET`, `AUTO`).

---

## Quick Start in Arduino IDE (Real Hardware / USB Board)

1. Open the desired `.ino` file in **Arduino IDE** (`Tools -> Board -> Arduino Uno` or `Arduino Nano`; for ESP32, install `ESP32Servo` library and select your ESP32 board).
2. Click **Upload**.
3. Open **Tools -> Serial Monitor** and set:
   - **Baud rate:** `115200`
   - **Line ending:** `Newline` (or `Both NL & CR`)
4. To view **live EEG waveforms (`C3, Cz, C4`) and posterior curves**, close Serial Monitor, open **Tools -> Serial Plotter** (`115200 baud`), and type `PLOT` (or send `PLOT` before opening Plotter).

> **CRITICAL HARDWARE POWER WARNING:**  
> Never power 5 physical servo motors (SG90 / MG996R) from the Arduino's `5V` USB pin! Always power the 5 servos from an **external 5V–6V DC power supply (≥ 3A)** and connect the external PSU **GND** to the Arduino **GND** (common ground).

---

## Pin Assignment Reference

| Function | Arduino Uno / Nano | ESP32 (`#ifdef ESP32`) |
|---|---|---|
| Thumb Servo (PWM) | `D3` | `GPIO 13` |
| Index Servo (PWM) | `D5` | `GPIO 12` |
| Middle Servo (PWM) | `D6` | `GPIO 14` |
| Ring Servo (PWM) | `D9` | `GPIO 27` |
| Pinky Servo (PWM) | `D10` | `GPIO 26` |
| Emergency Stop Button (`INT0`) | `D2` (to GND) | `GPIO 4` (to GND) |
| Potentiometer (Gain / Noise / Conf) | `A0` | `GPIO 34` |
| Emergency Alarm LED (Red) | `D13` | `GPIO 2` |
| Stage 1 LEDs (Left / Right) | `D7` / `D8` | `GPIO 18` / `GPIO 19` |
| Stage 2 LEDs (Valid / Reject) | `D12` / `D11` | `GPIO 21` / `GPIO 19` |
| Stage 3 LEDs (Concordant / Hold / Override) | `D12` / `D11` / `A2` | `GPIO 21` / `GPIO 19` / `GPIO 22` |

---

## Serial & Host-PC Streaming Protocol (115200 Baud)

Stage 3 (`03_multimodal_integrated_glove.ino`) is backwards-compatible with single-character commands AND ready for the Python Command Prompt Terminal streamer:

- **Single-byte legacy commands:** `O` (Open), `G` (Power Grasp), `P` (Precision Pinch), `H` / `S` (Emergency Halt), `R` (Reset)
- **Interactive commands:** `AUTO`, `MANUAL`, `PLOT`, `STATUS`, `PING`, `HELP`
- **EEG & Voice simulation commands:** `EEG REST`, `EEG LEFT`, `EEG RIGHT`, `EEG BLINK`, `VOICE UP`, `VOICE DOWN`, `VOICE LEFT`, `VOICE RIGHT`, `VOICE GRASP`, `VOICE RELEASE`, `VOICE OPEN`, `VOICE PINCH`, `VOICE RUN`, `VOICE NONE`, `STOP`, `RESET`
- **Real-time Python / BCI IV 2b Streaming Packets:**
  - `EEG:<c3_uV>,<cz_uV>,<c4_uV>` — streams real BCI IV 2b microvolt samples into the Arduino's on-board 8–30 Hz filter & decoder
  - `VOICE:<CMD>,<CONF>` — streams preprocessed Speech Commands spotter keyword + probability (e.g., `VOICE:RELEASE,0.93`, `VOICE:STOP,0.55`, `VOICE:RUN,0.92`, `VOICE:_UNKNOWN_,0.40`)
  - `FUSE:<p_eeg>,<L|R|0>,<UP|DOWN|LEFT|RIGHT|GRASP|RELEASE|OPEN|PINCH|RUN|STOP|_UNKNOWN_|_SILENCE_|NONE>,<p_voice>` — streams host-computed posteriors straight to the Arduino Bayesian Safety Gate
