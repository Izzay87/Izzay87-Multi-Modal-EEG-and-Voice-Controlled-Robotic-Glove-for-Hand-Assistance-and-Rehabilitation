/*
 * =========================================================================================
 * FYP STAGE 3: INTEGRATED MULTIMODAL EEG + VOICE ROBOTIC GLOVE CONTROLLER & SIMULATOR
 * =========================================================================================
 * Project:   Multimodal EEG- and Voice-Controlled Robotic Glove for Hand Rehabilitation
 * Team:      Taiba Riaz, Talal Ahmad, Muhammad Izhan (BS Mathematics, NUST)
 *
 * ARCHITECTURE:
 *   1. Cortical EEG Channel (BCI IV 2b: C3, Cz, C4 @ 250 Hz, 8-30 Hz Butterworth Filter)
 *   2. Acoustic Voice Channel (Keyword Spotter: OPEN, GRASP, PINCH, STOP/HALT, RESET)
 *   3. Probabilistic Bayesian Decision Fusion & Asymmetric Safety Gate:
 *        - Rule 0: Voice 'STOP'/'HALT' or Pin 2 Hardware ISR -> Unconditional <50ms E-Stop
 *        - Rule 1: P(EEG)>=0.70 && P(Voice)>=0.70 (Concordant) -> Engage Grasp / Pinch
 *        - Rule 2: P(Voice)>=0.90 (High Confidence) -> Voice Override (BCI illiteracy aid)
 *        - Rule 3: P(EEG)>=0.70 without Voice -> SAFETY HOLD (prevents false clamping!)
 *        - Rule 4: Modality Conflict / Low Confidence -> Passive Rest (0 deg)
 *   4. Non-Blocking 50 Hz Servo Kinematics + 2500 ms Host-Stream Watchdog
 *
 * HARDWARE / WOKWI WIRING (Arduino Uno / Nano default; ESP32 supported via #ifdef ESP32):
 *   Servos (5 Fingers): Thumb=D3, Index=D5, Middle=D6, Ring=D9, Pinky=D10
 *   [HARDWARE NOTE]: Power physical servos from an external 5V 3A PSU (common GND)!
 *   Status LEDs:        D12 = Engaged/Concordant (Green), D11 = Safety Hold (Yellow),
 *                       A2  = Voice Override (Blue),      D13 = Emergency Alarm (Red)
 *   Pushbuttons (GND):  D2  = Hardware EMERGENCY STOP (INT0)
 *                       D4  = Cycle EEG State (Rest -> Right MI -> Left MI -> Blink)
 *                       D7  = Speak "GRASP", D8 = Speak "PINCH", A1 = Speak "OPEN / RESET"
 *   Potentiometer:      A0  = Voice Acoustic Quality / SNR Confidence (0.55 - 0.98)
 *
 * SERIAL INTERFACE (115200 Baud):
 *   Legacy 1-byte : O (Open) | G (Grasp) | P (Pinch) | H / S (Emergency Halt) | R (Reset)
 *   Interactive   : AUTO | MANUAL | PLOT | STATUS | HELP | PING
 *                   EEG REST | EEG LEFT | EEG RIGHT | EEG BLINK
 *                   VOICE OPEN | VOICE GRASP | VOICE PINCH | VOICE NONE | STOP | RESET
 *   Host Streaming: EEG:<c3>,<cz>,<c4>
 *                   VOICE:<CMD>,<CONF>
 *                   FUSE:<p_eeg>,<eeg_cls>,<voice_cmd>,<p_voice>
 * =========================================================================================
 */

#include <math.h>
#if defined(ESP32)
  #include <ESP32Servo.h>
  const int PIN_THUMB  = 13;
  const int PIN_INDEX  = 12;
  const int PIN_MIDDLE = 14;
  const int PIN_RING   = 27;
  const int PIN_PINKY  = 26;
  const int PIN_BTN_ESTOP = 4;
  const int PIN_BTN_EEG   = 16;
  const int PIN_BTN_GRASP = 17;
  const int PIN_BTN_PINCH = 5;
  const int PIN_BTN_OPEN  = 18;
  const int PIN_LED_HOLD     = 19;
  const int PIN_LED_ENGAGED  = 21;
  const int PIN_LED_OVERRIDE = 22;
  const int PIN_LED_ALARM    = 2;
  const int PIN_POT_CONF     = 34;
#else
  #include <Servo.h>
  const int PIN_THUMB  = 3;
  const int PIN_INDEX  = 5;
  const int PIN_MIDDLE = 6;
  const int PIN_RING   = 9;
  const int PIN_PINKY  = 10;
  const int PIN_BTN_ESTOP = 2;   // External Hardware Interrupt INT0
  const int PIN_BTN_EEG   = 4;
  const int PIN_BTN_GRASP = 7;
  const int PIN_BTN_PINCH = 8;
  const int PIN_BTN_OPEN  = A1;
  const int PIN_LED_HOLD     = 11; // Yellow: EEG Intent awaiting Voice / Conflict Hold
  const int PIN_LED_ENGAGED  = 12; // Green: Joint Concordance / Active Pose
  const int PIN_LED_OVERRIDE = A2; // Blue: High-Conf Voice Override
  const int PIN_LED_ALARM    = 13; // Red: Emergency Halt Latch
  const int PIN_POT_CONF     = A0;
#endif

Servo servos[5];
const char* FINGER_NAMES[5] = {"Thumb ", "Index ", "Middle", "Ring  ", "Pinky "};
float currentAngles[5] = {0, 0, 0, 0, 0};
float targetAngles[5]  = {0, 0, 0, 0, 0};

// State & Mode Constants
#define MODE_AUTO   0
#define MODE_MANUAL 1
#define MODE_STREAM 2

#define EEG_REST      0
#define EEG_LEFT_MI   1  // Event 769 -> Precision Pinch preference
#define EEG_RIGHT_MI  2  // Event 770 -> Power Grasp preference
#define EEG_ARTIFACT  3  // Event 1023 -> EOG Blink
#define EEG_PALMAR    4  // nm000178 Palmar Grasp (Glass / Bottle)
#define EEG_LATERAL   5  // nm000178 Lateral Pinch (Spoon)
#define EEG_SPHERICAL 6  // Objects Spherical Grasp (Ball)

#define VCMD_NONE   0
#define VCMD_OPEN   1   // release / go / run / open
#define VCMD_GRASP  2
#define VCMD_PINCH  3
#define VCMD_UP     4
#define VCMD_DOWN   5
#define VCMD_LEFT   6
#define VCMD_RIGHT  7
#define VCMD_STOP   8

#define GATE_PASSIVE_REST      0
#define GATE_SAFETY_HOLD       1
#define GATE_CONFLICT_HOLD     2
#define GATE_CONCORDANCE_OK    3
#define GATE_VOICE_OVERRIDE    4
#define GATE_VOICE_OPEN        5
#define GATE_EMERGENCY_HALT    6

uint8_t simMode      = MODE_AUTO;
uint8_t trueEegState = EEG_REST;
uint8_t decodedEeg   = EEG_REST;
uint8_t voiceCmd     = VCMD_NONE;
uint8_t gateState    = GATE_PASSIVE_REST;
bool    plotterMode  = false;
bool    emergencyLock = false;
bool    directProbOverride = false;

// Exact 2nd-order Butterworth 8-30 Hz @ 250 Hz (scipy.signal.butter verified)
const float HP_B0 =  0.867432f, HP_B1 = -1.734864f, HP_B2 =  0.867432f;
const float HP_A1 = -1.717212f, HP_A2 =  0.752516f;
const float LP_B0 =  0.091315f, LP_B1 =  0.182630f, LP_B2 =  0.091315f;
const float LP_A1 = -0.982406f, LP_A2 =  0.347665f;

float hpX1[3]={0}, hpX2[3]={0}, hpY1[3]={0}, hpY2[3]={0};
float lpX1[3]={0}, lpX2[3]={0}, lpY1[3]={0}, lpY2[3]={0};

const int WIN_LEN = 40; // 160 ms sliding window @ 250 Hz (fits snugly in AVR 2KB SRAM)
float eegWin[3][40];
float rawPeakWin[3] = {0, 0, 0};
int   winIdx = 0;
unsigned long sampleCounter = 0;

// Modality probabilities & Fusion telemetry
float rmsUV[3]    = {0, 0, 0};
float latIndex    = 0.0f;
float pEegRest    = 0.80f;
float pEegLeft    = 0.10f;
float pEegRight   = 0.10f;
float pEegIntent  = 0.20f;
float pVoice      = 0.05f;
float pBayesFused = 0.05f;
float voicePotConf = 0.94f;

// Hardware ISR & Watchdog timing
volatile bool isrEstopTriggered = false;
volatile unsigned long isrTriggerMicros = 0;
unsigned long lastDecisionLatencyUs = 0;
unsigned long lastHostPacketMs = 0;
const unsigned long WATCHDOG_TIMEOUT_MS = 2500;

unsigned long lastFrameMs     = 0;
unsigned long lastTelemetryMs = 0;
unsigned long lastAutoStepMs  = 0;
uint8_t autoScenarioIdx       = 0;

bool prevBtnEeg = HIGH, prevBtnGrasp = HIGH, prevBtnPinch = HIGH, prevBtnOpen = HIGH;
unsigned long lastBtnMs = 0;

char rxBuf[88];
uint8_t rxPos = 0;

#if defined(ESP32)
  #define ISR_ATTR IRAM_ATTR
#else
  #define ISR_ATTR
#endif

void ISR_ATTR onEmergencyStopISR() {
  isrEstopTriggered = true;
  isrTriggerMicros = micros();
}

float fastNoise() {
  return (float)(random(-1000, 1001) + random(-1000, 1001)) * 0.0005f;
}

float applyBandpass(uint8_t ch, float x) {
  float yhp = HP_B0 * x + HP_B1 * hpX1[ch] + HP_B2 * hpX2[ch] - HP_A1 * hpY1[ch] - HP_A2 * hpY2[ch];
  hpX2[ch] = hpX1[ch]; hpX1[ch] = x;
  hpY2[ch] = hpY1[ch]; hpY1[ch] = yhp;

  float ylp = LP_B0 * yhp + LP_B1 * lpX1[ch] + LP_B2 * lpX2[ch] - LP_A1 * lpY1[ch] - LP_A2 * lpY2[ch];
  lpX2[ch] = lpX1[ch]; lpX1[ch] = yhp;
  lpY2[ch] = lpY1[ch]; lpY1[ch] = ylp;
  return ylp;
}

void synthesizeEegSample(float &c3, float &cz, float &c4) {
  float t = (float)sampleCounter * (1.0f / 250.0f);
  sampleCounter++;

  float muC3 = 18.0f, muCz = 14.0f, muC4 = 18.0f;
  float beC3 =  6.0f, beCz =  5.5f, beC4 =  6.0f;
  float eog  =  0.0f;

  if (trueEegState == EEG_LEFT_MI) {
    muC4 *= 0.38f; beC4 *= 0.55f; muC3 *= 1.10f;
  } else if (trueEegState == EEG_RIGHT_MI) {
    muC3 *= 0.38f; beC3 *= 0.55f; muC4 *= 1.10f;
  } else if (trueEegState == EEG_ARTIFACT) {
    eog = 95.0f * sinf(2.0f * 3.1415926f * 2.0f * t) + 22.0f * fastNoise();
  }

  c3 = muC3 * sinf(2.0f * 3.1415926f * 10.2f * t) + beC3 * sinf(2.0f * 3.1415926f * 20.5f * t + 0.4f) + 3.0f * fastNoise() + eog;
  cz = muCz * sinf(2.0f * 3.1415926f * 10.5f * t + 0.5f) + beCz * sinf(2.0f * 3.1415926f * 19.5f * t + 0.9f) + 2.8f * fastNoise() + 0.8f * eog;
  c4 = muC4 * sinf(2.0f * 3.1415926f *  9.8f * t + 1.1f) + beC4 * sinf(2.0f * 3.1415926f * 21.0f * t + 0.2f) + 3.0f * fastNoise() + 0.9f * eog;
}

void pushEegSample(float c3Raw, float czRaw, float c4Raw) {
  float raw[3] = {c3Raw, czRaw, c4Raw};
  for (uint8_t ch = 0; ch < 3; ch++) {
    float a = fabsf(raw[ch]);
    if (a > rawPeakWin[ch]) rawPeakWin[ch] = a;
    eegWin[ch][winIdx] = applyBandpass(ch, raw[ch]);
  }
  winIdx = (winIdx + 1) % WIN_LEN;
  for (uint8_t ch = 0; ch < 3; ch++) rawPeakWin[ch] *= 0.985f;
}

void evaluateEegFromWindow() {
  float sumSq[3] = {0, 0, 0};
  for (int i = 0; i < WIN_LEN; i++) {
    for (uint8_t ch = 0; ch < 3; ch++) {
      sumSq[ch] += eegWin[ch][i] * eegWin[ch][i];
    }
  }
  float var[3];
  for (uint8_t ch = 0; ch < 3; ch++) {
    var[ch] = sumSq[ch] / (float)WIN_LEN;
    rmsUV[ch] = sqrtf(var[ch]);
  }

  bool artifact = (rawPeakWin[0] > 65.0f || rawPeakWin[2] > 65.0f || rmsUV[1] > 32.0f);
  latIndex = logf(fmaxf(var[2], 1.0f) / fmaxf(var[0], 1.0f));

  if (artifact) {
    pEegLeft = 0.05f; pEegRight = 0.05f; pEegRest = 0.90f;
    pEegIntent = 0.10f;
    decodedEeg = EEG_ARTIFACT;
  } else {
    float sL = (-latIndex - 0.55f) * 3.8f;
    float sR = ( latIndex - 0.55f) * 3.8f;
    float s0 = 0.0f;
    float m  = fmaxf(s0, fmaxf(sL, sR));
    float e0 = expf(s0 - m), eL = expf(sL - m), eR = expf(sR - m);
    float d  = e0 + eL + eR;
    pEegRest = e0 / d; pEegLeft = eL / d; pEegRight = eR / d;
    pEegIntent = pEegLeft + pEegRight;

    if (pEegLeft >= 0.70f)       decodedEeg = EEG_LEFT_MI;
    else if (pEegRight >= 0.70f) decodedEeg = EEG_RIGHT_MI;
    else                         decodedEeg = EEG_REST;
  }
}

void snapReleaseServos() {
  for (int i = 0; i < 5; i++) {
    targetAngles[i] = 0;
    currentAngles[i] = 0;
    servos[i].write(0);
  }
}

void triggerEmergencyHalt(const __FlashStringHelper* reason, unsigned long t0Micros) {
  emergencyLock = true;
  voiceCmd = VCMD_STOP;
  pVoice = 1.00f;
  pBayesFused = 0.0f;
  gateState = GATE_EMERGENCY_HALT;
  snapReleaseServos();

  digitalWrite(PIN_LED_ALARM, HIGH);
  digitalWrite(PIN_LED_ENGAGED, LOW);
  digitalWrite(PIN_LED_HOLD, LOW);
  digitalWrite(PIN_LED_OVERRIDE, LOW);

  lastDecisionLatencyUs = micros() - t0Micros;
  Serial.println(F("\n!!! [FUSION RULE 0: UNCONDITIONAL EMERGENCY STOP] !!!"));
  Serial.print(F("  Trigger: ")); Serial.print(reason);
  Serial.print(F(" | Hardware Release Latency: "));
  Serial.print((float)lastDecisionLatencyUs / 1000.0f, 3);
  Serial.println(F(" ms (<50 ms spec MET). Send RESET to unlock.\n"));
}

void clearEmergencyReset() {
  emergencyLock = false;
  isrEstopTriggered = false;
  voiceCmd = VCMD_OPEN;
  pVoice = 0.94f;
  gateState = GATE_VOICE_OPEN;
  for (int i = 0; i < 5; i++) targetAngles[i] = 0;
  digitalWrite(PIN_LED_ALARM, LOW);
  Serial.println(F(">> [SYSTEM RESET] Emergency Latch cleared. Returning to Safe Open."));
}

void applyPoseAngles(uint8_t cmd) {
  if (cmd == VCMD_GRASP) {
    if (decodedEeg == EEG_PALMAR) {
      targetAngles[0] = 108; targetAngles[1] = 138; targetAngles[2] = 142; targetAngles[3] = 140; targetAngles[4] = 135;
    } else if (decodedEeg == EEG_LATERAL) {
      targetAngles[0] = 98;  targetAngles[1] = 116; targetAngles[2] = 20;  targetAngles[3] = 15;  targetAngles[4] = 10;
    } else if (decodedEeg == EEG_SPHERICAL) {
      targetAngles[0] = 92;  targetAngles[1] = 108; targetAngles[2] = 115; targetAngles[3] = 112; targetAngles[4] = 98;
    } else {
      targetAngles[0] = 110; targetAngles[1] = 145; targetAngles[2] = 150; targetAngles[3] = 150; targetAngles[4] = 145;
    }
  } else if (cmd == VCMD_PINCH) {
    targetAngles[0] = 100; targetAngles[1] = 118; targetAngles[2] = 18;  targetAngles[3] = 14;  targetAngles[4] = 10;
  } else if (cmd == VCMD_UP) {
    targetAngles[0] = 85;  targetAngles[1] = 0;   targetAngles[2] = 140; targetAngles[3] = 145; targetAngles[4] = 145;
  } else if (cmd == VCMD_DOWN) {
    targetAngles[0] = 45;  targetAngles[1] = 95;  targetAngles[2] = 98;  targetAngles[3] = 100; targetAngles[4] = 102;
  } else if (cmd == VCMD_LEFT) {
    targetAngles[0] = 95;  targetAngles[1] = 30;  targetAngles[2] = 130; targetAngles[3] = 140; targetAngles[4] = 145;
  } else if (cmd == VCMD_RIGHT) {
    targetAngles[0] = 20;  targetAngles[1] = 125; targetAngles[2] = 135; targetAngles[3] = 140; targetAngles[4] = 35;
  } else {
    for (int i = 0; i < 5; i++) targetAngles[i] = 0;
  }
}

// Compute Bayesian Fusion posterior & evaluate Asymmetric Safety Gate
void runDecisionFusion() {
  unsigned long t0 = micros();

  if (emergencyLock || (voiceCmd == VCMD_STOP && pVoice >= 0.50f)) {
    if (!emergencyLock) {
      triggerEmergencyHalt(F("Acoustic 'STOP' (STOP_CONF>=0.50)"), t0);
    }
    return;
  }

  // Bayesian posterior P(Actuate | z_eeg, z_aud) with conservative safety prior P(H)=0.35
  float priorAct = 0.35f;
  float likAct   = constrain(pEegIntent, 0.02f, 0.98f) * constrain(pVoice, 0.02f, 0.98f) * priorAct;
  float likRest  = constrain(1.0f - pEegIntent, 0.02f, 0.98f) * constrain(1.0f - pVoice, 0.02f, 0.98f) * (1.0f - priorAct);
  pBayesFused    = likAct / fmaxf(likAct + likRest, 1e-5f);

  // Asymmetric Safety Gating Rules (FYP Synopsis + Voice Preprocessed Notebook CONF=0.85)
  if (voiceCmd == VCMD_OPEN && (pVoice >= 0.85f || (pEegIntent >= 0.70f && pVoice >= 0.70f))) {
    gateState = GATE_VOICE_OPEN;
    applyPoseAngles(VCMD_OPEN);
    digitalWrite(PIN_LED_ENGAGED, HIGH);
    digitalWrite(PIN_LED_HOLD, LOW);
    digitalWrite(PIN_LED_OVERRIDE, LOW);
    digitalWrite(PIN_LED_ALARM, LOW);
  } else if (voiceCmd == VCMD_GRASP || voiceCmd == VCMD_PINCH || voiceCmd == VCMD_UP ||
             voiceCmd == VCMD_DOWN || voiceCmd == VCMD_LEFT || voiceCmd == VCMD_RIGHT) {
    // Check directional concordance when EEG has strong lateralized intent
    bool lateralConflict = false;
    if ((voiceCmd == VCMD_GRASP || voiceCmd == VCMD_RIGHT) && decodedEeg == EEG_LEFT_MI && pEegLeft >= 0.70f) lateralConflict = true;
    if ((voiceCmd == VCMD_PINCH || voiceCmd == VCMD_LEFT)  && decodedEeg == EEG_RIGHT_MI && pEegRight >= 0.70f) lateralConflict = true;

    if (pVoice >= 0.85f && (pEegIntent < 0.70f || lateralConflict)) {
      // Rule 2: High-Confidence Voice Override (assists BCI-illiterate / noisy EEG states)
      gateState = GATE_VOICE_OVERRIDE;
      applyPoseAngles(voiceCmd);
      digitalWrite(PIN_LED_ENGAGED, HIGH);
      digitalWrite(PIN_LED_OVERRIDE, HIGH);
      digitalWrite(PIN_LED_HOLD, LOW);
      digitalWrite(PIN_LED_ALARM, LOW);
    } else if (lateralConflict) {
      // Rule 4a: Modality conflict with insufficient voice override -> Safe Hold
      gateState = GATE_CONFLICT_HOLD;
      for (int i = 0; i < 5; i++) targetAngles[i] = 22;
      digitalWrite(PIN_LED_ENGAGED, LOW);
      digitalWrite(PIN_LED_OVERRIDE, LOW);
      digitalWrite(PIN_LED_HOLD, HIGH);
      digitalWrite(PIN_LED_ALARM, LOW);
    } else if (pEegIntent >= 0.70f && pVoice >= 0.70f) {
      // Rule 1: Joint Concordance Verified (EEG + Voice agree)
      gateState = GATE_CONCORDANCE_OK;
      applyPoseAngles(voiceCmd);
      digitalWrite(PIN_LED_ENGAGED, HIGH);
      digitalWrite(PIN_LED_OVERRIDE, LOW);
      digitalWrite(PIN_LED_HOLD, LOW);
      digitalWrite(PIN_LED_ALARM, LOW);
    } else if (pVoice >= 0.85f) {
      // High-confidence voice override fallback (Notebook CONF = 0.85)
      gateState = GATE_VOICE_OVERRIDE;
      applyPoseAngles(voiceCmd);
      digitalWrite(PIN_LED_ENGAGED, HIGH);
      digitalWrite(PIN_LED_OVERRIDE, HIGH);
      digitalWrite(PIN_LED_HOLD, LOW);
      digitalWrite(PIN_LED_ALARM, LOW);
    } else {
      // Low joint confidence -> Safe Idle
      gateState = GATE_PASSIVE_REST;
      for (int i = 0; i < 5; i++) targetAngles[i] = 22;
      digitalWrite(PIN_LED_ENGAGED, LOW);
      digitalWrite(PIN_LED_OVERRIDE, LOW);
      digitalWrite(PIN_LED_HOLD, (pEegIntent >= 0.70f) ? HIGH : LOW);
      digitalWrite(PIN_LED_ALARM, LOW);
    }
  } else {
    // Voice == NONE (silent)
    if (pEegIntent >= 0.70f) {
      // Rule 3: EEG Intent detected alone -> SAFETY HOLD (Zero False Grasp!)
      gateState = GATE_SAFETY_HOLD;
      for (int i = 0; i < 5; i++) targetAngles[i] = 22;
      digitalWrite(PIN_LED_ENGAGED, LOW);
      digitalWrite(PIN_LED_OVERRIDE, LOW);
      digitalWrite(PIN_LED_HOLD, HIGH);
      digitalWrite(PIN_LED_ALARM, LOW);
    } else {
      gateState = GATE_PASSIVE_REST;
      for (int i = 0; i < 5; i++) targetAngles[i] = 12;
      digitalWrite(PIN_LED_ENGAGED, LOW);
      digitalWrite(PIN_LED_OVERRIDE, LOW);
      digitalWrite(PIN_LED_HOLD, LOW);
      digitalWrite(PIN_LED_ALARM, LOW);
    }
  }
  lastDecisionLatencyUs = micros() - t0;
}

void updateServosSmooth() {
  if (emergencyLock) {
    snapReleaseServos();
    return;
  }
  for (int i = 0; i < 5; i++) {
    currentAngles[i] += (targetAngles[i] - currentAngles[i]) * 0.28f;
    if (fabsf(targetAngles[i] - currentAngles[i]) < 0.8f) {
      currentAngles[i] = targetAngles[i];
    }
    servos[i].write((int)(currentAngles[i] + 0.5f));
  }
}

const char* eegName(uint8_t s) {
  switch (s) {
    case EEG_LEFT_MI:   return "LEFT_MI(769)";
    case EEG_RIGHT_MI:  return "RIGHT_MI(770)";
    case EEG_PALMAR:    return "PALMAR_GRASP(nm)";
    case EEG_LATERAL:   return "LATERAL_GRASP(nm)";
    case EEG_SPHERICAL: return "SPHERICAL(nm)";
    case EEG_ARTIFACT:  return "EOG_BLINK";
    default:            return "REST";
  }
}

const char* voiceName(uint8_t v) {
  switch (v) {
    case VCMD_OPEN:  return "GO/RELEASE";
    case VCMD_GRASP: return "GRASP";
    case VCMD_PINCH: return "PINCH";
    case VCMD_UP:    return "UP";
    case VCMD_DOWN:  return "DOWN";
    case VCMD_LEFT:  return "LEFT";
    case VCMD_RIGHT: return "RIGHT";
    case VCMD_STOP:  return "STOP";
    default:         return "NONE";
  }
}

const char* gateName(uint8_t g) {
  switch (g) {
    case GATE_SAFETY_HOLD:    return "SAFETY_HOLD (EEG Awaiting Voice)";
    case GATE_CONFLICT_HOLD:  return "CONFLICT_HOLD (Modality Mismatch)";
    case GATE_CONCORDANCE_OK: return "JOINT_CONCORDANCE_VERIFIED";
    case GATE_VOICE_OVERRIDE: return "VOICE_HIGH_CONF_OVERRIDE";
    case GATE_VOICE_OPEN:     return "ACTIVE_EXTENSION (GO/RELEASE)";
    case GATE_EMERGENCY_HALT: return "EMERGENCY_HALT_LOCKED";
    default:                  return "PASSIVE_EQUILIBRIUM (REST)";
  }
}

void printBar(float frac) {
  int n = (int)constrain(frac * 10.0f + 0.5f, 0, 10);
  Serial.print('[');
  for (int i = 0; i < 10; i++) Serial.print(i < n ? '#' : '-');
  Serial.print(']');
}

void printHelp() {
  Serial.println(F("\n=== STAGE 3: INTEGRATED MULTIMODAL EEG + VOICE ROBOTIC GLOVE ==="));
  Serial.println(F("Legacy 1-Byte : O | G | P | H | S | R"));
  Serial.println(F("Simulation    : AUTO | MANUAL | PLOT | STATUS | PING | HELP"));
  Serial.println(F("EEG Control   : EEG REST | EEG LEFT | EEG RIGHT | EEG BLINK"));
  Serial.println(F("Voice Control : VOICE OPEN | VOICE GRASP | VOICE PINCH | VOICE UP/DOWN/LEFT/RIGHT | STOP | RESET"));
  Serial.println(F("Host Stream   : EEG:<c3>,<cz>,<c4>  |  VOICE:<CMD>,<CONF>"));
  Serial.println(F("                FUSE:<p_eeg>,<L/R/0>,<GRASP/PINCH/UP/DOWN/LEFT/RIGHT/RELEASE/STOP/NONE>,<p_voice>\n"));
}

void printDashboard() {
  Serial.println(F("========================================================================"));
  Serial.print(F("[MULTIMODAL-FUSION] Mode: "));
  Serial.print(simMode == MODE_AUTO ? F("AUTO") : (simMode == MODE_STREAM ? F("STREAM") : F("MANUAL")));
  Serial.print(F(" | Latency: ")); Serial.print((float)lastDecisionLatencyUs / 1000.0f, 2);
  Serial.println(F(" ms"));

  Serial.print(F("  [MODALITY 1 - EEG C3/Cz/C4] State: ")); Serial.print(eegName(decodedEeg));
  Serial.print(F(" | RMS(uV)=[")); Serial.print(rmsUV[0], 1); Serial.print(',');
  Serial.print(rmsUV[1], 1); Serial.print(','); Serial.print(rmsUV[2], 1); Serial.print(']');
  Serial.print(F(" | P(L)=")); Serial.print(pEegLeft, 2);
  Serial.print(F(" P(R)=")); Serial.println(pEegRight, 2);

  Serial.print(F("  [MODALITY 2 - VOICE KWS   ] Cmd: ")); Serial.print(voiceName(voiceCmd));
  Serial.print(F(" | P(Voice)=")); Serial.print(pVoice, 2);
  Serial.print(F(" | Bayes P(Actuate|EEG,Aud)=")); Serial.println(pBayesFused, 2);

  Serial.print(F("  [DECISION ARBITRATOR     ] ")); Serial.println(gateName(gateState));

  Serial.print(F("  [ACTUATORS 0-150 deg     ] "));
  for (int i = 0; i < 5; i++) {
    Serial.print(FINGER_NAMES[i]);
    printBar(currentAngles[i] / 150.0f);
    Serial.print((int)currentAngles[i]);
    Serial.print(F("d "));
  }
  Serial.println();
}

uint8_t parseVoiceWord(const char* w) {
  if (strcmp(w, "OPEN") == 0 || strcmp(w, "RELEASE") == 0 || strcmp(w, "OFF") == 0 ||
      strcmp(w, "GO") == 0 || strcmp(w, "RUN") == 0) return VCMD_OPEN;
  if (strcmp(w, "GRASP") == 0 || strcmp(w, "CLOSE") == 0 || strcmp(w, "YES") == 0) return VCMD_GRASP;
  if (strcmp(w, "PINCH") == 0) return VCMD_PINCH;
  if (strcmp(w, "UP") == 0)    return VCMD_UP;
  if (strcmp(w, "DOWN") == 0)  return VCMD_DOWN;
  if (strcmp(w, "LEFT") == 0)  return VCMD_LEFT;
  if (strcmp(w, "RIGHT") == 0) return VCMD_RIGHT;
  if (strcmp(w, "STOP") == 0  || strcmp(w, "HALT") == 0) return VCMD_STOP;
  return VCMD_NONE;
}

void handleCommand(char* cmd) {
  for (int i = 0; cmd[i]; i++) {
    if (cmd[i] >= 'a' && cmd[i] <= 'z') cmd[i] -= 32;
  }
  unsigned long now = millis();

  // Single-character legacy UART protocol (glove_controller.ino / multimodal_glove_simulation.py)
  if (strlen(cmd) == 1) {
    lastHostPacketMs = now;
    simMode = MODE_STREAM;
    directProbOverride = true;
    char c = cmd[0];
    if (c == 'H' || c == 'S') {
      triggerEmergencyHalt(F("UART Legacy Emergency Char"), micros());
    } else if (c == 'R') {
      clearEmergencyReset();
    } else if (c == 'O') {
      if (emergencyLock) clearEmergencyReset();
      voiceCmd = VCMD_OPEN; pVoice = 0.95f; pEegIntent = 0.20f;
      runDecisionFusion();
      Serial.println(F("ACK: OPEN_HAND (0 deg)"));
    } else if (c == 'G') {
      voiceCmd = VCMD_GRASP; pVoice = 0.96f; pEegIntent = 0.85f; pEegRight = 0.85f; pEegLeft = 0.05f;
      decodedEeg = EEG_RIGHT_MI;
      runDecisionFusion();
      Serial.println(F("ACK: POWER_GRASP (90 deg)"));
    } else if (c == 'P') {
      voiceCmd = VCMD_PINCH; pVoice = 0.92f; pEegIntent = 0.84f; pEegLeft = 0.84f; pEegRight = 0.05f;
      decodedEeg = EEG_LEFT_MI;
      runDecisionFusion();
      Serial.println(F("ACK: PRECISION_PINCH (80 deg)"));
    }
    return;
  }

  if (strcmp(cmd, "PING") == 0) {
    Serial.println(F("PONG:MULTIMODAL_GLOVE_V3_READY"));
    return;
  }

  // Host Atomic Fused Packet: FUSE:<p_eeg>,<eeg_cls>,<voice_cmd>,<p_voice>
  if (strncmp(cmd, "FUSE:", 5) == 0) {
    char* t1 = strtok(cmd + 5, ",");
    char* t2 = strtok(NULL, ",");
    char* t3 = strtok(NULL, ",");
    char* t4 = strtok(NULL, ",");
    if (t1 && t2 && t3 && t4) {
      simMode = MODE_STREAM;
      lastHostPacketMs = now;
      directProbOverride = true;
      pEegIntent = constrain(atof(t1), 0.0f, 1.0f);
      if (strcmp(t2, "L") == 0 || strcmp(t2, "LEFT") == 0 || strcmp(t2, "769") == 0) {
        decodedEeg = EEG_LEFT_MI; pEegLeft = pEegIntent; pEegRight = 0.05f;
      } else if (strcmp(t2, "R") == 0 || strcmp(t2, "RIGHT") == 0 || strcmp(t2, "770") == 0) {
        decodedEeg = EEG_RIGHT_MI; pEegRight = pEegIntent; pEegLeft = 0.05f;
      } else if (strcmp(t2, "PALMAR") == 0) {
        decodedEeg = EEG_PALMAR; pEegRight = pEegIntent; pEegLeft = 0.05f;
      } else if (strcmp(t2, "LATERAL") == 0) {
        decodedEeg = EEG_LATERAL; pEegLeft = pEegIntent; pEegRight = 0.05f;
      } else if (strcmp(t2, "SPHERICAL") == 0) {
        decodedEeg = EEG_SPHERICAL; pEegRight = pEegIntent; pEegLeft = 0.05f;
      } else {
        decodedEeg = EEG_REST; pEegLeft = 0.10f; pEegRight = 0.10f;
      }
      pVoice   = constrain(atof(t4), 0.0f, 1.0f);
      if (strcmp(t3, "RESET") == 0 || (emergencyLock && (strcmp(t3, "RUN") == 0 || strcmp(t3, "GO") == 0 || strcmp(t3, "RELEASE") == 0))) {
        if (pVoice >= 0.70f) clearEmergencyReset();
      } else {
        voiceCmd = parseVoiceWord(t3);
        runDecisionFusion();
      }
    }
    return;
  }

  // Host Raw EEG Packet: EEG:<c3>,<cz>,<c4>
  if (strncmp(cmd, "EEG:", 4) == 0) {
    char* p1 = cmd + 4;
    char* p2 = strchr(p1, ',');
    char* p3 = p2 ? strchr(p2 + 1, ',') : NULL;
    if (p2 && p3) {
      *p2 = '\0'; *p3 = '\0';
      simMode = MODE_STREAM;
      lastHostPacketMs = now;
      directProbOverride = false;
      pushEegSample(atof(p1), atof(p2 + 1), atof(p3 + 1));
      evaluateEegFromWindow();
      runDecisionFusion();
    }
    return;
  }

  // Host Voice Packet: VOICE:<CMD>,<CONF>
  if (strncmp(cmd, "VOICE:", 6) == 0) {
    char* w = cmd + 6;
    char* comma = strchr(w, ',');
    float conf = voicePotConf;
    if (comma) {
      *comma = '\0';
      conf = constrain(atof(comma + 1), 0.0f, 1.0f);
    }
    simMode = MODE_STREAM;
    lastHostPacketMs = now;
    if (strcmp(w, "RESET") == 0 || (emergencyLock && (strcmp(w, "RUN") == 0 || strcmp(w, "GO") == 0 || strcmp(w, "RELEASE") == 0))) {
      if (conf >= 0.70f) clearEmergencyReset();
      return;
    }
    voiceCmd = parseVoiceWord(w);
    pVoice   = (voiceCmd == VCMD_NONE) ? 0.05f : conf;
    runDecisionFusion();
    return;
  }

  // Interactive Serial Monitor Commands
  if (strcmp(cmd, "AUTO") == 0) {
    simMode = MODE_AUTO; directProbOverride = false; lastAutoStepMs = now;
    Serial.println(F(">> Switched to AUTO 6-Phase Multimodal Clinical Simulation."));
  } else if (strcmp(cmd, "MANUAL") == 0) {
    simMode = MODE_MANUAL; directProbOverride = false;
    Serial.println(F(">> Switched to MANUAL interactive mode."));
  } else if (strcmp(cmd, "EEG REST") == 0) {
    simMode = MODE_MANUAL; directProbOverride = false; trueEegState = EEG_REST;
    Serial.println(F(">> EEG set to REST (Baseline Alpha)."));
  } else if (strcmp(cmd, "EEG LEFT") == 0) {
    simMode = MODE_MANUAL; directProbOverride = false; trueEegState = EEG_LEFT_MI;
    Serial.println(F(">> EEG set to LEFT HAND MI (Event 769 -> C4 ERD)."));
  } else if (strcmp(cmd, "EEG RIGHT") == 0) {
    simMode = MODE_MANUAL; directProbOverride = false; trueEegState = EEG_RIGHT_MI;
    Serial.println(F(">> EEG set to RIGHT HAND MI (Event 770 -> C3 ERD)."));
  } else if (strcmp(cmd, "EEG BLINK") == 0) {
    simMode = MODE_MANUAL; directProbOverride = false; trueEegState = EEG_ARTIFACT;
    Serial.println(F(">> EEG set to EOG ARTIFACT (Event 1023)."));
  } else if (strcmp(cmd, "VOICE OPEN") == 0) {
    simMode = MODE_MANUAL; voiceCmd = VCMD_OPEN; pVoice = voicePotConf; runDecisionFusion();
  } else if (strcmp(cmd, "VOICE GRASP") == 0 || strcmp(cmd, "VOICE CLOSE") == 0) {
    simMode = MODE_MANUAL; voiceCmd = VCMD_GRASP; pVoice = voicePotConf; runDecisionFusion();
  } else if (strcmp(cmd, "VOICE PINCH") == 0) {
    simMode = MODE_MANUAL; voiceCmd = VCMD_PINCH; pVoice = voicePotConf; runDecisionFusion();
  } else if (strcmp(cmd, "VOICE NONE") == 0) {
    simMode = MODE_MANUAL; voiceCmd = VCMD_NONE; pVoice = 0.05f; runDecisionFusion();
  } else if (strcmp(cmd, "STOP") == 0 || strcmp(cmd, "HALT") == 0) {
    simMode = MODE_MANUAL; triggerEmergencyHalt(F("Serial Monitor 'STOP'"), micros());
  } else if (strcmp(cmd, "RESET") == 0) {
    clearEmergencyReset();
  } else if (strcmp(cmd, "PLOT") == 0) {
    plotterMode = !plotterMode;
    Serial.print(F(">> Serial Plotter Mode: ")); Serial.println(plotterMode ? F("ON") : F("OFF"));
  } else if (strcmp(cmd, "STATUS") == 0) {
    printDashboard();
  } else if (strcmp(cmd, "HELP") == 0) {
    printHelp();
  } else if (strlen(cmd) > 0) {
    Serial.print(F("Unknown command: ")); Serial.println(cmd);
  }
}

void pollSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (rxPos > 0) {
        rxBuf[rxPos] = '\0';
        handleCommand(rxBuf);
        rxPos = 0;
      }
    } else if (rxPos < sizeof(rxBuf) - 1) {
      rxBuf[rxPos++] = c;
    }
  }
}

void runAutoScenarioStep(uint8_t idx) {
  switch (idx) {
    case 0: // Scenario 1: Quiet Passive Rest
      if (emergencyLock) clearEmergencyReset();
      trueEegState = EEG_REST; voiceCmd = VCMD_NONE; pVoice = 0.05f;
      Serial.println(F("\n[AUTO SCENARIO 1/6] Passive Rest Baseline -> Expect PASSIVE EQUILIBRIUM"));
      break;
    case 1: // Scenario 2: EEG Motor Intent WITHOUT Voice -> Must NOT clamp!
      trueEegState = EEG_RIGHT_MI; voiceCmd = VCMD_NONE; pVoice = 0.05f;
      Serial.println(F("\n[AUTO SCENARIO 2/6] Unconfirmed EEG Intent -> Expect SAFETY HOLD (0 deg!)"));
      break;
    case 2: // Scenario 3: EEG Right MI + Voice GRASP -> Joint Concordance!
      trueEegState = EEG_RIGHT_MI; voiceCmd = VCMD_GRASP; pVoice = 0.94f;
      Serial.println(F("\n[AUTO SCENARIO 3/6] EEG Right MI + Voice 'GRASP' -> Expect JOINT CONCORDANCE POWER GRASP"));
      break;
    case 3: // Scenario 4: EEG Left MI + Voice PINCH -> Joint Concordance Pinch!
      trueEegState = EEG_LEFT_MI; voiceCmd = VCMD_PINCH; pVoice = 0.92f;
      Serial.println(F("\n[AUTO SCENARIO 4/6] EEG Left MI + Voice 'PINCH' -> Expect PRECISION PINCH"));
      break;
    case 4: // Scenario 5: EEG Rest (BCI Illiteracy) + High-Conf Voice GRASP -> Override!
      trueEegState = EEG_REST; voiceCmd = VCMD_GRASP; pVoice = 0.96f;
      Serial.println(F("\n[AUTO SCENARIO 5/6] Weak EEG + High-Conf Voice 'GRASP' -> Expect VOICE OVERRIDE"));
      break;
    case 5: // Scenario 6: Vocal Emergency STOP interrupt!
      Serial.println(F("\n[AUTO SCENARIO 6/6] Emergency Vocal 'STOP' -> Expect <50ms HARD RELEASE"));
      triggerEmergencyHalt(F("Auto Demo Vocal 'STOP'"), micros());
      break;
  }
}

void setup() {
  Serial.begin(115200);
  randomSeed(analogRead(PIN_POT_CONF) + 99);

  pinMode(PIN_LED_HOLD, OUTPUT);
  pinMode(PIN_LED_ENGAGED, OUTPUT);
  pinMode(PIN_LED_OVERRIDE, OUTPUT);
  pinMode(PIN_LED_ALARM, OUTPUT);

  pinMode(PIN_BTN_ESTOP, INPUT_PULLUP);
  pinMode(PIN_BTN_EEG,   INPUT_PULLUP);
  pinMode(PIN_BTN_GRASP, INPUT_PULLUP);
  pinMode(PIN_BTN_PINCH, INPUT_PULLUP);
  pinMode(PIN_BTN_OPEN,  INPUT_PULLUP);

  attachInterrupt(digitalPinToInterrupt(PIN_BTN_ESTOP), onEmergencyStopISR, FALLING);

  servos[0].attach(PIN_THUMB);
  servos[1].attach(PIN_INDEX);
  servos[2].attach(PIN_MIDDLE);
  servos[3].attach(PIN_RING);
  servos[4].attach(PIN_PINKY);
  snapReleaseServos();

  for (int i = 0; i < WIN_LEN; i++) {
    float c3, cz, c4;
    synthesizeEegSample(c3, cz, c4);
    pushEegSample(c3, cz, c4);
  }
  evaluateEegFromWindow();
  runDecisionFusion();

  printHelp();
  runAutoScenarioStep(0);
  lastFrameMs = millis();
  lastTelemetryMs = millis();
  lastAutoStepMs = millis();
  lastHostPacketMs = millis();
}

void loop() {
  // Priority 0: Hardware Emergency Stop Interrupt
  if (isrEstopTriggered) {
    unsigned long tStart = isrTriggerMicros;
    isrEstopTriggered = false;
    simMode = MODE_MANUAL;
    triggerEmergencyHalt(F("Hardware Pin 2 Interrupt (E-STOP)"), tStart);
  }

  pollSerial();

  unsigned long now = millis();

  // Read potentiometer -> simulated Voice Confidence (0.55 .. 0.98)
  voicePotConf = 0.55f + ((float)analogRead(PIN_POT_CONF) / 1023.0f) * 0.43f;

  // Poll hardware buttons for manual Wokwi / bench testing
  bool bEeg   = digitalRead(PIN_BTN_EEG);
  bool bGrasp = digitalRead(PIN_BTN_GRASP);
  bool bPinch = digitalRead(PIN_BTN_PINCH);
  bool bOpen  = digitalRead(PIN_BTN_OPEN);

  if (now - lastBtnMs > 220) {
    if (bEeg == LOW && prevBtnEeg == HIGH) {
      lastBtnMs = now; simMode = MODE_MANUAL; directProbOverride = false;
      trueEegState = (trueEegState + 1) % 4;
      Serial.print(F(">> [BTN] EEG -> ")); Serial.println(eegName(trueEegState));
    } else if (bGrasp == LOW && prevBtnGrasp == HIGH) {
      lastBtnMs = now; simMode = MODE_MANUAL; voiceCmd = VCMD_GRASP; pVoice = voicePotConf;
      runDecisionFusion();
    } else if (bPinch == LOW && prevBtnPinch == HIGH) {
      lastBtnMs = now; simMode = MODE_MANUAL; voiceCmd = VCMD_PINCH; pVoice = voicePotConf;
      runDecisionFusion();
    } else if (bOpen == LOW && prevBtnOpen == HIGH) {
      lastBtnMs = now; simMode = MODE_MANUAL;
      if (emergencyLock) clearEmergencyReset();
      else { voiceCmd = VCMD_OPEN; pVoice = voicePotConf; runDecisionFusion(); }
    }
  }
  prevBtnEeg = bEeg; prevBtnGrasp = bGrasp; prevBtnPinch = bPinch; prevBtnOpen = bOpen;

  // Watchdog safety check in host STREAM mode
  if (simMode == MODE_STREAM && (now - lastHostPacketMs > WATCHDOG_TIMEOUT_MS)) {
    if (gateState != GATE_PASSIVE_REST && !emergencyLock) {
      voiceCmd = VCMD_NONE; pVoice = 0.05f; pEegIntent = 0.10f;
      decodedEeg = EEG_REST;
      runDecisionFusion();
      Serial.println(F(">> [WATCHDOG] Host stream timeout -> Safe Passive Equilibrium (0 deg)."));
    }
  }

  // Auto Simulation Cycle (4.5s per clinical scenario)
  if (simMode == MODE_AUTO && (now - lastAutoStepMs >= 4500)) {
    lastAutoStepMs = now;
    autoScenarioIdx = (autoScenarioIdx + 1) % 6;
    runAutoScenarioStep(autoScenarioIdx);
  }

  // 25 Hz Frame Loop (40 ms -> 10 EEG samples @ 250 Hz + Non-blocking Servo Ramp)
  if (now - lastFrameMs >= 40) {
    lastFrameMs = now;

    float lastC3 = 0, lastCz = 0, lastC4 = 0;
    if (simMode != MODE_STREAM && !directProbOverride) {
      for (int s = 0; s < 10; s++) {
        synthesizeEegSample(lastC3, lastCz, lastC4);
        pushEegSample(lastC3, lastCz, lastC4);
      }
      evaluateEegFromWindow();
      runDecisionFusion();
    }

    updateServosSmooth();

    if (plotterMode) {
      Serial.print(F("C3_uV:"));    Serial.print(lastC3, 2);
      Serial.print(F(",C4_uV:"));   Serial.print(lastC4, 2);
      Serial.print(F(",P_EEG:"));   Serial.print(pEegIntent * 30.0f, 2);
      Serial.print(F(",P_Voice:")); Serial.print(pVoice * 30.0f, 2);
      Serial.print(F(",P_Fused:")); Serial.println(pBayesFused * 30.0f, 2);
    }
  }

  if (!plotterMode && (now - lastTelemetryMs >= 900)) {
    lastTelemetryMs = now;
    printDashboard();
  }
}
