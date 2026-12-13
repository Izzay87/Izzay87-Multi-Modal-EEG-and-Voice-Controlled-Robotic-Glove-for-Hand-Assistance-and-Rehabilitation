/*
 * =========================================================================================
 * FYP STAGE 1: STANDALONE EEG MOTOR-IMAGERY MODALITY SIMULATION (C3, Cz, C4)
 * =========================================================================================
 * Project:   Multimodal EEG- and Voice-Controlled Robotic Glove (BS Mathematics, NUST)
 * Dataset:   BCI Competition IV 2b (Channels: EEG:C3, EEG:Cz, EEG:C4 @ 250 Hz, 8-32 Hz)
 * Targets:   Class 0 = Left Hand MI (769 -> C4 ERD -> Precision Pinch)
 *            Class 1 = Right Hand MI (770 -> C3 ERD -> Power Grasp)
 *            Baseline = Resting Alpha (No ERD -> Open / Neutral Rest)
 *            Artifact = EOG Blink Spike (1023 -> Artifact Guard -> Safe Hold)
 *
 * HARDWARE / WOKWI WIRING (Arduino Uno / Nano default; ESP32 supported via #ifdef ESP32):
 *   Servos (5 Fingers): Thumb=D3, Index=D5, Middle=D6, Ring=D9, Pinky=D10
 *   [HARDWARE NOTE]: Power physical servos from an external 5V 3A PSU (common GND)!
 *   Status LEDs:        D7 = Left MI (Pinch), D8 = Right MI (Grasp), D13 = Artifact/Alert
 *   Controls:           D4 = Cycle EEG State Button (to GND, INPUT_PULLUP)
 *                       A0 = Potentiometer (ERD Strength / Sensitivity 0.5x - 1.5x)
 *
 * SERIAL MONITOR / PLOTTER (115200 Baud):
 *   Commands: AUTO | MANUAL | REST | LEFT | RIGHT | BLINK | PLOT | STATUS | HELP
 *             EEG:<c3>,<cz>,<c4>   (Stream real uV samples from BCI IV 2b Python host)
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
  const int PIN_LED_LEFT  = 18;
  const int PIN_LED_RIGHT = 19;
  const int PIN_LED_ALERT = 2;
  const int PIN_BTN_CYCLE = 4;
  const int PIN_POT_GAIN  = 34;
#else
  #include <Servo.h>
  const int PIN_THUMB  = 3;
  const int PIN_INDEX  = 5;
  const int PIN_MIDDLE = 6;
  const int PIN_RING   = 9;
  const int PIN_PINKY  = 10;
  const int PIN_LED_LEFT  = 7;
  const int PIN_LED_RIGHT = 8;
  const int PIN_LED_ALERT = 13;
  const int PIN_BTN_CYCLE = 4;
  const int PIN_POT_GAIN  = A0;
#endif

// Servo actuators
Servo servos[5];
const char* FINGER_NAMES[5] = {"Thumb ", "Index ", "Middle", "Ring  ", "Pinky "};
float currentAngles[5] = {0, 0, 0, 0, 0};
float targetAngles[5]  = {0, 0, 0, 0, 0};

// Cortical EEG state codes (avoid enum in function params for Arduino preprocessor)
#define STATE_REST       0
#define STATE_LEFT_MI    1   // BCI IV 2a/2b Event 769 (C4 contralateral ERD -> Pinch)
#define STATE_RIGHT_MI   2   // BCI IV 2a/2b Event 770 (C3 contralateral ERD -> Power Grasp)
#define STATE_ARTIFACT   3   // EOG Blink / EMG Artifact (Event 1023 -> Reject & Hold)
#define STATE_PALMAR     4   // nm000178 Palmar Grasp (Glass / Jar -> Full Cylindrical Grip)
#define STATE_LATERAL    5   // nm000178 Lateral Grasp (Spoon -> Thumb+Index Pinch)
#define STATE_SPHERICAL  6   // Objects.jpeg Spherical Grip (Ball / Apple)

// Physical Object Sensory IDs (PTH photo-sensors + Shore-30A FSR tactile pads)
#define OBJ_NONE   0
#define OBJ_GLASS  1
#define OBJ_SPOON  2
#define OBJ_BALL   3
#define OBJ_BOTTLE 4
#define OBJ_CUBE   5

#define MODE_AUTO   0
#define MODE_MANUAL 1
#define MODE_STREAM 2

uint8_t simMode      = MODE_AUTO;
uint8_t trueState    = STATE_REST;
uint8_t decodedState = STATE_REST;
uint8_t targetObject = OBJ_NONE;
uint8_t customObject = OBJ_NONE;
bool    objectContact = false;
float   gripForceN    = 0.0f;
bool    plotterMode   = false;

// -----------------------------------------------------------------------------------------
// 250 Hz BCI IV 2b Signal Synthesizer & 8-30 Hz Biquad Bandpass Filter (C3, Cz, C4)
// -----------------------------------------------------------------------------------------
// Sampling at effective 250 Hz (10 samples generated per 40 ms loop frame = 250 Hz)
const float FS_HZ = 250.0f;
const float DT_S  = 1.0f / 250.0f;
unsigned long sampleCounter = 0;

// 2nd-order Butterworth High-Pass (8 Hz @ 250 Hz) + Low-Pass (30 Hz @ 250 Hz)
// Exact coefficients verified via scipy.signal.butter(2, fc/125.0)
const float HP_B0 =  0.867432f, HP_B1 = -1.734864f, HP_B2 =  0.867432f;
const float HP_A1 = -1.717212f, HP_A2 =  0.752516f;

const float LP_B0 =  0.091315f, LP_B1 =  0.182630f, LP_B2 =  0.091315f;
const float LP_A1 = -0.982406f, LP_A2 =  0.347665f;

// Filter states for 3 cortical channels: 0=C3, 1=Cz, 2=C4
float hpX1[3]={0}, hpX2[3]={0}, hpY1[3]={0}, hpY2[3]={0};
float lpX1[3]={0}, lpX2[3]={0}, lpY1[3]={0}, lpY2[3]={0};

// Sliding window ring buffer (50 samples @ 250 Hz = 200 ms window)
const int WIN_LEN = 50;
float eegWin[3][50];
float rawPeakWin[3] = {0, 0, 0};
int winIdx = 0;

// Decoded cortical metrics
float rmsUV[3] = {0, 0, 0};       // Filtered 8-30 Hz RMS amplitude (uV)
float latIndex = 0.0f;            // log(Var(C4) / Var(C3))
float probRest = 0.80f;
float probLeft = 0.10f;
float probRight = 0.10f;
bool  artifactDetected = false;
float erdGain = 1.0f;

// Timing
unsigned long lastFrameMs     = 0;
unsigned long lastTelemetryMs = 0;
unsigned long lastAutoStepMs  = 0;
uint8_t autoPhaseIdx = 0;
unsigned long lastBtnMs       = 0;
bool lastBtnReading           = HIGH;

// Non-blocking Serial RX buffer
char rxBuf[80];
uint8_t rxPos = 0;

// Pseudo-random Gaussian-like noise in [-1, 1]
float fastNoise() {
  long r1 = random(-1000, 1001);
  long r2 = random(-1000, 1001);
  return (float)(r1 + r2) * 0.0005f;
}

float applyBandpass(uint8_t ch, float x) {
  // Stage 1: 8 Hz High-Pass
  float yhp = HP_B0 * x + HP_B1 * hpX1[ch] + HP_B2 * hpX2[ch] - HP_A1 * hpY1[ch] - HP_A2 * hpY2[ch];
  hpX2[ch] = hpX1[ch]; hpX1[ch] = x;
  hpY2[ch] = hpY1[ch]; hpY1[ch] = yhp;

  // Stage 2: 30 Hz Low-Pass
  float ylp = LP_B0 * yhp + LP_B1 * lpX1[ch] + LP_B2 * lpX2[ch] - LP_A1 * lpY1[ch] - LP_A2 * lpY2[ch];
  lpX2[ch] = lpX1[ch]; lpX1[ch] = yhp;
  lpY2[ch] = lpY1[ch]; lpY1[ch] = ylp;

  return ylp;
}

void synthesizeSample(float &c3, float &cz, float &c4) {
  float t = (float)sampleCounter * DT_S;
  sampleCounter++;

  // Base sensorimotor Mu (10 Hz) + Beta (20 Hz) amplitudes (uV)
  float muC3 = 18.0f, muCz = 14.0f, muC4 = 18.0f;
  float beC3 =  6.0f, beCz =  5.5f, beC4 =  6.0f;
  float eogSpike = 0.0f;

  float depth = constrain(0.60f * erdGain, 0.35f, 0.80f);

  if (trueState == STATE_LEFT_MI) {
    // BCI IV 2b Class 769: Contralateral Right Sensorimotor Cortex (C4) ERD
    muC4 *= (1.0f - depth);
    beC4 *= (1.0f - 0.45f * erdGain);
    muC3 *= 1.12f; // Ipsilateral slight ERS
    muCz *= 0.88f;
  } else if (trueState == STATE_RIGHT_MI) {
    // BCI IV 2b Class 770: Contralateral Left Sensorimotor Cortex (C3) ERD
    muC3 *= (1.0f - depth);
    beC3 *= (1.0f - 0.45f * erdGain);
    muC4 *= 1.12f; // Ipsilateral slight ERS
    muCz *= 0.88f;
  } else if (trueState == STATE_PALMAR) {
    // nm000178 Palmar Grasp (Glass/Jar): Bilateral Mu/Beta ERD + slow negative MRCP on Cz
    muC3 *= (1.0f - 0.85f * depth);
    muC4 *= (1.0f - 0.70f * depth);
    muCz *= (1.0f - 0.90f * depth);
  } else if (trueState == STATE_LATERAL) {
    // nm000178 Lateral Grasp (Spoon): Asymmetric Beta/Mu suppression + MRCP precision shift
    muC3 *= (1.0f - 0.55f * depth);
    muC4 *= (1.0f - 0.85f * depth);
    beCz *= 0.65f;
  } else if (trueState == STATE_SPHERICAL) {
    // Spherical Ball Grip: Balanced symmetric Mu/Beta ERD across C3/Cz/C4
    muC3 *= (1.0f - 0.75f * depth);
    muCz *= (1.0f - 0.75f * depth);
    muC4 *= (1.0f - 0.75f * depth);
  } else if (trueState == STATE_ARTIFACT) {
    // Low-frequency EOG ocular blink (2 Hz high-amplitude wave) + muscle jitter
    eogSpike = 95.0f * sinf(2.0f * 3.1415926f * 2.0f * t) + 25.0f * fastNoise();
  }

  c3 = muC3 * sinf(2.0f * 3.1415926f * 10.2f * t)
     + beC3 * sinf(2.0f * 3.1415926f * 20.5f * t + 0.4f)
     + 3.0f * fastNoise() + eogSpike;

  cz = muCz * sinf(2.0f * 3.1415926f * 10.5f * t + 0.5f)
     + beCz * sinf(2.0f * 3.1415926f * 19.5f * t + 0.9f)
     + 2.8f * fastNoise() + 0.8f * eogSpike;

  c4 = muC4 * sinf(2.0f * 3.1415926f * 9.8f * t + 1.1f)
     + beC4 * sinf(2.0f * 3.1415926f * 21.0f * t + 0.2f)
     + 3.0f * fastNoise() + 0.9f * eogSpike;
}

void pushSample(float c3Raw, float czRaw, float c4Raw) {
  float raw[3] = {c3Raw, czRaw, c4Raw};
  for (uint8_t ch = 0; ch < 3; ch++) {
    float absRaw = fabsf(raw[ch]);
    if (absRaw > rawPeakWin[ch]) rawPeakWin[ch] = absRaw;
    eegWin[ch][winIdx] = applyBandpass(ch, raw[ch]);
  }
  winIdx = (winIdx + 1) % WIN_LEN;
  // Decay raw peak slowly
  for (uint8_t ch = 0; ch < 3; ch++) rawPeakWin[ch] *= 0.985f;
}

void evaluateCorticalDecoder() {
  float sumSq[3] = {0, 0, 0};
  for (int i = 0; i < WIN_LEN; i++) {
    for (uint8_t ch = 0; ch < 3; ch++) {
      float v = eegWin[ch][i];
      sumSq[ch] += v * v;
    }
  }
  float var[3];
  for (uint8_t ch = 0; ch < 3; ch++) {
    var[ch] = sumSq[ch] / (float)WIN_LEN;
    rmsUV[ch] = sqrtf(var[ch]);
  }

  // Artifact threshold check (ocular blink > 65 uV raw peak or excess broadband surge)
  artifactDetected = (rawPeakWin[0] > 65.0f || rawPeakWin[2] > 65.0f || rmsUV[1] > 32.0f);

  // Lateralization Index: LI = log(Var(C4) / Var(C3))
  // Negative LI -> C4 suppressed (Left Hand MI, 769)
  // Positive LI -> C3 suppressed (Right Hand MI, 770)
  latIndex = logf(fmaxf(var[2], 1.0f) / fmaxf(var[0], 1.0f));

  if (artifactDetected) {
    probLeft  = 0.05f;
    probRight = 0.05f;
    probRest  = 0.90f;
    decodedState = STATE_ARTIFACT;
  } else {
    // Smooth softmax over Left MI, Right MI, Rest using Lateralization magnitude
    float scoreLeft  = (-latIndex - 0.55f) * 3.8f;
    float scoreRight = ( latIndex - 0.55f) * 3.8f;
    float scoreRest  = 0.0f;

    float m = fmaxf(scoreRest, fmaxf(scoreLeft, scoreRight));
    float eRest  = expf(scoreRest - m);
    float eLeft  = expf(scoreLeft - m);
    float eRight = expf(scoreRight - m);
    float denom  = eRest + eLeft + eRight;

    probRest  = eRest / denom;
    probLeft  = eLeft / denom;
    probRight = eRight / denom;

    if (probLeft >= 0.70f) {
      decodedState = STATE_LEFT_MI;
    } else if (probRight >= 0.70f) {
      decodedState = STATE_RIGHT_MI;
    } else {
      decodedState = STATE_REST;
    }
  }

  if (simMode == MODE_MANUAL && trueState >= STATE_PALMAR && !artifactDetected) {
    // Allow explicit nm000178 gesture states in MANUAL/AUTO modes while streaming still decodes live C3/Cz/C4
    decodedState = trueState;
  } else if (simMode == MODE_AUTO && trueState >= STATE_PALMAR && !artifactDetected) {
    decodedState = trueState;
  }

  // Map decoded EEG class to glove finger angles & indicator LEDs
  if (decodedState == STATE_LEFT_MI) {
    // Precision Tripod / Cube Pinch (Thumb + Index + Middle)
    targetAngles[0] = 94; targetAngles[1] = 108;
    targetAngles[2] = 104; targetAngles[3] = 16;  targetAngles[4] = 12;
    digitalWrite(PIN_LED_LEFT, HIGH);
    digitalWrite(PIN_LED_RIGHT, LOW);
    digitalWrite(PIN_LED_ALERT, LOW);
    targetObject = (customObject != OBJ_NONE) ? customObject : OBJ_CUBE;
  } else if (decodedState == STATE_RIGHT_MI) {
    // Power Grasp (All fingers 85-95 deg) -> Bottle / Glass
    targetAngles[0] = 85; targetAngles[1] = 95;
    targetAngles[2] = 95; targetAngles[3] = 90; targetAngles[4] = 85;
    digitalWrite(PIN_LED_LEFT, LOW);
    digitalWrite(PIN_LED_RIGHT, HIGH);
    digitalWrite(PIN_LED_ALERT, LOW);
    targetObject = (customObject != OBJ_NONE) ? customObject : OBJ_BOTTLE;
  } else if (decodedState == STATE_PALMAR) {
    // nm000178 Palmar Grasp onto Glass / Jar
    targetAngles[0] = 88; targetAngles[1] = 94;
    targetAngles[2] = 96; targetAngles[3] = 94; targetAngles[4] = 90;
    digitalWrite(PIN_LED_LEFT, HIGH);
    digitalWrite(PIN_LED_RIGHT, HIGH);
    digitalWrite(PIN_LED_ALERT, LOW);
    targetObject = (customObject != OBJ_NONE) ? customObject : OBJ_GLASS;
  } else if (decodedState == STATE_LATERAL) {
    // nm000178 Lateral Pinch onto Spoon
    targetAngles[0] = 82; targetAngles[1] = 86;
    targetAngles[2] = 12; targetAngles[3] = 8;  targetAngles[4] = 5;
    digitalWrite(PIN_LED_LEFT, HIGH);
    digitalWrite(PIN_LED_RIGHT, LOW);
    digitalWrite(PIN_LED_ALERT, LOW);
    targetObject = (customObject != OBJ_NONE) ? customObject : OBJ_SPOON;
  } else if (decodedState == STATE_SPHERICAL) {
    // Spherical Grip onto Ball
    targetAngles[0] = 75; targetAngles[1] = 82;
    targetAngles[2] = 85; targetAngles[3] = 82; targetAngles[4] = 72;
    digitalWrite(PIN_LED_LEFT, HIGH);
    digitalWrite(PIN_LED_RIGHT, HIGH);
    digitalWrite(PIN_LED_ALERT, LOW);
    targetObject = (customObject != OBJ_NONE) ? customObject : OBJ_BALL;
  } else if (decodedState == STATE_ARTIFACT) {
    // Artifact Guard: hold safely open (0 deg) and flash Alert LED
    for (int i = 0; i < 5; i++) targetAngles[i] = 0;
    digitalWrite(PIN_LED_LEFT, LOW);
    digitalWrite(PIN_LED_RIGHT, LOW);
    digitalWrite(PIN_LED_ALERT, HIGH);
    targetObject = OBJ_NONE;
  } else {
    // Passive Rest (0 deg)
    for (int i = 0; i < 5; i++) targetAngles[i] = 0;
    digitalWrite(PIN_LED_LEFT, LOW);
    digitalWrite(PIN_LED_RIGHT, LOW);
    digitalWrite(PIN_LED_ALERT, LOW);
    targetObject = OBJ_NONE;
  }

  // Update physical object sensory feedback (PTH contact sensor + FSR grip force)
  float meanPinch = 0.5f * (currentAngles[0] + currentAngles[1]);
  objectContact = (!artifactDetected && targetObject != OBJ_NONE && meanPinch >= 40.0f);
  if (!objectContact) {
    gripForceN = 0.0f;
  } else if (targetObject == OBJ_GLASS) {
    gripForceN = 17.5f;
  } else if (targetObject == OBJ_BOTTLE) {
    gripForceN = 15.8f;
  } else if (targetObject == OBJ_SPOON) {
    gripForceN = 5.9f;
  } else if (targetObject == OBJ_CUBE) {
    gripForceN = 9.6f;
  } else {
    gripForceN = 14.3f;
  }
}

void updateServosSmooth() {
  for (int i = 0; i < 5; i++) {
    currentAngles[i] += (targetAngles[i] - currentAngles[i]) * 0.25f;
    if (fabsf(targetAngles[i] - currentAngles[i]) < 0.8f) {
      currentAngles[i] = targetAngles[i];
    }
    servos[i].write((int)(currentAngles[i] + 0.5f));
  }
}

const char* stateLabel(uint8_t s) {
  switch (s) {
    case STATE_LEFT_MI:   return "LEFT_MI(769:PINCH)";
    case STATE_RIGHT_MI:  return "RIGHT_MI(770:GRASP)";
    case STATE_PALMAR:    return "PALMAR_GRASP(GLASS)";
    case STATE_LATERAL:   return "LATERAL_GRASP(SPOON)";
    case STATE_SPHERICAL: return "SPHERICAL_GRIP(BALL)";
    case STATE_ARTIFACT:  return "EOG_ARTIFACT(1023)";
    default:              return "REST(BASELINE)";
  }
}

void printProgressBar(float frac) {
  int filled = (int)constrain(frac * 10.0f + 0.5f, 0, 10);
  Serial.print('[');
  for (int i = 0; i < 10; i++) Serial.print(i < filled ? '#' : '-');
  Serial.print(']');
}

void printHelp() {
  Serial.println(F("\n=== STAGE 1: 3-DATASET EEG + OBJECT SENSORY SIMULATOR (nm000178 + BCI IV 2a + 2b) ==="));
  Serial.println(F("Commands: AUTO | MANUAL | REST | PALMAR | GLASS | LATERAL | SPOON | SPHERE | BALL | BOTTLE | CUBE | LEFT | RIGHT | BLINK | PLOT | STATUS | HELP"));
  Serial.println(F("Stream  : EEG:<c3_uV>,<cz_uV>,<c4_uV>  (feeds external cortical EEG sample)\n"));
}

void printDashboard() {
  Serial.println(F("------------------------------------------------------------------------"));
  Serial.print(F("[EEG-MODALITY] Mode: "));
  Serial.print(simMode == MODE_AUTO ? F("AUTO") : (simMode == MODE_STREAM ? F("STREAM") : F("MANUAL")));
  Serial.print(F(" | Source: "));
  Serial.print(stateLabel(trueState));
  Serial.print(F(" | Gain: "));
  Serial.println(erdGain, 2);

  Serial.print(F("  Cortical RMS (8-30Hz): C3=")); Serial.print(rmsUV[0], 1);
  Serial.print(F("uV | Cz=")); Serial.print(rmsUV[1], 1);
  Serial.print(F("uV | C4=")); Serial.print(rmsUV[2], 1);
  Serial.print(F("uV | LatIdx=")); Serial.println(latIndex, 2);

  Serial.print(F("  Posteriors: P(Rest)=")); Serial.print(probRest, 2);
  Serial.print(F(" | P(Left_769)=")); Serial.print(probLeft, 2);
  Serial.print(F(" | P(Right_770)=")); Serial.println(probRight, 2);

  Serial.print(F("  Decoded Pose: "));
  if (decodedState == STATE_PALMAR)         Serial.println(F("PALMAR GRASP -> GLASS/JAR (Cylindrical)"));
  else if (decodedState == STATE_LATERAL)   Serial.println(F("LATERAL PINCH -> SPOON (Thumb+Index)"));
  else if (decodedState == STATE_SPHERICAL) Serial.println(F("SPHERICAL GRIP -> BALL/APPLE"));
  else if (decodedState == STATE_LEFT_MI)   Serial.println(F("PRECISION PINCH (769 Left MI)"));
  else if (decodedState == STATE_RIGHT_MI)  Serial.println(F("POWER GRASP (770 Right MI)"));
  else if (decodedState == STATE_ARTIFACT)  Serial.println(F("ARTIFACT GUARD -> SAFE HOLD (0 deg)"));
  else                                      Serial.println(F("PASSIVE REST -> OPEN (0 deg)"));

  Serial.print(F("  Object Sensory: "));
  if (targetObject == OBJ_GLASS)       Serial.print(objectContact ? F("PTH-GLASS:CONTACT") : F("PTH-BASE:APPROACH_GLASS"));
  else if (targetObject == OBJ_SPOON)  Serial.print(objectContact ? F("PTH-SPOON:CONTACT") : F("PTH-BASE:APPROACH_SPOON"));
  else if (targetObject == OBJ_BALL)   Serial.print(objectContact ? F("PTH-BALL:CONTACT") : F("PTH-BASE:APPROACH_BALL"));
  else if (targetObject == OBJ_BOTTLE) Serial.print(objectContact ? F("PTH-BOTTLE:CONTACT") : F("PTH-BASE:APPROACH_BOTTLE"));
  else if (targetObject == OBJ_CUBE)   Serial.print(objectContact ? F("PTH-CUBE:CONTACT") : F("PTH-BASE:APPROACH_CUBE"));
  else                                 Serial.print(F("PTH-BASE:IDLE"));
  Serial.print(F(" | Tactile FSR Force: "));
  Serial.print(gripForceN, 1);
  Serial.println(F(" N"));

  Serial.print(F("  Servos: "));
  for (int i = 0; i < 5; i++) {
    Serial.print(FINGER_NAMES[i]);
    printProgressBar(currentAngles[i] / 95.0f);
    Serial.print((int)currentAngles[i]);
    Serial.print(F("d "));
  }
  Serial.println();
}

void handleCommand(char* cmd) {
  // Trim leading/trailing whitespace & uppercase ASCII commands
  for (int i = 0; cmd[i]; i++) {
    if (cmd[i] >= 'a' && cmd[i] <= 'z') cmd[i] -= 32;
  }

  if (strncmp(cmd, "EEG:", 4) == 0) {
    char* p1 = cmd + 4;
    char* p2 = strchr(p1, ',');
    char* p3 = p2 ? strchr(p2 + 1, ',') : NULL;
    if (p2 && p3) {
      *p2 = '\0'; *p3 = '\0';
      float c3 = atof(p1);
      float cz = atof(p2 + 1);
      float c4 = atof(p3 + 1);
      simMode = MODE_STREAM;
      pushSample(c3, cz, c4);
      evaluateCorticalDecoder();
    }
    return;
  }

  if (strcmp(cmd, "AUTO") == 0) {
    simMode = MODE_AUTO;
    customObject = OBJ_NONE;
    lastAutoStepMs = millis();
    Serial.println(F(">> Switched to AUTO simulation cycle."));
  } else if (strcmp(cmd, "MANUAL") == 0) {
    simMode = MODE_MANUAL;
    Serial.println(F(">> Switched to MANUAL mode. Send REST, GLASS, SPOON, BALL, BOTTLE, CUBE, LEFT, RIGHT, or BLINK."));
  } else if (strcmp(cmd, "REST") == 0 || strcmp(cmd, "O") == 0) {
    simMode = MODE_MANUAL;
    customObject = OBJ_NONE;
    trueState = STATE_REST;
    Serial.println(F(">> Stimulus: REST (Baseline 10 Hz Alpha)"));
  } else if (strcmp(cmd, "PALMAR") == 0 || strcmp(cmd, "GLASS") == 0) {
    simMode = MODE_MANUAL;
    customObject = OBJ_GLASS;
    trueState = STATE_PALMAR;
    Serial.println(F(">> Stimulus: nm000178 PALMAR GRASP (Object: GLASS/JAR)"));
  } else if (strcmp(cmd, "LATERAL") == 0 || strcmp(cmd, "SPOON") == 0) {
    simMode = MODE_MANUAL;
    customObject = OBJ_SPOON;
    trueState = STATE_LATERAL;
    Serial.println(F(">> Stimulus: nm000178 LATERAL GRASP (Object: SPOON)"));
  } else if (strcmp(cmd, "SPHERE") == 0 || strcmp(cmd, "BALL") == 0) {
    simMode = MODE_MANUAL;
    customObject = OBJ_BALL;
    trueState = STATE_SPHERICAL;
    Serial.println(F(">> Stimulus: SPHERICAL GRIP (Object: BALL)"));
  } else if (strcmp(cmd, "BOTTLE") == 0) {
    simMode = MODE_MANUAL;
    customObject = OBJ_BOTTLE;
    trueState = STATE_RIGHT_MI;
    Serial.println(F(">> Stimulus: RIGHT MI POWER WRAP (Object: BOTTLE)"));
  } else if (strcmp(cmd, "CUBE") == 0) {
    simMode = MODE_MANUAL;
    customObject = OBJ_CUBE;
    trueState = STATE_LEFT_MI;
    Serial.println(F(">> Stimulus: LEFT MI TRIPOD PINCH (Object: CUBE)"));
  } else if (strcmp(cmd, "LEFT") == 0 || strcmp(cmd, "769") == 0 || strcmp(cmd, "P") == 0) {
    simMode = MODE_MANUAL;
    customObject = OBJ_NONE;
    trueState = STATE_LEFT_MI;
    Serial.println(F(">> Stimulus: LEFT HAND MI (Event 769 -> C4 ERD)"));
  } else if (strcmp(cmd, "RIGHT") == 0 || strcmp(cmd, "770") == 0 || strcmp(cmd, "G") == 0) {
    simMode = MODE_MANUAL;
    customObject = OBJ_NONE;
    trueState = STATE_RIGHT_MI;
    Serial.println(F(">> Stimulus: RIGHT HAND MI (Event 770 -> C3 ERD)"));
  } else if (strcmp(cmd, "BLINK") == 0 || strcmp(cmd, "1023") == 0) {
    simMode = MODE_MANUAL;
    customObject = OBJ_NONE;
    trueState = STATE_ARTIFACT;
    Serial.println(F(">> Stimulus: EOG OCULAR ARTIFACT (Event 1023)"));
  } else if (strcmp(cmd, "PLOT") == 0) {
    plotterMode = !plotterMode;
    Serial.print(F(">> Serial Plotter Mode: "));
    Serial.println(plotterMode ? F("ON (C3,Cz,C4,P_Left,P_Right)") : F("OFF (Dashboard)"));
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

void setup() {
  Serial.begin(115200);
  randomSeed(analogRead(PIN_POT_GAIN));

  pinMode(PIN_LED_LEFT, OUTPUT);
  pinMode(PIN_LED_RIGHT, OUTPUT);
  pinMode(PIN_LED_ALERT, OUTPUT);
  pinMode(PIN_BTN_CYCLE, INPUT_PULLUP);

  servos[0].attach(PIN_THUMB);
  servos[1].attach(PIN_INDEX);
  servos[2].attach(PIN_MIDDLE);
  servos[3].attach(PIN_RING);
  servos[4].attach(PIN_PINKY);
  for (int i = 0; i < 5; i++) servos[i].write(0);

  // Pre-fill ring buffer with baseline resting waves so filter settles immediately
  for (int i = 0; i < WIN_LEN; i++) {
    float c3, cz, c4;
    synthesizeSample(c3, cz, c4);
    pushSample(c3, cz, c4);
  }
  evaluateCorticalDecoder();

  printHelp();
  lastFrameMs = millis();
  lastTelemetryMs = millis();
  lastAutoStepMs = millis();
}

void loop() {
  pollSerial();

  unsigned long now = millis();

  // Read potentiometer gain (0.5x to 1.5x ERD depth)
  int potRaw = analogRead(PIN_POT_GAIN);
  erdGain = 0.5f + ((float)potRaw / 1023.0f);

  // Hardware cycle button (with 200 ms debounce)
  bool btnReading = digitalRead(PIN_BTN_CYCLE);
  if (btnReading == LOW && lastBtnReading == HIGH && (now - lastBtnMs > 200)) {
    lastBtnMs = now;
    simMode = MODE_MANUAL;
    customObject = OBJ_NONE;
    trueState = (trueState + 1) % 7;
    Serial.print(F(">> Button Cycle -> "));
    Serial.println(stateLabel(trueState));
  }
  lastBtnReading = btnReading;

  // Auto simulation scenario cycle (every 4.5 seconds)
  if (simMode == MODE_AUTO && (now - lastAutoStepMs >= 4500)) {
    lastAutoStepMs = now;
    customObject = OBJ_NONE;
    const uint8_t sequence[8] = {STATE_REST, STATE_PALMAR, STATE_REST, STATE_LATERAL, STATE_RIGHT_MI, STATE_LEFT_MI, STATE_SPHERICAL, STATE_ARTIFACT};
    autoPhaseIdx = (autoPhaseIdx + 1) % 8;
    trueState = sequence[autoPhaseIdx];
  }

  // 25 Hz Control Frame (40 ms -> generates 10 samples @ 250 Hz)
  if (now - lastFrameMs >= 40) {
    lastFrameMs = now;

    float lastC3 = 0, lastCz = 0, lastC4 = 0;
    if (simMode != MODE_STREAM) {
      for (int s = 0; s < 10; s++) {
        synthesizeSample(lastC3, lastCz, lastC4);
        pushSample(lastC3, lastCz, lastC4);
      }
      evaluateCorticalDecoder();
    }

    updateServosSmooth();

    if (plotterMode) {
      // Arduino Serial Plotter format
      Serial.print(F("C3_uV:"));    Serial.print(lastC3, 2);
      Serial.print(F(",Cz_uV:"));   Serial.print(lastCz, 2);
      Serial.print(F(",C4_uV:"));   Serial.print(lastC4, 2);
      Serial.print(F(",P_Left:"));  Serial.print(probLeft * 30.0f, 2);
      Serial.print(F(",P_Right:")); Serial.println(probRight * 30.0f, 2);
    }
  }

  // Rich Dashboard Print every 600 ms when Plotter mode is OFF
  if (!plotterMode && (now - lastTelemetryMs >= 600)) {
    lastTelemetryMs = now;
    printDashboard();
  }
}
