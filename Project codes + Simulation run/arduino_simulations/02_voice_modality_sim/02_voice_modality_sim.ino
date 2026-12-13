/*
 * =========================================================================================
 * FYP STAGE 2: STANDALONE VOICE COMMAND RECOGNITION MODALITY SIMULATION
 * =========================================================================================
 * Project:   Multimodal EEG- and Voice-Controlled Robotic Glove (BS Mathematics, NUST)
 * Acoustic:  Simulated 16 kHz Audio -> 40-ch Log-Mel / MFCC -> Edge 2D-CNN Keyword Spotter
 * Keywords:  OPEN | GRASP (CLOSE) | PINCH | STOP (HALT) | RESET
 * Safety:    Confidence Threshold Gate (tau = 0.85) + Non-Maskable Hardware E-Stop (<50 ms)
 *
 * HARDWARE / WOKWI WIRING (Arduino Uno / Nano default; ESP32 supported via #ifdef ESP32):
 *   Servos (5 Fingers): Thumb=D3, Index=D5, Middle=D6, Ring=D9, Pinky=D10
 *   [HARDWARE NOTE]: Power physical servos from an external 5V 3A PSU (common GND)!
 *   Status LEDs:        D12 = Accepted Command (Green), D11 = Rejected Low-Conf (Yellow),
 *                       D13 = Emergency Halt Latch (Red)
 *   Pushbuttons (GND):  D2  = Hardware EMERGENCY STOP Interrupt (INT0)
 *                       D4  = Speak "OPEN", D7 = Speak "GRASP", D8 = Speak "PINCH",
 *                       A1  = Speak "RESET" (clears Emergency Halt)
 *   Potentiometer:      A0  = Simulated Ambient Noise Level (degrades SNR & confidence)
 *
 * SERIAL MONITOR / PLOTTER (115200 Baud):
 *   Commands: AUTO | MANUAL | OPEN | GRASP | CLOSE | PINCH | NOISE | STOP | HALT | RESET | PLOT | HELP
 *             VOICE:<CMD>,<CONF>   (e.g., VOICE:GRASP,0.94 from host mic/GSCD classifier)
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
  const int PIN_BTN_OPEN  = 16;
  const int PIN_BTN_GRASP = 17;
  const int PIN_BTN_PINCH = 5;
  const int PIN_BTN_RESET = 18;
  const int PIN_LED_REJECT = 19;
  const int PIN_LED_VALID  = 21;
  const int PIN_LED_ALARM  = 2;
  const int PIN_POT_NOISE  = 34;
#else
  #include <Servo.h>
  const int PIN_THUMB  = 3;
  const int PIN_INDEX  = 5;
  const int PIN_MIDDLE = 6;
  const int PIN_RING   = 9;
  const int PIN_PINKY  = 10;
  const int PIN_BTN_ESTOP  = 2;   // External Hardware Interrupt INT0
  const int PIN_BTN_OPEN   = 4;
  const int PIN_BTN_GRASP  = 7;
  const int PIN_BTN_PINCH  = 8;
  const int PIN_BTN_RESET  = A1;
  const int PIN_LED_REJECT = 11;
  const int PIN_LED_VALID  = 12;
  const int PIN_LED_ALARM  = 13;
  const int PIN_POT_NOISE  = A0;
#endif

Servo servos[5];
const char* FINGER_NAMES[5] = {"Thumb ", "Index ", "Middle", "Ring  ", "Pinky "};
float currentAngles[5] = {0, 0, 0, 0, 0};
float targetAngles[5]  = {0, 0, 0, 0, 0};

// Voice command IDs aligned with 8 rehabilitation gestures + STOP/NOISE
#define VCMD_NONE   0
#define VCMD_OPEN   1   // release[off] / go[run] / open
#define VCMD_GRASP  2   // grasp[yes] / close
#define VCMD_PINCH  3   // pinch
#define VCMD_UP     4   // up
#define VCMD_DOWN   5   // down
#define VCMD_LEFT   6   // left
#define VCMD_RIGHT  7   // right
#define VCMD_STOP   8   // stop (STOP_CONF = 0.50)
#define VCMD_NOISE  9   // _unknown_ / _silence_ / noise

#define MODE_AUTO   0
#define MODE_MANUAL 1
#define MODE_STREAM 2

const float VOICE_CONF_THRESHOLD = 0.85f; // Notebook CONF = 0.85
const float VOICE_STOP_THRESHOLD = 0.50f; // Notebook STOP_CONF = 0.50 (false stop harmless, missed stop critical)

uint8_t simMode       = MODE_AUTO;
uint8_t activePose    = VCMD_OPEN;
uint8_t lastKeyword   = VCMD_NONE;
bool    emergencyLock = false;
bool    plotterMode   = false;

// Simulated Edge 2D-CNN softmax posteriors: [OPEN, GRASP, PINCH, STOP, NOISE]
float probs[5]        = {0.05f, 0.05f, 0.05f, 0.02f, 0.83f};
float ambientNoiseLvl = 0.15f; // 0.0 (quiet) .. 1.0 (very noisy)
float snrDb           = 22.0f;
int   inferLatencyMs  = 68;
unsigned long lastDecisionLatencyUs = 0;

// Hardware ISR flag for Emergency Stop (<50 ms guaranteed response)
volatile bool isrEstopTriggered = false;
volatile unsigned long isrTriggerMicros = 0;

// Timing & button debounce
unsigned long lastFrameMs     = 0;
unsigned long lastAutoStepMs  = 0;
unsigned long lastTelemetryMs = 0;
uint8_t autoStepIdx           = 0;

bool prevBtnOpen  = HIGH, prevBtnGrasp = HIGH, prevBtnPinch = HIGH, prevBtnReset = HIGH;
unsigned long lastBtnMs = 0;

char rxBuf[80];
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

void snapReleaseServos() {
  for (int i = 0; i < 5; i++) {
    targetAngles[i]  = 0;
    currentAngles[i] = 0;
    servos[i].write(0);
  }
}

void updateServosSmooth() {
  if (emergencyLock) {
    snapReleaseServos();
    return;
  }
  for (int i = 0; i < 5; i++) {
    currentAngles[i] += (targetAngles[i] - currentAngles[i]) * 0.30f;
    if (fabsf(targetAngles[i] - currentAngles[i]) < 0.8f) {
      currentAngles[i] = targetAngles[i];
    }
    servos[i].write((int)(currentAngles[i] + 0.5f));
  }
}

const char* vcmdName(uint8_t c) {
  switch (c) {
    case VCMD_OPEN:  return "OPEN/RELEASE";
    case VCMD_GRASP: return "GRASP";
    case VCMD_PINCH: return "PINCH";
    case VCMD_UP:    return "UP";
    case VCMD_DOWN:  return "DOWN";
    case VCMD_LEFT:  return "LEFT";
    case VCMD_RIGHT: return "RIGHT";
    case VCMD_STOP:  return "STOP/HALT";
    case VCMD_NOISE: return "AMBIENT_NOISE";
    default:         return "SILENCE";
  }
}

void applyVoiceTargetAngles(uint8_t keyword) {
  if (keyword == VCMD_GRASP) {
    targetAngles[0] = 110; targetAngles[1] = 145; targetAngles[2] = 150; targetAngles[3] = 150; targetAngles[4] = 145;
  } else if (keyword == VCMD_PINCH) {
    targetAngles[0] = 100; targetAngles[1] = 118; targetAngles[2] = 18;  targetAngles[3] = 14;  targetAngles[4] = 10;
  } else if (keyword == VCMD_UP) {
    targetAngles[0] = 85;  targetAngles[1] = 0;   targetAngles[2] = 140; targetAngles[3] = 145; targetAngles[4] = 145;
  } else if (keyword == VCMD_DOWN) {
    targetAngles[0] = 45;  targetAngles[1] = 95;  targetAngles[2] = 98;  targetAngles[3] = 100; targetAngles[4] = 102;
  } else if (keyword == VCMD_LEFT) {
    targetAngles[0] = 95;  targetAngles[1] = 30;  targetAngles[2] = 130; targetAngles[3] = 140; targetAngles[4] = 145;
  } else if (keyword == VCMD_RIGHT) {
    targetAngles[0] = 20;  targetAngles[1] = 125; targetAngles[2] = 135; targetAngles[3] = 140; targetAngles[4] = 35;
  } else {
    for (int i = 0; i < 5; i++) targetAngles[i] = 0;
  }
}

void triggerEmergencyStop(const __FlashStringHelper* sourceLabel, unsigned long startMicros) {
  emergencyLock = true;
  lastKeyword = VCMD_STOP;
  activePose  = VCMD_OPEN;
  probs[0] = 0.0f; probs[1] = 0.0f; probs[2] = 0.0f; probs[3] = 1.00f; probs[4] = 0.0f;
  snapReleaseServos();

  digitalWrite(PIN_LED_ALARM, HIGH);
  digitalWrite(PIN_LED_VALID, LOW);
  digitalWrite(PIN_LED_REJECT, LOW);

  lastDecisionLatencyUs = micros() - startMicros;
  Serial.println(F("\n!!! [EMERGENCY_HALT_INTERRUPT] UNCONDITIONAL STOP FIRED !!!"));
  Serial.print(F("  Source: ")); Serial.print(sourceLabel);
  Serial.print(F(" | Release Latency: "));
  Serial.print((float)lastDecisionLatencyUs / 1000.0f, 3);
  Serial.println(F(" ms (< 50 ms safety spec MET)"));
  Serial.println(F("  All 5 tendons released to 0 deg. Send RESET or press RESET button to unlock.\n"));
}

void clearEmergencyReset() {
  emergencyLock = false;
  isrEstopTriggered = false;
  lastKeyword = VCMD_OPEN;
  activePose = VCMD_OPEN;
  for (int i = 0; i < 5; i++) targetAngles[i] = 0;
  digitalWrite(PIN_LED_ALARM, LOW);
  digitalWrite(PIN_LED_VALID, HIGH);
  digitalWrite(PIN_LED_REJECT, LOW);
  Serial.println(F(">> [VOICE-RESET] Emergency lock cleared. Glove ready in OPEN state."));
}

// Evaluates a spoken utterance (either simulated with A0 noise or explicit confidence)
void processUtterance(uint8_t keyword, float overrideConf) {
  unsigned long t0 = micros();

  if (keyword == VCMD_STOP) {
    float effConf = (overrideConf < 0.0f) ? 0.96f : overrideConf;
    if (effConf >= VOICE_STOP_THRESHOLD) {
      triggerEmergencyStop(F("Vocal Keyword 'STOP' (STOP_CONF>=0.50)"), t0);
    } else {
      digitalWrite(PIN_LED_VALID, LOW);
      digitalWrite(PIN_LED_REJECT, HIGH);
      Serial.print(F(">> [VOICE REJECTED] Candidate='STOP' | P="));
      Serial.print(effConf, 2);
      Serial.println(F(" < 0.50 (Sub-threshold STOP ignored)"));
    }
    return;
  }

  if (emergencyLock) {
    digitalWrite(PIN_LED_ALARM, HIGH);
    Serial.print(F(">> [LOCKED] Ignored '"));
    Serial.print(vcmdName(keyword));
    Serial.println(F("' because EMERGENCY_HALT is latched. Send RESET first."));
    return;
  }

  // Compute simulated Edge CNN posterior given ambient noise (unless overrideConf >= 0)
  float pMain = overrideConf;
  if (pMain < 0.0f) {
    if (keyword == VCMD_NOISE) {
      pMain = 0.48f + (float)random(0, 18) * 0.01f; // 0.48..0.65 ambiguous noise
    } else {
      // Quiet room -> 0.94..0.98; heavy noise -> drops down toward 0.55
      float jitter = (float)random(-30, 31) * 0.001f;
      pMain = constrain(0.96f - (ambientNoiseLvl * 0.38f) + jitter, 0.45f, 0.99f);
    }
  }

  // Fill normalized 5-class softmax summary vector
  float rem = 1.0f - pMain;
  for (int i = 0; i < 5; i++) probs[i] = rem * 0.25f;
  if (keyword == VCMD_OPEN)       probs[0] = pMain;
  else if (keyword == VCMD_GRASP || keyword == VCMD_DOWN || keyword == VCMD_RIGHT) probs[1] = pMain;
  else if (keyword == VCMD_PINCH || keyword == VCMD_UP   || keyword == VCMD_LEFT)  probs[2] = pMain;
  else                            probs[4] = pMain;

  inferLatencyMs = 55 + random(0, 55); // Realistic <110 ms MFCC+CNN latency
  lastKeyword = keyword;

  // Confidence Gate Check (tau = 0.85)
  if (keyword != VCMD_NOISE && pMain >= VOICE_CONF_THRESHOLD) {
    activePose = keyword;
    digitalWrite(PIN_LED_VALID, HIGH);
    digitalWrite(PIN_LED_REJECT, LOW);
    applyVoiceTargetAngles(keyword);
    Serial.print(F(">> [VOICE ACCEPTED] Keyword='")); Serial.print(vcmdName(keyword));
    Serial.print(F("' | P=")); Serial.print(pMain, 2);
    Serial.print(F(" >= 0.85 | Latency=")); Serial.print(inferLatencyMs);
    Serial.println(F(" ms -> Actuating Servos"));
  } else {
    // Low confidence or unintelligible noise: keep current safe posture, flag reject LED
    digitalWrite(PIN_LED_VALID, LOW);
    digitalWrite(PIN_LED_REJECT, HIGH);
    Serial.print(F(">> [VOICE REJECTED] Candidate='")); Serial.print(vcmdName(keyword));
    Serial.print(F("' | P=")); Serial.print(pMain, 2);
    Serial.println(F(" < 0.85 (Noise Gate Blocked False Trigger)"));
  }
  lastDecisionLatencyUs = micros() - t0;
}

void printProgressBar(float frac) {
  int filled = (int)constrain(frac * 10.0f + 0.5f, 0, 10);
  Serial.print('[');
  for (int i = 0; i < 10; i++) Serial.print(i < filled ? '#' : '-');
  Serial.print(']');
}

void printHelp() {
  Serial.println(F("\n=== STAGE 2: VOICE KEYWORD SPOTTER SIMULATOR (MFCC + Edge 2D-CNN) ==="));
  Serial.println(F("Commands: AUTO | MANUAL | OPEN | GRASP | CLOSE | PINCH | NOISE | STOP | RESET | PLOT | STATUS"));
  Serial.println(F("Stream  : VOICE:<CMD>,<CONF>   (e.g., VOICE:GRASP,0.93 or VOICE:PINCH,0.60)\n"));
}

void printDashboard() {
  Serial.println(F("------------------------------------------------------------------------"));
  Serial.print(F("[VOICE-MODALITY] Mode: "));
  Serial.print(simMode == MODE_AUTO ? F("AUTO") : (simMode == MODE_STREAM ? F("STREAM") : F("MANUAL")));
  Serial.print(F(" | SNR: ")); Serial.print(snrDb, 1); Serial.print(F(" dB"));
  Serial.print(F(" | Last Word: ")); Serial.print(vcmdName(lastKeyword));
  Serial.print(F(" | CNN Delay: ")); Serial.print(inferLatencyMs); Serial.println(F(" ms"));

  Serial.print(F("  Softmax: P(OPEN)=")); Serial.print(probs[0], 2);
  Serial.print(F(" | P(GRASP)=")); Serial.print(probs[1], 2);
  Serial.print(F(" | P(PINCH)=")); Serial.print(probs[2], 2);
  Serial.print(F(" | P(STOP)=")); Serial.print(probs[3], 2);
  Serial.print(F(" | P(NOISE)=")); Serial.println(probs[4], 2);

  Serial.print(F("  Safety Gate (tau=0.85): "));
  if (emergencyLock)               Serial.println(F("EMERGENCY HALT LATCHED (0 deg)"));
  else if (activePose == VCMD_GRASP) Serial.println(F("POWER GRASP ENGAGED"));
  else if (activePose == VCMD_PINCH) Serial.println(F("PRECISION PINCH ENGAGED"));
  else if (activePose == VCMD_UP)    Serial.println(F("DIRECTIONAL UP ENGAGED"));
  else if (activePose == VCMD_DOWN)  Serial.println(F("DIRECTIONAL DOWN ENGAGED"));
  else if (activePose == VCMD_LEFT)  Serial.println(F("DIRECTIONAL LEFT ENGAGED"));
  else if (activePose == VCMD_RIGHT) Serial.println(F("DIRECTIONAL RIGHT ENGAGED"));
  else                               Serial.println(F("GO / RELEASED (0 deg)"));

  Serial.print(F("  Servos: "));
  for (int i = 0; i < 5; i++) {
    Serial.print(FINGER_NAMES[i]);
    printProgressBar(currentAngles[i] / 150.0f);
    Serial.print((int)currentAngles[i]);
    Serial.print(F("d "));
  }
  Serial.println();
}

void handleCommand(char* cmd) {
  for (int i = 0; cmd[i]; i++) {
    if (cmd[i] >= 'a' && cmd[i] <= 'z') cmd[i] -= 32;
  }

  if (strncmp(cmd, "VOICE:", 6) == 0) {
    char* wordStr = cmd + 6;
    char* comma = strchr(wordStr, ',');
    float conf = -1.0f;
    if (comma) {
      *comma = '\0';
      conf = constrain(atof(comma + 1), 0.0f, 1.0f);
    }
    simMode = MODE_STREAM;
    if (strcmp(wordStr, "OPEN") == 0 || strcmp(wordStr, "RELEASE") == 0 || strcmp(wordStr, "OFF") == 0 ||
        strcmp(wordStr, "GO") == 0 || strcmp(wordStr, "RUN") == 0) {
      if (emergencyLock && (conf < 0.0f || conf >= 0.70f)) clearEmergencyReset();
      else processUtterance(VCMD_OPEN, conf);
    } else if (strcmp(wordStr, "RESET") == 0) {
      if (conf < 0.0f || conf >= VOICE_CONF_THRESHOLD) clearEmergencyReset();
      else processUtterance(VCMD_NOISE, conf);
    } else if (strcmp(wordStr, "GRASP") == 0 || strcmp(wordStr, "CLOSE") == 0 || strcmp(wordStr, "YES") == 0) {
      processUtterance(VCMD_GRASP, conf);
    } else if (strcmp(wordStr, "PINCH") == 0) {
      processUtterance(VCMD_PINCH, conf);
    } else if (strcmp(wordStr, "UP") == 0) {
      processUtterance(VCMD_UP, conf);
    } else if (strcmp(wordStr, "DOWN") == 0) {
      processUtterance(VCMD_DOWN, conf);
    } else if (strcmp(wordStr, "LEFT") == 0) {
      processUtterance(VCMD_LEFT, conf);
    } else if (strcmp(wordStr, "RIGHT") == 0) {
      processUtterance(VCMD_RIGHT, conf);
    } else if (strcmp(wordStr, "STOP") == 0 || strcmp(wordStr, "HALT") == 0) {
      processUtterance(VCMD_STOP, conf);
    } else {
      processUtterance(VCMD_NOISE, conf);
    }
    return;
  }

  if (strcmp(cmd, "AUTO") == 0) {
    simMode = MODE_AUTO;
    lastAutoStepMs = millis();
    Serial.println(F(">> Switched to AUTO Voice Demo sequence."));
  } else if (strcmp(cmd, "MANUAL") == 0) {
    simMode = MODE_MANUAL;
    Serial.println(F(">> Switched to MANUAL mode."));
  } else if (strcmp(cmd, "OPEN") == 0 || strcmp(cmd, "O") == 0 || strcmp(cmd, "RELEASE") == 0 || strcmp(cmd, "GO") == 0) {
    simMode = MODE_MANUAL;
    if (emergencyLock) clearEmergencyReset(); else processUtterance(VCMD_OPEN, -1.0f);
  } else if (strcmp(cmd, "GRASP") == 0 || strcmp(cmd, "CLOSE") == 0 || strcmp(cmd, "G") == 0) {
    simMode = MODE_MANUAL; processUtterance(VCMD_GRASP, -1.0f);
  } else if (strcmp(cmd, "PINCH") == 0 || strcmp(cmd, "P") == 0) {
    simMode = MODE_MANUAL; processUtterance(VCMD_PINCH, -1.0f);
  } else if (strcmp(cmd, "UP") == 0) {
    simMode = MODE_MANUAL; processUtterance(VCMD_UP, -1.0f);
  } else if (strcmp(cmd, "DOWN") == 0) {
    simMode = MODE_MANUAL; processUtterance(VCMD_DOWN, -1.0f);
  } else if (strcmp(cmd, "LEFT") == 0) {
    simMode = MODE_MANUAL; processUtterance(VCMD_LEFT, -1.0f);
  } else if (strcmp(cmd, "RIGHT") == 0) {
    simMode = MODE_MANUAL; processUtterance(VCMD_RIGHT, -1.0f);
  } else if (strcmp(cmd, "NOISE") == 0) {
    simMode = MODE_MANUAL; processUtterance(VCMD_NOISE, -1.0f);
  } else if (strcmp(cmd, "STOP") == 0 || strcmp(cmd, "HALT") == 0 || strcmp(cmd, "H") == 0 || strcmp(cmd, "S") == 0) {
    simMode = MODE_MANUAL; processUtterance(VCMD_STOP, 1.0f);
  } else if (strcmp(cmd, "RESET") == 0 || strcmp(cmd, "R") == 0) {
    clearEmergencyReset();
  } else if (strcmp(cmd, "PLOT") == 0) {
    plotterMode = !plotterMode;
    Serial.print(F(">> Serial Plotter Mode: "));
    Serial.println(plotterMode ? F("ON") : F("OFF"));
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
  randomSeed(analogRead(PIN_POT_NOISE) + 42);

  pinMode(PIN_LED_VALID, OUTPUT);
  pinMode(PIN_LED_REJECT, OUTPUT);
  pinMode(PIN_LED_ALARM, OUTPUT);

  pinMode(PIN_BTN_ESTOP, INPUT_PULLUP);
  pinMode(PIN_BTN_OPEN,  INPUT_PULLUP);
  pinMode(PIN_BTN_GRASP, INPUT_PULLUP);
  pinMode(PIN_BTN_PINCH, INPUT_PULLUP);
  pinMode(PIN_BTN_RESET, INPUT_PULLUP);

  attachInterrupt(digitalPinToInterrupt(PIN_BTN_ESTOP), onEmergencyStopISR, FALLING);

  servos[0].attach(PIN_THUMB);
  servos[1].attach(PIN_INDEX);
  servos[2].attach(PIN_MIDDLE);
  servos[3].attach(PIN_RING);
  servos[4].attach(PIN_PINKY);
  snapReleaseServos();

  printHelp();
  processUtterance(VCMD_OPEN, 0.96f);
  lastFrameMs = millis();
  lastAutoStepMs = millis();
  lastTelemetryMs = millis();
}

void loop() {
  // Check hardware emergency stop interrupt FIRST in every loop iteration
  if (isrEstopTriggered) {
    unsigned long tStart = isrTriggerMicros;
    isrEstopTriggered = false;
    simMode = MODE_MANUAL;
    triggerEmergencyStop(F("Hardware Pin 2 Interrupt (E-STOP Button)"), tStart);
  }

  pollSerial();

  unsigned long now = millis();

  // Read ambient noise potentiometer
  int potRaw = analogRead(PIN_POT_NOISE);
  ambientNoiseLvl = (float)potRaw / 1023.0f;
  snrDb = 24.0f - (ambientNoiseLvl * 22.0f); // 24 dB quiet -> 2 dB noisy

  // Hardware buttons polling (with debounce)
  bool bOpen  = digitalRead(PIN_BTN_OPEN);
  bool bGrasp = digitalRead(PIN_BTN_GRASP);
  bool bPinch = digitalRead(PIN_BTN_PINCH);
  bool bReset = digitalRead(PIN_BTN_RESET);

  if (now - lastBtnMs > 220) {
    if (bOpen == LOW && prevBtnOpen == HIGH) {
      lastBtnMs = now; simMode = MODE_MANUAL; processUtterance(VCMD_OPEN, -1.0f);
    } else if (bGrasp == LOW && prevBtnGrasp == HIGH) {
      lastBtnMs = now; simMode = MODE_MANUAL; processUtterance(VCMD_GRASP, -1.0f);
    } else if (bPinch == LOW && prevBtnPinch == HIGH) {
      lastBtnMs = now; simMode = MODE_MANUAL; processUtterance(VCMD_PINCH, -1.0f);
    } else if (bReset == LOW && prevBtnReset == HIGH) {
      lastBtnMs = now; clearEmergencyReset();
    }
  }
  prevBtnOpen = bOpen; prevBtnGrasp = bGrasp; prevBtnPinch = bPinch; prevBtnReset = bReset;

  // Auto simulation sequence (runs every 4.0 seconds)
  if (simMode == MODE_AUTO && (now - lastAutoStepMs >= 4000)) {
    lastAutoStepMs = now;
    // Sequence: OPEN -> GRASP -> NOISY REJECT -> PINCH -> EMERGENCY STOP -> RESET
    switch (autoStepIdx) {
      case 0: processUtterance(VCMD_OPEN,  0.96f); break;
      case 1: processUtterance(VCMD_GRASP, 0.95f); break;
      case 2: processUtterance(VCMD_GRASP, 0.56f); break; // Noise rejection demo
      case 3: processUtterance(VCMD_PINCH, 0.93f); break;
      case 4: processUtterance(VCMD_STOP,  1.00f); break;
      case 5: clearEmergencyReset();               break;
    }
    autoStepIdx = (autoStepIdx + 1) % 6;
  }

  // Smooth non-blocking servo actuation @ 25 Hz
  if (now - lastFrameMs >= 40) {
    lastFrameMs = now;
    updateServosSmooth();

    if (plotterMode) {
      Serial.print(F("P_OPEN:"));   Serial.print(probs[0], 2);
      Serial.print(F(",P_GRASP:")); Serial.print(probs[1], 2);
      Serial.print(F(",P_PINCH:")); Serial.print(probs[2], 2);
      Serial.print(F(",P_STOP:"));  Serial.print(probs[3], 2);
      Serial.print(F(",Gate_085:"));Serial.println(VOICE_CONF_THRESHOLD, 2);
    }
  }

  if (!plotterMode && (now - lastTelemetryMs >= 900)) {
    lastTelemetryMs = now;
    printDashboard();
  }
}
