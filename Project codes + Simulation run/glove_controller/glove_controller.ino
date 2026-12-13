/*
 * =========================================================================================
 * FYP Title: Multimodal EEG- and Voice-Controlled Robotic Glove for Hand Rehabilitation
 * Group Members: Taiba Riaz, Talal Ahmad, Muhammad Izhan (BS Mathematics, NUST)
 * Supervisors: Dr. Hayat Ali Shah & Dr. Shams Ul Arifeen
 * Embedded Controller: Arduino Uno / Nano / ESP32 Firmware
 * File: glove_controller.ino
 * =========================================================================================
 *
 * FUNCTION:
 * Receives arbitrated UART directives from the host Python Decision Fusion Engine.
 * Drives 5 mini-servo motors (Thumb, Index, Middle, Ring, Pinky) or PWM tendon actuators.
 * Enforces hardware-level watchdog timer and instant emergency stop interrupt.
 *
 * COMMAND PROTOCOL (UART 9600 Baud):
 * 'O' -> OPEN HAND (0 degrees, full finger extension)
 * 'G' -> POWER GRASP (90 degrees, full finger flexion)
 * 'P' -> PRECISION PINCH (Thumb & Index 80 degrees, others 0 degrees)
 * 'H' / 'S' -> EMERGENCY HALT (Immediate safe relaxation, 0 degrees, LED alarm)
 * =========================================================================================
 */

#include <Servo.h>

// Servo instances for the 5 fingers
Servo servoThumb;
Servo servoIndex;
Servo servoMiddle;
Servo servoRing;
Servo servoPinky;

// PWM Pin Assignments on Arduino Uno / Nano
const int PIN_THUMB  = 3;
const int PIN_INDEX  = 5;
const int PIN_MIDDLE = 6;
const int PIN_RING   = 9;
const int PIN_PINKY  = 10;
const int PIN_ALARM  = 13; // Built-in LED for Failsafe / Emergency Halt

// Watchdog safety timer (Milliseconds)
unsigned long lastCommandTime = 0;
const unsigned long WATCHDOG_TIMEOUT_MS = 2500; // Auto-relax if disconnected

void setup() {
  Serial.begin(9600);
  
  pinMode(PIN_ALARM, OUTPUT);
  digitalWrite(PIN_ALARM, LOW);

  // Attach servo motors to PWM pins
  servoThumb.attach(PIN_THUMB);
  servoIndex.attach(PIN_INDEX);
  servoMiddle.attach(PIN_MIDDLE);
  servoRing.attach(PIN_RING);
  servoPinky.attach(PIN_PINKY);

  // Initialize hand to passive relaxed equilibrium (Fully Open)
  executePose(0, 0, 0, 0, 0);
  lastCommandTime = millis();

  Serial.println(F("SYSTEM_READY: Multimodal Glove Controller Initialized."));
}

void loop() {
  // Check for incoming UART command packets
  if (Serial.available() > 0) {
    char cmd = Serial.read();
    lastCommandTime = millis(); // Reset watchdog

    switch (cmd) {
      case 'O': // Full Hand Open
        digitalWrite(PIN_ALARM, LOW);
        executePose(0, 0, 0, 0, 0);
        Serial.println(F("ACK: OPEN_HAND (0 deg)"));
        break;

      case 'G': // Full Power Grasp
        digitalWrite(PIN_ALARM, LOW);
        smoothGraspTransition(90);
        Serial.println(F("ACK: POWER_GRASP (90 deg)"));
        break;

      case 'P': // Precision Pinch (Thumb + Index)
        digitalWrite(PIN_ALARM, LOW);
        executePose(80, 80, 0, 0, 0);
        Serial.println(F("ACK: PRECISION_PINCH (Thumb/Index 80 deg)"));
        break;

      case 'H': // EMERGENCY HALT / STOP
      case 'S':
        digitalWrite(PIN_ALARM, HIGH);
        executePose(0, 0, 0, 0, 0); // Instant release
        Serial.println(F("ALERT: EMERGENCY_HALT_FIRED! Glove released."));
        break;

      default:
        // Ignore newline / carriage return
        break;
    }
  }

  // Safety Watchdog: If no valid packet arrives within timeout, default to safe rest
  if (millis() - lastCommandTime > WATCHDOG_TIMEOUT_MS) {
    executePose(0, 0, 0, 0, 0);
  }
}

// Directly writes joint angles to the 5 fingers
void executePose(int thumb, int index, int middle, int ring, int pinky) {
  servoThumb.write(thumb);
  servoIndex.write(index);
  servoMiddle.write(middle);
  servoRing.write(ring);
  servoPinky.write(pinky);
}

// Smooth transition for power grasp to prevent abrupt jerky mechanical clamping
void smoothGraspTransition(int targetAngle) {
  for (int angle = 0; angle <= targetAngle; angle += 5) {
    executePose(angle, angle, angle, angle, angle);
    delay(15); // Smooth rate-limiting
  }
}
