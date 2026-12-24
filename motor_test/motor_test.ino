// Ball Bouncer - single-motor test for Teensy 4.1 + DM542
// Moves ONE motor's output shaft back and forth by a small angle, slowly.
// Change TEST_MOTOR (1-4) to test each motor in turn.

const int TEST_MOTOR = 1;          // 1, 2, 3 or 4
const float SWING_DEG = 10.0;      // output-shaft swing each way (keep small)
const int STEP_HZ = 6400;          // step rate: 6400 Hz = 1/4 motor rev/s

// Pins from the wiring map: {STEP, DIR}
const int STEP_PIN[4] = {6, 2, 4, 8};
const int DIR_PIN[4]  = {5, 1, 3, 7};

// 25600 microsteps per motor rev x 5:1 gearbox = 128000 per output rev
const long STEPS_PER_OUTPUT_REV = 25600L * 5;

int stepPin, dirPin;
long swingSteps;

void moveSteps(long n, bool forward) {
  digitalWrite(dirPin, forward ? HIGH : LOW);
  delayMicroseconds(10);                       // DIR must settle before steps
  unsigned long halfPeriod = 500000UL / STEP_HZ;
  for (long i = 0; i < n; i++) {
    digitalWrite(stepPin, HIGH);
    delayMicroseconds(halfPeriod);
    digitalWrite(stepPin, LOW);
    delayMicroseconds(halfPeriod);
  }
}

void setup() {
  stepPin = STEP_PIN[TEST_MOTOR - 1];
  dirPin  = DIR_PIN[TEST_MOTOR - 1];
  pinMode(stepPin, OUTPUT);
  pinMode(dirPin, OUTPUT);
  pinMode(LED_BUILTIN, OUTPUT);
  swingSteps = (long)(SWING_DEG / 360.0 * STEPS_PER_OUTPUT_REV);
  delay(2000);                                 // time to switch on 48 V
}

void loop() {
  digitalWrite(LED_BUILTIN, HIGH);
  moveSteps(swingSteps, true);                 // swing one way
  delay(500);
  digitalWrite(LED_BUILTIN, LOW);
  moveSteps(swingSteps, false);                // and back to the start
  delay(1500);
}
