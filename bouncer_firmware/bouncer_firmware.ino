// Ball Bouncer - Teensy 4.1 firmware v5.1 (6400 microsteps, no lost steps at direction changes)
// Two ways to move, both keep all 4 motors together so the plate never twists:
//
//   STREAMING (balancing):  M a1 a2 a3 a4
//     Chase these targets. Speeds are scaled so all motors arrive together.
//
//   TIMED (bouncing):       T ms a1 a2 a3 a4
//     Arrive at these angles in EXACTLY ms milliseconds, smooth start and stop
//     (cosine profile). Timed moves queue up and run back
//     to back, e.g. "up in 60 ms" then "down in 120 ms" = one hit.
//
// Other commands:
//   X   clear the timed queue and hold      Z   this position is zero
//   S   stop and hold                       ?   report:  A a1 a2 a3 a4 queue
//   H d the plate is resting on the towers: all cranks are d degrees BELOW horizontal
//
// Safety (always applied): per-motor angle limits, flat-plate ("twist") check,
// speed limits, and hold if the Pi goes quiet in streaming mode.
// Replies: OK ..., ERR limit / twist / fast / full / format, HOLD timeout, DONE (queue finished)

#include <IntervalTimer.h>

// ---- wiring ----
const int STEP_PIN[4] = {6, 2, 4, 8};   // M1 front, M2 left, M3 back, M4 right
const int DIR_PIN[4]  = {5, 1, 3, 7};
const int SIGN[4]     = {-1, -1, -1, -1};   // all 4 motors turned the wrong way with +1 (24 Dec 2026)

// ---- safety limits ----
const float MIN_DEG       = -20.0f;
const float MAX_DEG       =  45.0f;     // the Pi uses a lower limit, measured by the calibration
const float REST_MIN_DEG  = -65.0f;     // below MIN_DEG only pure lifts (all 4 equal), to and from rest
const float LIFT_SPREAD   =   0.3f;     // 'equal' means within this many degrees
const float TWIST_MAX     =   2.0f;     // |(M1+M3)-(M2+M4)|, degrees
const float VMAX_DEG_S    = 120.0f;     // streaming top speed
const float ACC_DEG_S2    = 1500.0f;    // streaming acceleration
const float TIMED_VMAX    = 460.0f;     // timed moves: peak speed allowed, degrees/s
const uint32_t TIMEOUT_MS = 500;

// v5: drivers at 6400 microsteps (DM542: SW5 off, SW6 ON, SW7 off, SW8 on). 4x fewer pulses, so fast hits stay far
// below what the drivers can follow. MUST match the switches: with 25600 set, the arms only move a quarter.
const float STEPS_PER_DEG = 6400.0f * 5.0f / 360.0f;    // 88.9 steps per output degree
const uint32_t TICK_US = 4;                             // 250 kHz timer -> up to 125k steps/s
const float VMAX = VMAX_DEG_S * STEPS_PER_DEG * TICK_US * 1e-6f;
const float ACC  = ACC_DEG_S2 * STEPS_PER_DEG * TICK_US * 1e-6f * TICK_US * 1e-6f;
const float PACE = 2.0f;                // streaming: spread each move over 2x the time between commands,
                                        // so the motors glide instead of stopping between commands
// v5.1: long waits around a direction change. With 8 us about one microstep was lost at every change, always
// downwards: the plate sank up to 40 mm in 12 minutes (logs of 24 Dec). The motors stand still then, so it costs nothing.
const int DIR_WAIT_TICKS = 25;          // DIR change -> wait 100 us before stepping (the driver's DIR input is slow at 3.3 V)
const int DIR_HOLD_TICKS = 10;          // last step -> wait 40 us before changing DIR
const int PULSE_TICKS = 2;              // a pulse is 8 us high, then at least 8 us low (up to 62k steps/s; hits need 41k)

// ---- state ----
volatile long  posSteps[4] = {0, 0, 0, 0};
volatile long  tgtSteps[4] = {0, 0, 0, 0};    // streaming target / end of current timed move
volatile float vel[4]      = {0, 0, 0, 0};
volatile float frac[4]     = {0, 0, 0, 0};
volatile uint8_t pulse[4] = {0, 0, 0, 0};       // ticks until the next pulse may start
volatile uint8_t hold[4]  = {0, 0, 0, 0};       // ticks until DIR may change
volatile bool  dirFwd[4]   = {true, true, true, true};
volatile uint8_t dirWait[4]= {0, 0, 0, 0};

struct TimedMove { uint32_t ticks; long end[4]; };
const int QMAX = 8;
volatile TimedMove q[QMAX];
volatile int qHead = 0, qLen = 0;
volatile bool timedActive = false;
volatile uint32_t tk = 0, tN = 0;
volatile long tStart[4], tDelta[4];
volatile bool doneFlag = false;

IntervalTimer stepTimer;
uint32_t lastCmdMs = 0;
uint32_t lastMUs = 0;                   // time of the last M command
float    cmdGapUs = 10000.0f;           // smoothed time between M commands
volatile int32_t paceLeft = 0;          // ticks left to reach the streaming target

// one step toward 'want' if needed; returns nothing
inline void stepToward(int i, long want) {
  long e = want - posSteps[i];
  if (e == 0) return;
  bool fwd = e > 0;
  if (fwd != dirFwd[i]) {
    if (hold[i]) return;
    dirFwd[i] = fwd;
    digitalWriteFast(DIR_PIN[i], (fwd == (SIGN[i] > 0)) ? HIGH : LOW);
    dirWait[i] = DIR_WAIT_TICKS;
    return;
  }
  if (dirWait[i]) return;
  digitalWriteFast(STEP_PIN[i], HIGH);
  pulse[i] = 2 * PULSE_TICKS;
  hold[i] = DIR_HOLD_TICKS;
  posSteps[i] += fwd ? 1 : -1;
}

void startNextTimed() {
  volatile TimedMove &m = q[qHead];
  qHead = (qHead + 1) % QMAX; qLen--;
  for (int i = 0; i < 4; i++) {
    tStart[i] = tgtSteps[i];            // start from where the last move ended
    tDelta[i] = m.end[i] - tgtSteps[i];
    tgtSteps[i] = m.end[i];
    vel[i] = 0; frac[i] = 0;
  }
  tN = m.ticks; tk = 0; timedActive = true;
}

void stepISR() {
  for (int i = 0; i < 4; i++) {
    if (pulse[i] && --pulse[i] == PULSE_TICKS) digitalWriteFast(STEP_PIN[i], LOW);
    if (dirWait[i]) dirWait[i]--;
    if (hold[i]) hold[i]--;
  }

  if (timedActive || qLen > 0) {
    // ---------- TIMED: everyone follows the same cosine clock ----------
    if (!timedActive) startNextTimed();
    tk++;
    float s = (tk >= tN) ? 1.0f : 0.5f - 0.5f * cosf(3.14159265f * (float)tk / (float)tN);
    for (int i = 0; i < 4; i++) {
      if (pulse[i]) continue;           // the last pulse is not finished
      stepToward(i, tStart[i] + lroundf(s * (float)tDelta[i]));
    }
    if (tk >= tN) {
      bool caught = true;
      for (int i = 0; i < 4; i++) if (posSteps[i] != tgtSteps[i]) caught = false;
      if (caught) { timedActive = false; if (qLen == 0) doneFlag = true; }
    }
    return;
  }

  // ---------- STREAMING: scale speeds so all motors arrive together ----------
  float err[4], T = 0.0f;
  for (int i = 0; i < 4; i++) {
    err[i] = (float)(tgtSteps[i] - posSteps[i]);
    float a = fabsf(err[i]);
    if (a >= 1.0f) T = fmaxf(T, a / fminf(VMAX, sqrtf(2.0f * ACC * a)));
  }
  if (paceLeft > 0) { if (T > 0.0f) T = fmaxf(T, (float)paceLeft); paceLeft--; }
  for (int i = 0; i < 4; i++) {
    if (T <= 0.0f && fabsf(vel[i]) < 0.02f) { vel[i] = 0; frac[i] = 0; continue; }
    float vWant = (T > 0.0f) ? err[i] / T : 0.0f;
    float v = vel[i];
    if (vWant > v) v = fminf(vWant, v + ACC); else v = fmaxf(vWant, v - ACC);
    v = fmaxf(-0.2f, fminf(0.2f, v));
    vel[i] = v;
    frac[i] += v;
    if (!pulse[i] && (frac[i] >= 1.0f || frac[i] <= -1.0f)) {
      bool fwd = frac[i] > 0;
      long before = posSteps[i];
      stepToward(i, before + (fwd ? 1 : -1));
      if (posSteps[i] != before) frac[i] += fwd ? -1.0f : 1.0f;
    }
  }
}

bool parse4(char *s, float a[4]) { return sscanf(s, "%f %f %f %f", &a[0], &a[1], &a[2], &a[3]) == 4; }

const char* checkPose(float a[4]) {
  float lo = a[0], hi = a[0];
  for (int i = 1; i < 4; i++) { lo = fminf(lo, a[i]); hi = fmaxf(hi, a[i]); }
  float floorDeg = (hi - lo <= LIFT_SPREAD) ? REST_MIN_DEG : MIN_DEG;
  for (int i = 0; i < 4; i++) if (!(a[i] >= floorDeg && a[i] <= MAX_DEG)) return "ERR limit";
  if (fabsf((a[0] + a[2]) - (a[1] + a[3])) > TWIST_MAX) return "ERR twist";
  return 0;
}

void clearQueueAndHold() {
  noInterrupts();
  qLen = 0; timedActive = false;
  for (int i = 0; i < 4; i++) { tgtSteps[i] = posSteps[i]; vel[i] = 0; frac[i] = 0; }
  interrupts();
}

void report() {
  Serial.print("A");
  for (int i = 0; i < 4; i++) { Serial.print(' '); Serial.print(posSteps[i] / STEPS_PER_DEG, 2); }
  Serial.print(' '); Serial.println(qLen + (timedActive ? 1 : 0));
}

char line[96];
int lineLen = 0;

void handleLine(char *s) {
  float a[4];
  if (s[0] == 'M') {
    if (!parse4(s + 1, a)) { Serial.println("ERR format"); return; }
    const char *e = checkPose(a); if (e) { Serial.println(e); return; }
    uint32_t nowUs = micros(), gap = nowUs - lastMUs;
    lastMUs = nowUs;
    if (gap > 2000 && gap < 40000) cmdGapUs += 0.2f * ((float)gap - cmdGapUs);
    noInterrupts();
    paceLeft = (int32_t)(PACE * cmdGapUs / TICK_US);
    qLen = 0; timedActive = false;                       // streaming cancels timed moves
    for (int i = 0; i < 4; i++) tgtSteps[i] = lroundf(a[i] * STEPS_PER_DEG);
    interrupts();
    lastCmdMs = millis();
  } else if (s[0] == 'T') {
    float ms;
    if (sscanf(s + 1, "%f %f %f %f %f", &ms, &a[0], &a[1], &a[2], &a[3]) != 5 || ms < 5 || ms > 5000) {
      Serial.println("ERR format"); return;
    }
    const char *e = checkPose(a); if (e) { Serial.println(e); return; }
    // the move starts where the queue will end
    long from[4];
    noInterrupts();
    if (qLen > 0) { int last = (qHead + qLen - 1) % QMAX; for (int i = 0; i < 4; i++) from[i] = q[last].end[i]; }
    else for (int i = 0; i < 4; i++) from[i] = timedActive ? tgtSteps[i] : posSteps[i];
    interrupts();
    float worst = 0;
    long end[4];
    for (int i = 0; i < 4; i++) {
      end[i] = lroundf(a[i] * STEPS_PER_DEG);
      worst = fmaxf(worst, fabsf((float)(end[i] - from[i])));
    }
    float peakDegS = 3.14159265f * (worst / STEPS_PER_DEG) / (2.0f * ms * 1e-3f);   // cosine peak speed
    if (peakDegS > TIMED_VMAX) { Serial.println("ERR fast"); return; }
    if (qLen >= QMAX) { Serial.println("ERR full"); return; }
    noInterrupts();
    if (qLen == 0 && !timedActive) for (int i = 0; i < 4; i++) tgtSteps[i] = posSteps[i];
    int slot = (qHead + qLen) % QMAX;
    q[slot].ticks = (uint32_t)(ms * 1000.0f / TICK_US);
    for (int i = 0; i < 4; i++) q[slot].end[i] = end[i];
    qLen++;
    interrupts();
    lastCmdMs = millis();
    Serial.println("OK T");
  } else if (s[0] == 'X' || s[0] == 'S') {
    clearQueueAndHold(); Serial.println("OK stop");
  } else if (s[0] == 'Z') {
    noInterrupts();
    qLen = 0; timedActive = false;
    for (int i = 0; i < 4; i++) { posSteps[i] = 0; tgtSteps[i] = 0; vel[i] = 0; frac[i] = 0; }
    interrupts();
    Serial.println("OK zero");
  } else if (s[0] == 'H') {
    float d;
    if (sscanf(s + 1, "%f", &d) != 1 || !(d >= 0 && d <= -REST_MIN_DEG)) { Serial.println("ERR format"); return; }
    long p = lroundf(-d * STEPS_PER_DEG);
    noInterrupts();
    qLen = 0; timedActive = false; paceLeft = 0;
    for (int i = 0; i < 4; i++) { posSteps[i] = p; tgtSteps[i] = p; vel[i] = 0; frac[i] = 0; }
    interrupts();
    Serial.println("OK home 6400");           // the Pi checks this number
  } else if (s[0] == '?') {
    report();
  }
}

void setup() {
  for (int i = 0; i < 4; i++) {
    pinMode(STEP_PIN[i], OUTPUT);
    pinMode(DIR_PIN[i], OUTPUT);
    digitalWriteFast(STEP_PIN[i], LOW);
    digitalWriteFast(DIR_PIN[i], SIGN[i] > 0 ? HIGH : LOW);
  }
  pinMode(LED_BUILTIN, OUTPUT);
  Serial.begin(115200);
  stepTimer.begin(stepISR, TICK_US);
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (lineLen > 0) { line[lineLen] = 0; handleLine(line); lineLen = 0; }
    } else if (lineLen < (int)sizeof(line) - 1) line[lineLen++] = c;
  }
  if (doneFlag) { doneFlag = false; Serial.println("DONE"); }
  bool busy = timedActive || qLen > 0;
  if (!busy && lastCmdMs && millis() - lastCmdMs > TIMEOUT_MS) {
    clearQueueAndHold(); lastCmdMs = 0; Serial.println("HOLD timeout");
  }
  digitalWriteFast(LED_BUILTIN, (busy || (lastCmdMs && millis() - lastCmdMs < 100)) ? HIGH : LOW);
}
