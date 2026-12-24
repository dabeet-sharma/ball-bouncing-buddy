# Ball Bouncing Buddy — project notes

Dabeet's 4-arm ball balancer/bouncer. Goal now: **balance a ball first, then bounce.**
The mechanical design lives in Fusion 360 on the Mac (project MyBallBouncer, file
"Ball Bouncer Assembly00001"); print files are in ~/Desktop/Projects/MyBallBouncer on the Mac.

## Hardware
- Raspberry Pi 5 (this machine) runs vision + control, talks to the Teensy over USB serial (/dev/ttyACM0).
- Teensy 4.1 generates step pulses. Its code (`bouncer_firmware/bouncer_firmware.ino`) is uploaded from
  the Pi with `./upload_firmware.sh` (or the Mac with Arduino IDE); the Teensy keeps it after unplugging.
- 4× DM542 drivers, 4× NEMA17 17HS15-1684S-PG5 (5:1 planetary, backlash up to 3°), 48 V 10 A PSU.
- Camera: Arducam OV9281 USB, black-and-white, global shutter, 120 fps, under the clear acrylic plate looking UP.
  Its raw image is mirrored left-right compared with the view from above (expected).
- Balls: green/pink table-tennis balls under a white ceiling → the ball looks DARK (dark-ball detection is the default).

## Geometry (mm)
Crank 70, link 65, crank pivot at radius 55 / height 80, plate joints at radius 110 / height 143.25 when level.
Plate 203 × 203 × 6.35 mm acrylic in a PLA frame. Crank horizontal = 0°, + = up.
Mechanical crank range about −30° … +45°. Plate tilt up to ±10° toward an arm, ~±5–6° toward a corner.

## Arms, pins, wiring
Stand at the FRONT (cable side) looking down:

| Arm | Position | STEP → PUL+ | DIR → DIR+ |
|---|---|---|---|
| M1 | front | pin 6 | pin 5 |
| M2 | left  | pin 2 | pin 1 |
| M3 | back  | pin 4 | pin 3 |
| M4 | right | pin 8 | pin 7 |

(front → left → back → right is clockwise seen from above.)
- One Teensy GND → breadboard − rail → each driver's PUL− (PUL− jumpered to DIR−). ENA empty.
- 48 V: PSU V+ red → each driver +V, V− black → each GND (18 AWG).
- Motor wires: black A+, green A−, red B+, blue B−.
- DM542 switches on all 4 (ON = pushed down): SW1 off, SW2 off, SW3 on (2.37 A peak), SW4 off (half idle),
  SW5–8 off/**ON**/off/on = 6400 microsteps for firmware v5 (check it on the driver's label; was off/off/off/on = 25600 up to v4).
  Order matters: upload v5 FIRST, then flip SW6 on all 4 with the 48 V off. Old firmware with the new switches would move 4x too far.
- Power-up: Teensy on USB + program running first, then PSU to the wall. Power-down in reverse.
- Teensy pins are 3.3 V; the DM542 has accepted 3.3 V signals so far. Never feed 5 V into Teensy pins.

## Software (this folder)
- `bouncer_firmware/bouncer_firmware.ino` (v5: 6400 microsteps, faster hits) — Teensy. 6400 × 5 = 32000 steps per output rev. `H` answers `OK home 6400`; the Pi refuses to run otherwise.
  - `M a1 a2 a3 a4` streaming targets (balancing). All motors' speeds are scaled to arrive together.
  - `T ms a1 a2 a3 a4` timed move, cosine profile, queued back to back (bouncing hits).
  - `Z` zero here, `H d` = resting on the towers, cranks d° below horizontal, `S`/`X` stop & clear queue, `?` report.
  - Safety enforced on the Teensy: each motor −20°…+45° (pure lifts may go down to −65°, to and from rest), refuses non-flat poses
    (|(M1+M3)−(M2+M4)| > 2°), streaming 120°/s, timed moves ≤ 460°/s peak, holds if the Pi is silent 0.5 s.
  - `SIGN[]` per motor: set −1 for a motor that turns the wrong way.
- **`python3 buddy.py` is the only program to run.** One window; every key is shown at the bottom and can be clicked.
  - Launch: start screen → guided calibration (horizontal, bottom, back up, top, tilt check) → balance or bounce. `s` on the start
    screen uses the last calibration, `c` redoes the camera setup, `k` calibrates again later. Results: `down_deg`, `motor_max`, `work_lift`.
  - Keys: n balance, m bounce, arrows up/down height (u/j also work), + / - shape size or number of hits, arrows left/right speed,
    0-5 shapes, b start/stop bouncing, 1-4 bounce height 120/200/350/500 mm, a repeat, space pause, h more controls, q quit (goes down).
  - Self start = push, one free bounce, then quick 60 ms hits until it is high enough.
  - Logs every frame to logs/buddy_*.csv (keeps 20); hits, results, tilt and level are in the `note` column.
- `ui.py` — draws the window in a separate process, so it never slows the control loop. BUDDY_SCALE=0.8 makes the window smaller.
- `balance.py` — the machine: settings, plate IK, Teensy link, camera, ball finding (threshold relative to the ceiling `dark_pct`, circle fit
  near where physics predicts the ball), slow moves up from and down to the towers. roll > 0 raises M3 (back), pitch > 0 raises M4 (right).
- `control.py` — balancing physics (predicts through delay and short camera losses, learns true level), gains, resting hold, shape paths
  with per-lap learning (learned_shapes.json). Measured: 85 mm/s² per degree of tilt, about 50 ms delay.
- `bounce.py` — ball in 3D from its size, flight and landing prediction, hit planning, all bounce constants.
- `old_versions/` — the earlier separate programs (balance, bounce, range_finder, bounce_tools, ball_follow) and firmware v4.
- `camera_test.py`, `motor_test/` — first hardware tests. `early_experiments/` — the first camera test (15 Nov 2026) and ball-finding programs (23 Dec).
- Needs: `sudo apt install python3-opencv v4l-utils python3-serial`.

## Rules when changing things
- Never send motor angles that don't come from the plate IK (`plate_to_motors`) — independent arm moves
  twist the plate and break the joints. Keep the Teensy's limits and twist check.
- There are no limit switches: zero is wherever the plate is when `Z` is sent (plate level, cranks horizontal).
  With the 48 V off the arms sag and the plate rests on the motor towers, so programs START THERE: they send `H`, raise all
  4 cranks equally, you confirm the cranks are horizontal, and that becomes zero.
  The way down is measured from that confirmed level (`down_deg`), never from the count on the way up. If the 48 V goes off mid-run, quit and start again from rest.
- Before attaching the plate after any wiring change: run the wiggle with cranks only and check all 4 rise on "lift".
- Teensy code can be compiled and uploaded from the Pi: `./upload_firmware.sh` (`check` = compile only).
  Upload only with the 48 V off, and ask Dabeet first. The copy in this folder is the master; the Mac copy may be older.

## Status (24 Dec 2026)
- All 4 motors work (SIGN = -1), firmware v5 on the Teensy, plate on, ball balances and follows shapes.
- Range: first measured down 40 / top 37; with firmware v5 the bottom reads 54 and the top 41 (24 Dec 05:39). Calibrated at every launch now.
- bounce.py works on the real machine: 100 hits in a row (24 Dec 03:55), median rise 120 mm, landings within 24 mm of the middle.
  Measured: speed out = 0.79 in + 1.80 plate, camera leans (LEAN_X/Y), asked tilt acts at ~35% (315 hits). Learns `bounce_level`, `bounce_extra`.
- buddy.py on the real machine (24 Dec 04:35): self start worked both times, best run 187 hits, at 120 to 200 mm.
- Found in that log: heights read 5.5% too big (HEIGHT_SCALE); steering over-corrected (new STEER_SPEED/STEER_POS, chosen to be
  stable for every fit); the plate's level wanders 1-2 degrees WHILE bouncing and not at rest: lost steps or a slipping crank, not
  yet known which. buddy.py now notes "level moved" after each run. Pen marks across crank and shaft would tell.
- Real run 24 Dec 05:42 (two-window version, firmware v5): 126 hits in a row. Asked 200 mm: median 200; asked 350 mm: median 347 (max 401),
  landing spread 26 mm per axis. 500 mm: only one hit so far. Deader balls may top out near 400 mm.
- One-window buddy.py: opens on the real screen (window must not be placed with moveWindow: the desktop starts at 1920,918).
  Calibration at launch is only tested in simulation so far.
- Version history is in git (tags v1, v2, ...). old_versions/ and logs/ are not in git.
