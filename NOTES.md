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
- `bouncer_firmware/bouncer_firmware.ino` (v5.1: 6400 microsteps, long DIR wait) — Teensy. 6400 × 5 = 32000 steps per output rev. `H` answers `OK home 6400`; the Pi refuses to run otherwise.
  - `M a1 a2 a3 a4` streaming targets (balancing). All motors' speeds are scaled to arrive together.
  - `T ms a1 a2 a3 a4` timed move, cosine profile, queued back to back (bouncing hits).
  - `Z` zero here, `H d` = resting on the towers, cranks d° below horizontal, `S`/`X` stop & clear queue, `?` report.
  - Safety enforced on the Teensy: each motor −20°…+45° (pure lifts may go down to −65°, to and from rest), refuses non-flat poses
    (|(M1+M3)−(M2+M4)| > 2°), streaming 120°/s, timed moves ≤ 460°/s peak, holds if the Pi is silent 0.5 s.
  - `SIGN[]` per motor: set −1 for a motor that turns the wrong way.
- **`python3 buddy.py` is the only program to run.** One window with sliders, switches and buttons; keys work too (listed in Settings).
  - Launch: nothing switched off since the last clean finish (Teensy still at `parked`) → Start, no calibration. Teensy restarted or 48 V was off →
    "Set zero": only confirm horizontal, `down_deg` and `motor_max` are reused. Full calibration only the first time or on request.
  - All limits count from the confirmed horizontal (down to 65 degrees), never from where the plate was at startup.
  - Calibration is one fixed screen: arrows, angle and main button never move; Stop takes the place of "Yes, continue" while the arms move by themselves.
    `jog` glides after the arrows, never more than 2 steps behind, and ignores "Yes" for the first 0.7 s (a late click on Stop).
  - Straighten a crooked plate: quit, 48 V off (arms rest on the towers) and on, then "Set zero".
  - Bounce height: any mm from 80 to 300 (slider, - / + = 1 mm, arrows up/down = 10 mm, left/right = 1 mm, 1-4 = 120/200/250/300).
  - Balance: 0-5 shapes, or click on the picture and the ball goes there. Space pause, b start/stop, n/m mode, a repeat, h settings, F11, q quit.
  - Self start = push, one free bounce, then quick 60 ms hits until it is high enough.
  - Logs every frame to logs/buddy_*.csv (keeps 20); hits, results, tilt and level are in the `note` column.
- `ui.py` — the window (PyQt5, font Inter), in a separate process, so it never slows the control loop. It sends keys, or ("set", name, value),
  which `Buddy.set` checks and limits. Tall and wide layouts, the main buttons always in one row at the bottom (`dock`).
  Colours: ink blue, and one pair per mode in `self.hot` (sea green to blue = balance, orange to pink = bounce); red only for Stop. BUDDY_SCALE=0.8 makes the window smaller.
- `balance.py` — the machine: settings, plate IK, Teensy link, camera, ball finding (threshold relative to the ceiling `dark_pct`, circle fit
  near where physics predicts the ball), slow moves up from and down to the towers. roll > 0 raises M3 (back), pitch > 0 raises M4 (right).
- `control.py` — balancing physics (predicts through delay and short camera losses, learns true level), gains, resting hold, shape paths
  with per-lap learning (learned_shapes.json). Measured: 85 mm/s² per degree of tilt, about 50 ms delay.
- `bounce.py` — ball in 3D from its size, flight and landing prediction, hit planning, all bounce constants.
- `old_versions/` — the earlier separate programs (balance, bounce, range_finder, bounce_tools, ball_follow) and firmware v4.
- `camera_test.py`, `motor_test/` — first hardware tests. `early_experiments/` — the first camera test (15 Nov 2026) and ball-finding programs (23 Dec).
- Needs: `sudo apt install python3-opencv python3-pyqt5 python3-serial fonts-inter v4l-utils`.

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
  Measured: speed out = 0.79 in + 1.80 plate, camera leans (LEAN_X/Y), asked tilt acts at ~35% (315 hits). Learns `bounce_level`, `bounce_push`.
- buddy.py on the real machine (24 Dec 04:35): self start worked both times, best run 187 hits, at 120 to 200 mm.
- Found in that log: heights read 5.5% too big (HEIGHT_SCALE); steering over-corrected (new STEER_SPEED/STEER_POS, chosen to be
  stable for every fit); the plate's level wanders 1-2 degrees WHILE bouncing and not at rest: lost steps or a slipping crank, not
  yet known which. buddy.py now notes "level moved" after each run. Pen marks across crank and shaft would tell.
- Real run 24 Dec 05:42 (two-window version, firmware v5): 126 hits in a row. Asked 200 mm: median 200; asked 350 mm: median 347 (max 401),
  landing spread 26 mm per axis. 500 mm: only one hit so far. Deader balls may top out near 400 mm.
- Real run 24 Dec 06:29 (calibration at launch works on the real machine): record 191 hits; asked 200 mm: median 203.
- THE PLATE SANK AND GOT CROOKED while running (up to 40 mm in 12 min, 24 Dec 09:44 log; seen in the size of the resting ball). Only while moving,
  only downwards, about 1 microstep per up/down cycle. Most likely cause: firmware v5 waited only 8 us after a DIR change, too short for the driver
  input at 3.3 V. Replaying the logs with a slow DIR input gives the same loss (5.6 deg against 5.9 real). Firmware v5.1 waits 100 us (simulated: no loss).
  If it still sinks with v5.1: look for a slipping crank (pen lines), or drive the DM542 inputs with 5 V through a 74HCT245.
- Safety net on the Pi: `check_height` measures the real plate height from the resting ball; the way down is shortened by what was lost.
- Landings were 9 mm to the right (M4) on average at every height: `bounce_aim` learns and corrects that.
- Real run 24 Dec 09:44: 150 of 150 hits twice (about 220 and 255 mm), new window and "Set zero" work on the real machine.
- Real run 24 Dec 10:23 with firmware v5.1: THE SINKING IS GONE (resting ball 151.6 mm at 147 s, 151.7 mm at 585 s). 149 hits at 298 mm, 150 of 150 at 250 mm.
- In that log 29 of 314 pushes (goal 250 to 298) were skipped: the curve check (8 mm) rejected them, because the ball's size is noisy high up.
  The push now accepts 14 mm (ROUGH), learning still 8 (CLEAN). Weighting far sightings less was tried: worse timing. Works on the real machine, see below.
- Real run 24 Dec 10:56: RECORD 500 of 500 hits (84 to 300 mm), 100 of 100 at 250 mm; one run lost after 70 at 300 mm. Skipped pushes 3 of 408 (was 29 of 314),
  landings on average within 5 mm of the middle at 250 and 300 mm, no sinking. So ROUGH and `bounce_aim` work on the real machine.
- Real run 24 Dec 12:42 (v16): 488 hits, then lost at 299 mm; 90 at 300 mm; 8 of 379 high pushes skipped; circles at speed 1.9 smooth from the start. No sinking.
  FALSE sinking alarm of 16 mm: the ball's outline was poor (visible 0.7) at first, so it looked smaller. The way down was 13 degrees too short and
  `parked` stayed empty. `check_height` now needs visible > 0.8 (replayed on 4 logs: false alarm gone, the real 41 mm of 09:44 still found).
  `bounce_aim` stood at its limit of 20 mm with 8 mm left over: limit now 40 (AIM_MAX).
- Frame rate fell to 15-25 fps while no ball was seen (the search took 42-56 ms per picture). `NewBall` spreads it over several pictures: about 5 ms each.
- The saved bottom (`down_deg` 30, measured 24 Dec 10:23) was too high: the plate stopped above the towers. At the end of a run the app now asks
  "Does the plate rest on the towers?" once, saves the corrected bottom and sets `bottom_seen`. Until then every start asks for zero.
- Real run 24 Dec 13:27 (11 min): 118 fps without a ball, longest gap 19 ms, bottom saved as 55 degrees, no sinking (ball 68.5 px at 63 s and at 634 s).
  500 of 500 hits at 225 to 250 mm; at 300 mm lost after 201, rises 173 to 723 mm, hits alternating between 174 and 480 mm/s.
- Why: the landing speed came from the ball's size, which is 100 to 300 mm/s off high up. Replaying 1823 hits: the time in the air since the last
  contact (`speed_in`, `with_speed`) predicts the next bounce 2.5x better at 300 mm (85 against 211 mm/s), and the extra push becomes nearly the same
  everywhere (-8 to -34, new key `bounce_push`, starts at -20). Bounciness (0.05) and push (0.10) are learned more slowly now, the first hits faster.
  Simulated with the same camera error: rises at 300 mm spread 16 mm instead of 50. Real machine: see 14:48. Sideways aim was already good to 1 mm.
- The plate leans 2.5 degrees right after "Set zero" (back and left too high, since the 10:23 run). `crooked_start` remembers that, so the app now tells a
  leaning table (or crank) from arms that moved during a run.
- A big fast shape on a leaning plate needs more than the 6 degrees there are: `wait_for` slows the shape down (`pace`) when the ball falls behind.
  On a level plate it never acts (3000 simulated starts); at 3 degrees lean the circle error halves.
- Quitting during a hit now lets the hit finish (stopping dead loses steps). Settings are written to a new file and swapped in.
- Real run 24 Dec 14:48 with the new landing speed: 500 of 500 (81 to 300 mm), 172 of them at 300 mm: median 302, spread 32 mm (was 61), 217 to 358 mm
  (was 173 to 723), hits 225 to 453 mm/s (was 20 to 480). One push of 500 skipped. The plate is level now (0.1 degrees at the start, was 2.5).
- Steering: landings zig-zag a little (next one -0.4 of this one). STEER_POS 2.1 -> 1.8 is slightly better in all 5 logs, both axes. That is the limit:
  every bounce scatters about 45 mm/s sideways = 22 mm at 300 mm, spread is 23. Less scatter needs mechanics (stiffer plate, less gear play) or a better ball.
- The ball got lost in a star of 55 mm with the plate at height 0 to 10: the picture is only +-51 mm high there. Shapes now shrink to what the camera sees
  (`room`, `full`, VIEW_MARGIN) and grow back when the plate goes up.
- Real run 24 Dec 15:26 (v17): 500 of 500, 495 of them at 300 mm: median 302, spread 25 mm, 199 to 378 mm. Before that 255 hits (stopped by hand), and 16.
  At the end the ball almost fell off (85 mm from the middle): balancing took over while it was still 330 mm high.
- v18, soft landing (`land_softly`): goal reached, Stop, Pause, Balance or Quit during a run keeps hitting and steering, every bounce 0.62 of the last
  (`SOFTER`), until the ball hops less than 45 mm (`LOW_HOP`, 4 s at most). Only then `then` = balance / pause / quit happens, 0.8 s later. Those hits are
  "soft" in the log and don't count. While it still hops the tilt is limited (`HOP_TILT`). Pause in bounce mode keeps balancing the ball.
- Real run 24 Dec 17:40 (soft landing on the real machine): hop at the handover 7 to 31 mm, at most 24 mm from the middle after it (was 330 and 85 mm).
  100 of 100 at 200 mm, 188 at 250 to 300 mm (stopped by hand). Two runs went wrong (69 and 100 hits, 353 to 404 s): the camera missed the ball around a hit
  and the search of the whole picture (25 to 40 ms each) failed for up to 0.35 s, or took something else for the ball (618 mm high). Why it was missed is not known.
- Fix: `Buddy.guess` says from the curve and the last hit where the ball must be; `Eye.look` looks there first and refuses what can't be the ball (`fits`).
  Nothing is learned from a bounce with an impossible bounciness. Simulated only (`blind=.35 hfail=.9`, 3 runs): old lost the ball 3 times, new never.
- Real run 24 Dec 18:09 (v18 with `guess`): 114 hits (stopped by hand), 109 at 300 mm: median 302, spread 16 mm (261 to 337), the steadiest so far. Longest time
  without the ball 94 ms (was 350), no impossible heights, no gap over 20 ms. Handover at 38 mm, then at most 15 mm from the middle. Level moved 1.5 degrees.
- Real run 24 Dec 21:48 (v18, 6.8 min): 200 of 200 (goal reached), raised from 120 to 240 mm during the run. Asked 200 mm: median 208 (34 hits); 230: 241 (22);
  240: 256 (58), spread 24 mm, so a little too high. Soft landing 5 hops, last one 48 mm. Then circle, star, figure 8 and triangle at 54 mm. Level moved 1.3 degrees.
  Camera gaps up to 82 ms around 122 to 126 s (during the circle); cause not known. `bounce_aim` y went to 28 (limit 40). `parked` stayed empty: set zero next time.
- Simulator: use `nolearn=1` for shapes (the real machine's corrections don't fit it).
- Circles (24 Dec logs, size 55): at speed 1.9 the ball's speed varies about 9%, at speed 1.0 20 to 36%, in v12 as well as now. Slow circles wobble once per
  turn of the ball (126 mm): probably a ball that is heavier on one side. The app used to go back to speed 1.0 at every start; now it remembers
  `shape_speed` and `shape_size`. Tried in simulation and dropped (sometimes lost the ball): cancelling that push, a slower start, gliding corrections.
- Top height: at full push (480 mm/s) every hit, asked 500 mm gave median 363, max 400 (24 Dec 09:44, 6 hits). 500 needs roughly 590 mm/s.
- Fixed after that log (simulated with a 3.4 degree crooked plate): steering keeps its own 4 degrees on top of the
  level (TILT_TOTAL 6), LEVEL_MAX 4.5, new ball caught faster, heights judged by the goal at the time of the hit, extra push remembered
  per height (`bounce_push`), a warning when the plate is more than 2.5 degrees off.
- The window must not be placed with move(): the desktop starts at 1920,918 and the screen is upright, 1024 x 1280.
- Version history is in git (tags v1, v2, ...). old_versions/ and logs/ are not in git.
