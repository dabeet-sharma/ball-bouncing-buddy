# Ball Bouncing Buddy

A four-arm robot that balances a table-tennis ball on a clear plate, rolls it along shapes, and **bounces it in the air up to 300 mm**. One camera looks up through the plate to see the ball.

<p align="center">
  <img src="docs/bounce_side.gif" width="30%" alt="Bouncing the ball on the finished machine">
  <img src="docs/bounce_closeup.gif" width="30%" alt="Bouncing, close-up">
  <img src="docs/balance_side.gif" width="30%" alt="Balancing the ball">
</p>

<p align="center">
  <b>500 bounces in a row</b> &nbsp;·&nbsp; <b>300 mm high</b> &nbsp;·&nbsp; <b>120 fps vision</b> &nbsp;·&nbsp; <b>starts by itself</b> &nbsp;·&nbsp; <b>circle, square, triangle, star, figure 8</b>
</p>

**Contents:** [What it can do](#what-it-can-do) · [How it works](#how-it-works) · [How it got here](#how-it-got-here) · [Build your own](#build-your-own) · [The code](#the-code) · [Versions](#versions)

---

## What it can do

<table>
<tr>
<td width="55%">

| | Result on the real machine |
|---|---|
| Longest run | **500 bounces in a row**, nearly all at 300 mm (it stops at 500) |
| Asked for 200 mm | median 200 mm over 77 bounces |
| Asked for 300 mm | median 302 mm, typical spread 25 mm, over 495 bounces |
| Starting | pops the ball off the plate and starts bouncing by itself |
| Balancing | holds the ball still, or rolls it to any point you click |
| Shapes | circle, square, triangle, star, figure 8 |

The height slider goes up to 300 mm. Much above that the plate cannot push hard enough to be reliable.

</td>
<td width="45%"><img src="docs/machine.jpg" alt="Ball Bouncing Buddy"></td>
</tr>
</table>

## How it works

1. **See.** A 120 fps global-shutter camera looks up through the acrylic plate. The ball's position in the picture gives x and y, and its size gives the height. Its landing speed comes from its time in the air, which stays exact even high up.
2. **Predict.** In the air only gravity and a little drag act on the ball, so a few pictures are enough to know when and where it will land.
3. **Hit.** All four arms make one smooth cosine move that is fastest exactly at the moment of contact. A small tilt sends the ball back to the middle.
4. **Learn.** After every bounce it corrects its idea of the ball's bounciness, how hard to hit, and which way is truly level.

When balancing, a physics model carries on through camera delay and the short moments when the ball is hidden. Shapes get more accurate every lap, because repeating errors are corrected.

<p align="center">
  <img src="docs/bounce.png" width="40%" alt="Bounce mode">
  <img src="docs/balance.png" width="40%" alt="Balance mode">
</p>
<p align="center">
  <img src="docs/app_balance_star.jpg" width="32%" alt="The display while the ball traces a star">
  <img src="docs/bounce_screen.gif" width="37%" alt="The machine bouncing next to the live display">
</p>
<p align="center">
  <img src="docs/balance.gif" width="60%" alt="Balancing on the real machine">
</p>

---

## How it got here

The machine is modelled on T-Kuhn's [HighPrecisionStepperJuggler](https://github.com/T-Kuhn/HighPrecisionStepperJuggler). The mechanics were designed in Fusion 360 and printed on a Bambu P1S. The software runs on a Raspberry Pi 5 instead of a PC. Most parts took a few tries.

### 1. Seeing the ball

The first programs are kept in [`early_experiments/`](early_experiments).

| Step | What happened |
|---|---|
| [`1_camera_test.py`](early_experiments/1_camera_test.py) | First sign of life: a picture from the camera. |
| [`2_orange_ball.py`](early_experiments/2_orange_ball.py) | Looked for an orange ball by its colour. The camera turned out to be black and white, so there was no colour to find. |
| [`3_moving_ball.py`](early_experiments/3_moving_ball.py) | Found the ball by movement and roundness instead. That worked for a flying ball, but a ball lying still faded into the background. |
| today | Looks for the dark, round outline of the ball against the white ceiling, and uses physics to know where to look next. Works in any room light. |

### 2. The mechanics

Each problem found on the real machine led to a new print. The STL files in [`stl/`](stl) are the final versions.

| Part | First try | Problem | Now |
|---|---|---|---|
| Elbow joint | single pin | too much play | **double-supported fork**: crank plus a snap-on fork cap, with two 625ZZ bearings in the link |
| Elbow axle | steel dowel, then printed Ø5.0 | moved to a printed axle; Ø5.0 was loose | Ø5.1 fit, then **Ø5.15** so it sits tight; crank hole Ø5.25 |
| Fork cap pegs | 7.8 mm split | prongs snapped going in | split shortened to **5.2 mm**, barb Ø4.8 → **Ø4.5** |
| Plate joints | printed ball sockets | loose | **M3 aluminium rod ends** (19.6 mm), glued into the link top |
| Plate lugs | test prints at 5.3, 5.5 and 5.7 mm | widest too loose, narrowest too tight | **5.5 mm** gap, rod end held by a printed 3 mm pin |
| Acrylic grip | 45° seat and 8 snap fingers | the plate rattled | hooks lowered **0.3 mm, then 0.4 mm more**, gap behind each finger deepened 1.1 → 1.6 mm |
| Plate frame | ABS | came out loose | **PLA**: stiffer fingers, less warping |
| Electronics rack | 33.8 mm driver wells | drivers were a tight squeeze | wells **37.5 mm**, Pi bay moved to make room |

### 3. The software

The control program went through 18 tagged versions. Bouncing started at `v10` with 5 hits in a row.

<p align="center"><img src="docs/progress.png" width="85%" alt="Longest run of bounces in a row for each version"></p>

What made the difference between versions:

- **v11:** it learns the steering and the hitting strength from every bounce, instead of fixed numbers.
- **v12:** balancing and bouncing became one program that starts the ball by itself.
- **v15:** the plate stopped slowly sinking during long runs.
- **v16–v17:** bounces up to 300 mm, with the camera at a steady 120 fps all the time.
- **v18:** a soft landing: bounces get lower before balancing takes over.

The full list is in [Versions](#versions).

---

## Build your own

Everything needed is in this repo: print files, firmware, the program and the wiring.

### Bill of materials

**Electronics**

| Qty | Part | Notes |
|---|---|---|
| 1 | Raspberry Pi 5 | runs the camera, control and the window; needs its own USB-C supply |
| 1 | Teensy 4.1 | makes the step pulses for all four motors and has its own safety limits |
| 4 | NEMA 17 stepper with 5:1 planetary gearbox | StepperOnline 17HS15-1684S-PG5 |
| 4 | DM542 stepper driver | |
| 1 | 48 V 10 A power supply | with a mains cable |
| 1 | Arducam OV9281 USB camera | black and white, global shutter, 120 fps |
| 1 | small breadboard | ground rail for the drivers |
| — | 18 AWG red and black wire | 48 V to the drivers |
| — | jumper wires | Teensy to drivers |
| 1 | monitor, keyboard and mouse | for the Pi |

**Mechanical**

| Qty | Part | Notes |
|---|---|---|
| 1 | clear acrylic sheet, 203 × 203 × 6.35 mm (8 × 8 × ¼") | the plate |
| 8 | 625ZZ bearing (5 × 16 × 5 mm) | two in each link |
| 4 + spares | M3 aluminium rod end, 19.6 mm | plate joints |
| 1 | thin super glue | fixes the rod ends into the links |
| a few | table-tennis balls | a green or pink ball shows up best against a white ceiling |

**Filament**

| Material | Pieces | Used for | Estimate |
|---|---|---|---|
| **ABS** | 24 | everything that moves or takes load: towers, cranks, links, fork caps, pins | about **0.5 kg** (0.72 kg if printed solid) |
| **PLA** | 21 | frame, base, plinth, rack, camera riser, shims | about **1.1 kg** (1.72 kg if printed solid) |

One 1 kg spool of ABS and two 1 kg spools of PLA leave room for test prints and reprints.

### Print the parts

Every file name gives the print batch, the material and the quantity: `1_ABS_x4_Crank arm.stl` is batch 1, ABS, print 4.

<table>
<tr>
<th>Part</th><th></th><th>Material</th><th>Qty</th><th>How to print</th>
</tr>
<tr><td align="center"><img src="docs/parts/motor_tower.png" width="110"></td><td>Motor tower</td><td>ABS</td><td>4</td><td>as the file is oriented</td></tr>
<tr><td align="center"><img src="docs/parts/crank_arm.png" width="110"></td><td>Crank arm</td><td>ABS</td><td>4</td><td>motor-side face down</td></tr>
<tr><td align="center"><img src="docs/parts/link_arm.png" width="110"></td><td>Link arm</td><td>ABS</td><td>4</td><td>flat, no supports</td></tr>
<tr><td align="center"><img src="docs/parts/elbow_fork_cap_axle_515.png" width="110"></td><td>Elbow fork cap (axle 5.15)</td><td>ABS</td><td>4</td><td>flat outer face down, axle up, <b>100 % infill</b></td></tr>
<tr><td align="center"><img src="docs/parts/crank_clip_ring.png" width="110"></td><td>Crank clip ring</td><td>ABS</td><td>4</td><td>flat</td></tr>
<tr><td align="center"><img src="docs/parts/plate_pin_3mm.png" width="110"></td><td>Plate pin 3 mm</td><td>ABS</td><td>4 + spares</td><td>on its flat side</td></tr>
<tr><td align="center"><img src="docs/parts/camera_riser.png" width="110"></td><td>Camera riser</td><td>PLA</td><td>1</td><td></td></tr>
<tr><td align="center"><img src="docs/parts/base_plate.png" width="110"></td><td>Base plate</td><td>PLA</td><td>1</td><td>240 × 240 mm: fills a P1S bed</td></tr>
<tr><td align="center"><img src="docs/parts/plate_frame.png" width="110"></td><td>Plate frame</td><td>PLA</td><td>1</td><td>upside down, no supports</td></tr>
<tr><td align="center"><img src="docs/parts/plinth_quarter.png" width="110"></td><td>Plinth quarter</td><td>PLA</td><td>4</td><td></td></tr>
<tr><td align="center"><img src="docs/parts/plinth_seam_key.png" width="110"></td><td>Plinth seam key</td><td>PLA</td><td>4</td><td></td></tr>
<tr><td align="center"><img src="docs/parts/electronics_rack.png" width="110"></td><td>Electronics rack</td><td>PLA</td><td>1</td><td>the largest print, holds the PSU, drivers and Pi</td></tr>
<tr><td align="center"><img src="docs/parts/teensy_board_mount_plate.png" width="110"></td><td>Teensy board mount plate</td><td>PLA</td><td>1</td><td></td></tr>
<tr><td align="center"><img src="docs/parts/motor_back_shim_1mm.png" width="110"></td><td>Motor back shim 1 mm</td><td>PLA</td><td>4</td><td>scale height to 80 % if the tower clips won't close</td></tr>
<tr><td align="center"><img src="docs/parts/plinth_spacer_strip_rack_version_only.png" width="110"></td><td>Plinth spacer strip</td><td>PLA</td><td>4</td><td>only needed with the electronics rack</td></tr>
</table>

### Put it together

1. **Plinth and base.** Join the four plinth quarters with the seam keys (and spacer strips if you use the rack), then fit the base plate and the camera riser in the middle.
2. **Motors.** Put a shim behind each motor and clip it into its tower. Number them as in the wiring below: **M1 front** (cable side), **M2 left**, **M3 back**, **M4 right**. Label motor, driver and wires.
3. **Cranks.** Clip ring onto the crank nose, crank onto the motor's D-shaft.
4. **Elbows.** Press two bearings into each link eye. Hold the link against the crank and push the fork cap's axle through the bearings into the crank until both snap pegs click.
5. **Plate joints.** Push a rod end fully into the top of each link, pin its ball between the frame lugs with a 3 mm plate pin, and wick thin super glue into the socket slits. Keep glue off the ball. Do one joint at a time.
6. **Plate.** Drop the acrylic into the frame and press until all 8 fingers click.
7. **Camera.** Mount it on the riser, looking straight up through the plate.

### Wire it

<p align="center"><img src="docs/wiring_diagram.png" width="100%" alt="Wiring diagram: Raspberry Pi 5, Teensy 4.1, four DM542 drivers, four motors and the 48 V supply"></p>

| Arm | Position | Teensy STEP → PUL+ | Teensy DIR → DIR+ |
|---|---|---|---|
| M1 | front | pin 6 | pin 5 |
| M2 | left | pin 2 | pin 1 |
| M3 | back | pin 4 | pin 3 |
| M4 | right | pin 8 | pin 7 |

- One Teensy GND goes to the breadboard − rail, and from there to each driver's PUL−. Jumper PUL− to DIR− on every driver. Leave ENA empty.
- 48 V: PSU V+ to each driver's +V, V− to each driver's GND, in 18 AWG.
- Motor wires: black A+, green A−, red B+, blue B−.
- **Driver switches** on all four DM542s (ON = pushed down): SW1 off, SW2 off, SW3 on, SW4 off, SW5 off, **SW6 on**, SW7 off, SW8 on. That is 2.37 A peak, half current when idle, and **6400 microsteps**.
- **Power on:** Teensy on USB with the program running first, then the 48 V supply. **Power off:** in reverse.

Teensy pins are 3.3 V. Never feed 5 V into them. More detail on pins, geometry and firmware commands is in the [project notes](NOTES.md).

<p align="center">
  <img src="docs/motors_and_camera.jpg" width="30%" alt="Motor towers around the camera">
  <img src="docs/electronics_rack.jpg" width="30%" alt="Power supply, drivers and Pi in the rack">
  <img src="docs/wiring.jpg" width="30%" alt="The wiring on the real machine">
</p>

### Run it

On the Raspberry Pi:

```bash
git clone https://github.com/dabeet-sharma/ball-bouncing-buddy.git
cd ball-bouncing-buddy
sudo apt install python3-opencv python3-pyqt5 python3-serial fonts-inter v4l-utils
./upload_firmware.sh     # once, with the 48 V off (needs arduino-cli and teensy_loader_cli)
python3 buddy.py
```

It starts with a guided calibration. After that everything is a slider, a switch or a button: drag to any bounce height from 80 to 300 mm, or click on the picture and the ball rolls there.

<p align="center"><img src="docs/calibration.png" width="45%" alt="Calibration screen"></p>

> [!WARNING]
> The arms are strong and fast. Keep hands and face away from above the plate. Upload firmware v5 **before** setting the drivers to 6400 microsteps: older firmware with the new switch settings moves the arms four times too far.

---

## The code

| File | What it does |
|---|---|
| [`buddy.py`](buddy.py) | the program: calibration, balancing, bouncing, keys |
| [`ui.py`](ui.py) | the window, in its own process so drawing never slows the control loop |
| [`bounce.py`](bounce.py) | the ball in 3D, flight prediction, planning a hit |
| [`control.py`](control.py) | balancing physics and shapes |
| [`balance.py`](balance.py) | plate geometry, Teensy link, camera, finding the ball |
| [`bouncer_firmware/`](bouncer_firmware) | Teensy firmware |
| [`bouncer_config.json`](bouncer_config.json), [`learned_shapes.json`](learned_shapes.json) | settings and corrections the machine has learned |
| [`camera_test.py`](camera_test.py), [`motor_test/`](motor_test) | first hardware tests |
| [`early_experiments/`](early_experiments) | the first camera and ball-finding programs |
| [`stl/`](stl) | all print files |
| [`NOTES.md`](NOTES.md) | pins, geometry, firmware commands and run logs |

## Versions

Each step is a git tag, so you can look at the project as it was at any point (`git checkout v12`).

| Tag | What was new |
|---|---|
| `v1` | first camera test |
| `v2` | looks for an orange ball |
| `v3` | finds a moving ball in black and white |
| `v4` | first balancing program, bench tests, firmware v3 |
| `v5` | camera at full speed |
| `v6` | starts from rest, smoother motors |
| `v7` | shapes, physics model, range finder |
| `v8` | tracks the ball where physics says it must be |
| `v9` | finds the ball in any room light |
| `v10` | first bounces: 5 in a row |
| `v11` | learns steering and height: 100 in a row |
| `v12` | one program, new display, starts by itself: 187 in a row |
| `v13` | bounces above 200 mm: 126 in a row |
| `v14` | one window, guided calibration at launch |
| `v15` | new window with sliders, 80 to 350 mm, plate no longer sinks: 150 of 150 at 250 mm |
| `v16` | main buttons in one row, up to 300 mm, remembers shape speed and size: 500 in a row |
| `v17` | steady 300 mm bounces, 120 fps all the time, calibration on one screen, new colours: 500 in a row at 300 mm |
| `v18` | soft landing: bounces get lower before balancing takes over; physics tells the camera where to look for the ball |

The versions were put into git afterwards from files and snapshots saved while building.

<sub>The screenshots `bounce.png`, `balance.png` and `calibration.png` show the real display with a simulated ball. The GIFs and photos are of the real machine. Part pictures are rendered from the STL files.</sub>

## License

MIT, see [LICENSE](LICENSE). This covers the code, the STL print files and the pictures.
