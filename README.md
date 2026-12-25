# Ball Bouncing Buddy

A four-arm robot that balances a table-tennis ball on a clear plate, rolls it along shapes, and **bounces it in the air**, using one camera that looks up through the plate.

<p align="center">
  <img src="docs/bounce_side.gif" width="32%" alt="Bouncing the ball on the finished machine">
  <img src="docs/bounce_closeup.gif" width="32%" alt="Bouncing, close-up">
  <img src="docs/balance_side.gif" width="32%" alt="Balancing the ball">
</p>

![Bounce mode](docs/bounce.png)

## What it has done on the real machine

| | Result |
|---|---|
| Longest run | **500 bounces in a row**, nearly all at 300 mm (it stops at 500) |
| Asked for 200 mm bounces | median 200 mm (77 bounces) |
| Asked for 300 mm bounces | median 302 mm, typical spread 25 mm (495 bounces) |
| Starting | pops the ball off the plate and starts bouncing by itself |
| Shapes | circle, square, triangle, star, figure 8 |

The slider goes up to 300 mm: much above that the plate cannot push hard enough to be reliable.

## How it works

1. **See.** A 120 fps global-shutter camera looks up through the acrylic plate. The position of the ball in the picture gives x and y; its size gives the height. How fast it lands comes from its time in the air, which stays exact even high up.
2. **Predict.** In the air only gravity and a little drag act on the ball, so a few pictures are enough to know when and where it will land.
3. **Hit.** All four arms make one smooth cosine move that is fastest exactly at the moment of contact. A small tilt sends the ball back to the middle.
4. **Learn.** After every bounce it corrects its idea of the ball's bounciness, how hard to hit, and which way is truly level.

When balancing, a physics model carries on through camera delay and short moments when the ball is hidden. Shapes get more accurate every lap, because errors that repeat are corrected.

![Balance mode](docs/balance.png)

<p align="center">
  <img src="docs/app_balance_star.jpg" width="40%" alt="The display while the ball traces a star">
  <img src="docs/bounce_screen.gif" width="44%" alt="The machine bouncing next to the live display">
</p>
<p align="center">
  <img src="docs/balance.gif" width="60%" alt="Balancing on the real machine">
</p>

## Hardware

<p align="center">
  <img src="docs/machine.jpg" width="60%" alt="Ball Bouncing Buddy">
</p>

- Raspberry Pi 5: camera and control
- Teensy 4.1: step pulses for all four motors, with safety limits of its own
- 4 × NEMA 17 stepper motors with 5:1 planetary gearboxes, 4 × DM542 drivers, 48 V supply
- Arducam OV9281 USB camera (black and white, global shutter)
- 203 × 203 mm clear acrylic plate in a 3D-printed frame

Pins, wiring, driver switches and geometry are in the [project notes](NOTES.md).

<p align="center">
  <img src="docs/motors_and_camera.jpg" width="30%" alt="Motor towers around the camera">
  <img src="docs/electronics_rack.jpg" width="30%" alt="Power supply, drivers and Pi in the rack">
  <img src="docs/wiring.jpg" width="30%" alt="Wiring">
</p>

## Print files

All printed parts are in [`stl/`](stl). Each file name says the material and how many to print: `1_ABS_x4_Crank arm.stl` is four crank arms in ABS. The arms and motor towers are ABS; the frame, base and rack are PLA.

## Run it

```bash
sudo apt install python3-opencv python3-pyqt5 python3-serial fonts-inter v4l-utils
./upload_firmware.sh     # once, with the 48 V off (needs arduino-cli and teensy_loader_cli)
python3 buddy.py
```

It starts with a guided calibration. After that, everything is a slider, a switch or a button: drag to any bounce height from 80 to 300 mm, or click on the picture and the ball rolls there.

![Calibration](docs/calibration.png)

**Careful:** the arms are strong and fast. Keep hands and face away from above the plate, and set the drivers to 6400 microsteps only *after* uploading firmware v5.

## Where it started

The first programs are kept in [`early_experiments/`](early_experiments):

1. **`1_camera_test.py`** (15 November) was the first sign of life: a picture from the camera.
2. **`2_orange_ball.py`** looked for an orange ball by its colour. The camera turned out to be black and white, so there was no colour to find.
3. **`3_moving_ball.py`** found the ball by movement and roundness instead. That worked for a flying ball, but a ball lying still faded into the background.

A balancing robot needs to see a ball that lies still. So the robot now looks for the dark, round outline of the ball against the ceiling, and uses physics to know where to look next.

## The code

| File | What it does |
|---|---|
| `buddy.py` | the program: calibration, balancing, bouncing, keys |
| `ui.py` | the window, in its own process so drawing never slows the control loop |
| `bounce.py` | the ball in 3D, flight prediction, planning a hit |
| `control.py` | balancing physics and shapes |
| `balance.py` | plate geometry, Teensy link, camera, finding the ball |
| `bouncer_firmware/` | Teensy firmware |
| `camera_test.py`, `motor_test/` | first hardware tests |
| `early_experiments/` | the first camera and ball-finding programs |

## Versions

Each step is a tag, so you can look at the project as it was.

| Tag | What was new |
|---|---|
| `v1` | first camera test (15 November) |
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

The versions were put into git afterwards from files and snapshots saved while building, with their original dates.

*The screenshots (`bounce.png`, `balance.png`, `calibration.png`) show the real display with a simulated ball. The GIFs and photos are of the real machine.*

## License

MIT, see [LICENSE](LICENSE). This covers the code, the STL print files and the pictures.
