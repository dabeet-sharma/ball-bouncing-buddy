#!/usr/bin/env python3
"""Ball Bouncer - RANGE FINDER (Pi). You watch the machine, it moves; together you measure its range.

  1. Up to horizontal (you confirm).
  2. Down until the plate just touches the towers -> how far 'down' really is.
  3. Back to horizontal: is it still horizontal? If not, the motors skip steps.
  4. Up until something is about to touch or an arm is nearly straight -> highest safe angle.
  5. A slow full-tilt circle at the new working height, to check nothing binds.

Run:  python3 range_finder.py        (no ball on the plate; keep a hand near the 48 V switch)
Results go into bouncer_config.json and balance.py uses them from then on.
"""
import argparse, math, time
import cv2
import numpy as np
import balance as B

TEENSY_MAX = 44.0            # just inside the Teensy's own 45 degree limit
MARGIN = 3.0                 # stay this far below the highest point you found, degrees


def measure(t, cap, cfg):
    if not B.raise_to_level(t, cap, cfg):
        return "Cancelled."

    print("\nSTEP 2: finding the way down.")
    if not B.find_touchdown(t, cap, cfg):
        return "Way down not measured."

    print("\nSTEP 3: back up to horizontal.")
    level = t.zero_at
    if not B.move_all(t, level, cap):
        return "Stopped."
    if not B.jog(t, cap, ["STILL HORIZONTAL? If not, fix it with u / j"], 0.0, level + 15, step=0.5):
        return "Stopped."
    slip = t.above_rest - level
    t.set_zero()
    print(f"Drift after going down and up: {slip:+.1f} degrees" + (" - the motors are SKIPPING STEPS." if abs(slip) > 1.5 else ", fine."))
    if abs(slip) > 1.5:
        cfg["down_deg"] = None                    # that measurement can't be trusted
        B.save_cfg(cfg)
        return "Fix the skipping first, then run this again."

    print("\nSTEP 4: finding the top. Press u one at a time. STOP when parts are about to touch,")
    print("a joint reaches its limit, or an arm is getting nearly straight. Then press Enter.")
    level = t.zero_at
    if not B.jog(t, cap, ["HIGHEST SAFE POINT?  stop BEFORE anything touches"], level, level + TEENSY_MAX):
        return "Top not measured."
    top = t.above_rest - level
    if top < 10.0:
        return f"Only {top:.0f} degrees up, not saved. Something is blocking the arms."
    if not B.move_all(t, level, cap):
        return "Stopped."
    B.MOTOR_MAX = top - MARGIN
    lift = B.highest_lift()
    print(f"Top {top:.0f} deg -> limit {B.MOTOR_MAX:.0f} deg -> up to {lift:.0f} mm higher with full tilt.")

    print("\nSTEP 5: slow full-tilt circle at the new height. q or space = stop if anything binds.")
    while lift >= 0:
        r = B.MAX_TILT
        ring = [(r * math.sin(a), r * math.cos(a), lift, 0.25) for a in np.linspace(0, 2 * math.pi, 33)[1:]]
        ok = B.smooth_moves(t, cap, [(0, 0, lift, 0.6 + lift / 10), (0, r, lift, 1.0)] + ring, title="FULL TILT CHECK", ease=False)
        B.smooth_moves(t, cap, [(0, 0, lift, 1.0)], can_stop=False)
        if ok:
            cfg["motor_max"], cfg["work_lift"] = round(B.MOTOR_MAX, 1), lift
            B.save_cfg(cfg)
            return f"Saved. balance.py will now work {lift:.0f} mm higher than before."
        lift -= 5
        B.MOTOR_MAX = max(B.plate_to_motors(0, r, max(lift, 0))[3], 10.0) + 0.5
        print(f"Trying 5 mm lower ({max(lift, 0):.0f} mm)...")
    return "It binds even at level height, nothing saved. Check the joints."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--port", default="/dev/ttyACM0")
    args = ap.parse_args()
    cfg = B.load_cfg()
    print(__doc__)
    print("START: plate resting flat on all 4 towers, NO ball, 48 V ON.")
    input("Press Enter when ready (Ctrl+C to cancel) ")
    t = B.Teensy(args.port, False)
    cap = B.open_camera(args.cam, 640, 480, cfg["exposure"])
    cv2.namedWindow("bouncer")
    try:
        print("\n" + measure(t, cap, cfg))
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        B.finish(t, cap, cfg)


if __name__ == "__main__":
    main()
