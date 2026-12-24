#!/usr/bin/env python3
"""Ball Bouncing Buddy - the whole machine in one program and one window.

Run:  python3 buddy.py

  1. Calibration: it raises the plate, finds the bottom, the top, and checks the tilt. You confirm each step.
     (S on the start screen uses the last calibration.)
  2. BALANCE: put the ball on the plate, choose a shape.
  3. BOUNCE: press B and it starts by itself, or lift the ball 15-20 cm above the middle and drop it.

All keys are shown at the bottom of the window and can be clicked:  arrow up / down = height,  + / - = size or number
of hits,  arrow left / right = speed,  h = more controls,  q = quit (the plate goes down).

Self start: the ball rests on the plate, so one push only makes it hop a few mm. The plate pushes it up,
drops away, lets it bounce once by itself, and hits it again just as it comes down. That is high enough
for the camera to take over, and every following hit adds height.
"""
import argparse, math, os, sys, time
from collections import deque
import cv2
import numpy as np
import balance as B
import bounce as K
import control as C
from ui import Link, UP, DOWN, LEFT, RIGHT, CYAN, AMBER, GREEN, RED, VIOLET

G = K.G
HEIGHT_MIN, HEIGHT_MAX = 80.0, 500.0
PRESETS = {"1": 120.0, "2": 200.0, "3": 350.0, "4": 500.0}
PLATE_TOP = 32.0                                    # mm above level, highest point of a hit
PLATE_SPEED_MAX = 480.0                             # mm/s at contact, for the tall bounces
SIDE_MAX = 88.0                                     # mm from the middle: further out it is not hit any more
GOALS = [0, 5, 10, 25, 50, 100, 250, 500]           # 0 = never stop
QUICK_UP, QUICK_DOWN = 60.0, 60.0                   # ms, short strokes while the ball is still low
QUICK_SPEED = 335.0                                 # mm/s, plate speed for those
START_WAITS = [58.0, 50.0, 66.0, 42.0, 74.0]        # ms between the two pushes; it keeps the one that works best
STREAM_SPEED = 100.0                                # deg/s, a bit under how fast the Teensy follows a new tilt
MOTOR_SPEED = 440.0                                 # deg/s, the Teensy refuses timed moves above 460
FREE_FALL_WAIT = 0.6                                # s without a sighting before a run is over


class Buddy:
    def __init__(self, t, cap, cfg, link, log):
        self.t, self.cap, self.cfg, self.link, self.log = t, cap, cfg, link, log
        self.ctl, self.path, self.eye, self.fly = C.Controller(), C.ShapePath(), K.Eye(cfg), K.Flight()
        B.load_learned(self.path)
        self.lift_top = B.highest_lift()
        self.work_lift = 0.0 if t.suspect else min(cfg["work_lift"], self.lift_top)
        self.lift = C.Glide(t.last_pose[2], B.LIFT_SPEED)
        self.lift.goal = self.work_lift
        self.mode, self.phase, self.paused, self.running = "BALANCE", "BALANCE", False, True
        self.tilt, self.ball_r, self.fps = [0.0, 0.0], None, 0.0
        self.busy_until, self.note, self.msg, self.sorry = 0.0, "", "", 0.0
        # bouncing
        self.height = float(np.clip(cfg.get("bounce_height", 120.0), HEIGHT_MIN, HEIGHT_MAX))
        self.goal, self.auto, self.armed = int(cfg.get("bounce_goal", 0)), False, False
        self.rest, self.sizes, self.hits, self.best = None, [], 0, int(cfg.get("best_hits", 0))
        self.bounce, self.extra = K.BOUNCINESS, float(cfg.get("bounce_extra", 0.0))
        self.level = list(cfg.get("bounce_level", (0.0, 0.0)))
        self.hold = None                                       # tilt that held the ball still before the last run
        self.lifts = np.arange(0.0, 37.0, 0.5)
        self.lift_deg = [B.plate_to_motors(0, 0, l)[0] for l in self.lifts]
        self.contact = self.planned = self.expect = self.land = None
        self.t_air = self.t_end = self.t_calm = self.t_up = self.t_held = 0.0
        self.start_wait, self.start_try, self.start_top = float(cfg.get("start_wait", START_WAITS[0])), 0, 0.0
        self.self_started = self.ran = False
        self.last_quick, self.last_v = True, 0.0
        self.motors = list(t.last)                             # estimate of the real motor angles
        self.were = deque([self.motors], maxlen=5)             # ...and in the last few frames
        m = B.plate_to_motors(1.0, 0.0, K.BASE_LIFT)
        self.deg_per_deg = 1.0 / (m[2] - m[0])                 # plate tilt per degree of difference between two arms
        self.landings, self.rises = deque(maxlen=40), deque(maxlen=60)
        self.view, self.help, self.again = {}, False, False

    # ---------------- balancing ----------------
    def control(self, dt, seen, trust, cap_deg):
        """Physics + camera -> tilt, limited in size and speed."""
        want = [0.0, 0.0]
        if self.paused:
            self.ctl.reset(); self.path.reset()
        elif self.ctl.advance(dt, seen, trust):
            self.path.step(dt)
            want = self.ctl.tilt(dt, self.cfg["gain"], self.path)
            if seen and not self.ctl.rejected:
                self.path.learn(self.ctl.est[0], self.ctl.est[1], dt)
        else:
            self.path.reset()
        n = math.hypot(*want)
        k = min(1.0, cap_deg / n) if n else 1.0
        step = B.MAX_TILT_RATE * dt
        self.tilt = [a + max(-step, min(step, k * w - a)) for a, w in zip(self.tilt, want)]

    def balance_step(self, gray, now, dt):
        cfg, (h, w) = self.cfg, gray.shape
        r_calc = B.expected_radius(self.lift.x, cfg)
        _, mask = B.find_ball(gray, B.ball_threshold(gray, cfg), cfg["min_r"], cfg["dark"], cfg["max_r"])
        ball = None
        if self.ctl.est:
            gx, gy = B.plate_mm_to_px(*self.ctl.est[:2], w, h, cfg, self.lift.x)
            ball = B.track_ball(gray, mask, gx, gy, r_calc * (self.ball_r or 1.0))
        if ball is None:
            ball = B.new_ball(gray, mask, r_calc, self.ball_r if self.ctl.est else None)
        if ball and ball[3] > 0.6:
            q = ball[2] / r_calc
            self.ball_r = q if self.ball_r is None or self.ctl.est is None else self.ball_r + 0.05 * (q - self.ball_r)
        seen = B.ball_to_plate_mm(ball[0], ball[1], w, h, cfg, self.lift.x) if ball else None
        self.control(dt, seen, min(1.0, max(0.0, (ball[3] - 0.4) / 0.4)) if ball else 1.0, B.MAX_TILT)
        if now > self.busy_until:
            tr, tp = cfg["trim_roll"], cfg["trim_pitch"]
            for part in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0):
                if self.t.pose(part * self.tilt[0] + tr, part * self.tilt[1] + tp, self.lift.x):
                    break
            self.tilt = [part * v for v in self.tilt]
        self.ctl.applied(*self.tilt, dt)
        self.phase = ("PAUSED" if self.paused else "looking for the ball" if not self.ctl.est
                      else "holding still" if self.ctl.resting else self.path.name)
        self.msg = ("TO BOUNCE, CALIBRATE FIRST: PRESS K" if now - self.sorry < 4 else
                    "" if self.ctl.est or self.paused else "PUT THE BALL ON THE PLATE")
        self.view = dict(ball=ball, xy=self.ctl.est, z=None, lift=self.lift.x)

    # ---------------- bouncing ----------------
    def go_ready(self, now, note="ready"):
        self.phase, self.note, self.t_end, self.t_calm = "READY", note, now, 0.0
        self.contact = self.planned = self.expect = self.land = None
        self.fly.clear(); self.ctl.reset()
        self.tilt = [0.0, 0.0]

    def end_run(self, now, why):
        if self.hits:
            print(f"{self.hits} hits ({why}).")
            if self.hits > self.best:
                self.best = self.cfg["best_hits"] = self.hits
        self.go_ready(now, f"end {why} hits {self.hits}")
        self.armed = self.auto

    def bounce_step(self, gray, now, dt):
        ball = self.eye.look(gray)
        z = None
        if ball and self.rest:
            z = ball[2] - self.rest
            ball = (ball[0] - K.LEAN_X * z, ball[1] - K.LEAN_Y * z, ball[2], ball[3])
        self.land = None
        if self.phase == "READY":
            self.ready(ball, z, now, dt)
        elif self.phase == "HAND":
            self.hand(ball, z, now)
        elif self.phase == "AIR":
            self.air(ball, z, now)
        self.view = dict(ball=ball[3] if ball else None, xy=ball, z=z, lift=self.lift.x)

    def ready(self, ball, z, now, dt):
        """The ball lies on the plate (or still bounces a little): keep it in the middle."""
        low = ball and ball[2] < B.CAM_TO_BALL + self.lift.x + (160 if now - self.t_end < 2.5 else 25)
        level = list(self.ctl.push)
        self.control(dt, ball[:2] if low else None, 1.0, K.TILT_MAX)
        if z is not None and z > 6:                           # still hopping: don't learn 'level' from that
            self.ctl.push = level
        if now > self.busy_until:
            self.t.pose(*self.tilt, self.lift.x)
        self.ctl.applied(*self.tilt, dt)
        e = self.ctl.est
        calm = bool(e and ball and self.lift.there and math.hypot(e[0], e[1]) < 15 and math.hypot(e[2], e[3]) < 40)
        self.sizes = (self.sizes + [ball[2]])[-100:] if calm else []
        if len(self.sizes) == 100 and np.std(self.sizes) < 1.5:       # how big it looks at rest: that is height zero
            if self.rest is None:
                self.note = f"rest {np.median(self.sizes):.1f}"
            self.rest = float(np.median(self.sizes))
        held = z is not None and z > 80 and math.hypot(*ball[:2]) < 90 and now - self.t_end > 2.0
        self.t_held = (self.t_held or now) if held else 0.0
        if self.t_held and now - self.t_held > 0.25:
            self.phase, self.t_up, self.armed = "HAND", 0.0, False
            self.fly.clear()
            return
        good = calm and self.rest and math.hypot(e[0], e[1]) < 7 and math.hypot(e[2], e[3]) < 18 and abs(z or 0) < 5
        good = good and math.dist(self.ctl.calm or self.tilt, self.tilt) < 0.3 and max(map(abs, self.tilt)) < 3.6   # plate steady too
        self.t_calm = (self.t_calm or now) if good else 0.0
        if self.t_calm and now - self.t_calm > 0.3 and now - self.t_end > 1.0:
            still = list(self.ctl.calm or self.tilt)          # the tilt that holds it still IS the true level
            if self.hold and self.ran:
                moved = math.dist(still, self.hold)
                self.note += f" level moved {moved:.2f}"
                if moved > 1.2:
                    print(f"NOTE: the plate's level moved {moved:.1f} degrees during that run: a motor lost steps, or a crank slipped.")
            self.hold, self.ran = still, False
            self.level = [-still[0], -still[1]]
        if self.paused:
            self.msg = "PAUSED"
        elif not e:
            self.msg = "PUT THE BALL ON THE PLATE"
        elif self.rest is None:
            self.msg = "MEASURING THE BALL..."
        elif self.armed:
            self.msg = "STARTING BY ITSELF..."
            if self.t_calm and now - self.t_calm > 0.35 and now > self.busy_until:
                self.launch(now)
        else:
            self.msg = "PRESS START, OR LIFT THE BALL AND DROP IT"

    def launch(self, now):
        """Push, drop away, let it bounce once by itself, then hit it as it comes down."""
        roll, pitch = self.ctl.calm or self.tilt
        stroke = 2 * QUICK_SPEED * QUICK_UP * 1e-3 / math.pi
        top, low, t = K.BASE_LIFT + stroke, K.BASE_LIFT, self.t
        ok = (t.timed(QUICK_UP, roll, pitch, top) and t.timed(QUICK_DOWN, roll, pitch, low)
              and t.timed(max(5.0, self.start_wait), roll, pitch, low)
              and t.timed(QUICK_UP, roll, pitch, top) and t.timed(QUICK_DOWN, 0, 0, low))
        if not ok:
            t.cmd("X"); self.armed = self.auto = False
            print("Not enough range to start by itself. Press k to calibrate again."); return
        first = (QUICK_UP + QUICK_DOWN + self.start_wait) / 1000.0
        self.busy_until = now + first + (QUICK_UP + QUICK_DOWN) / 1000.0 + 0.004
        self.phase, self.hits, self.self_started, self.start_top = "AIR", 0, True, 0.0
        self.contact, self.planned, self.expect = now + first + QUICK_UP / 2000.0, None, None
        self.t_air = self.contact
        self.fly.clear()
        self.armed = False
        self.note = f"launch wait {self.start_wait:.0f}"

    def hand(self, ball, z, now):
        self.tilt = [0.0, 0.0]
        self.msg = "HOLD IT 15-20 cm ABOVE THE MIDDLE"
        if ball and z is not None:
            self.fly.add(now - K.CAM_LATENCY, ball[0], ball[1], z)
            c, off = self.fly.curve(8), math.hypot(*ball[:2])
            if z > 90 and off < 45:
                self.t_up = self.t_up or now
                if now - self.t_up > 0.4:
                    self.msg = f"LET GO!   {z / 10:.0f} cm"
            elif z < 60 or off > 70:
                self.t_up = 0.0
            if c and self.t_up and c[2] < -250 and z > 60 and 0.6 * G < self.fly.pull(7) < 1.5 * G:
                self.phase, self.hits, self.contact, self.planned, self.expect = "AIR", 0, None, None, None
                self.t_air, self.note, self.self_started = now, "drop", False
                while len(self.fly.p) > 7:
                    self.fly.p.popleft()
                return
            if z < 15:
                self.t_held = self.t_held or now
                if now - self.t_held > 0.6:
                    self.go_ready(now)
                    return
            else:
                self.t_held = 0.0
        if now > self.busy_until:
            self.t.pose(0, 0, K.BASE_LIFT)

    def air(self, ball, z, now):
        self.msg = ""
        t_img, fly, pose = now - K.CAM_LATENCY, self.fly, (0.0, 0.0)
        if self.expect and t_img > self.expect + 0.012:       # it landed without a hit: a new flight
            self.contact, self.planned, self.expect = self.expect, None, None
            fly.clear()
        if ball and (self.contact is None or t_img > self.contact + 0.015):
            fly.add(t_img, ball[0], ball[1], z)
        c = fly.curve()
        if c and c[7] < 8.0:
            top = c[1] + c[2] ** 2 / (2 * G) if c[2] > 0 else 0.0
            if self.self_started and self.hits == 0:
                self.start_top = max(self.start_top, top if len(fly.p) >= 6 else 0.0)
            if self.contact and self.planned and len(fly.p) >= 8:
                self.judge(c, top)
            land = K.landing(c, self.low() - K.BASE_LIFT)
            if land and land[0] > t_img:
                self.land = land
                pose = self.plan(c, land, now)
        started = self.hits > 0
        newest = max(fly.p[-1][0] if fly.p else 0.0, self.contact or 0.0, self.t_air)
        if not started and now - self.t_air > 0.45:
            if self.self_started:                             # the start didn't work: try another rhythm
                self.start_try += 1
                self.start_wait = START_WAITS[self.start_try % len(START_WAITS)]
                again = self.start_try % 6 != 0
                self.go_ready(now, f"start failed, top {self.start_top:.0f}")
                self.armed = again
                if not again:
                    print("Six starts in a row failed. Drop the ball by hand, or press START to try again.")
            else:
                self.phase, self.t_up, self.note = "HAND", 0.0, "not a drop"
                fly.clear()
        elif now - newest > FREE_FALL_WAIT:
            self.end_run(now, "lost the ball")
        elif started and self.goal and self.hits >= self.goal and now > self.busy_until and not self.planned:
            self.end_run(now, "goal reached")
        elif started and len(fly.p) == fly.p.maxlen and now > self.busy_until + 0.3 and max(p[3] for p in fly.p) < 8:
            self.end_run(now, "the ball stopped")
        if self.phase == "AIR" and now > self.busy_until:
            for part in (1.0, 0.7, 0.4, 0.0):
                if self.t.pose(part * pose[0], part * pose[1], self.low()):
                    break

    def judge(self, c, top):
        """How well did the last hit go? Learn bounciness and true level from it."""
        v_plate, v_in, vx, vy, roll, pitch, quick = self.planned
        v0 = c[2] + G * (c[0] - self.contact)
        got = (v0 - v_plate) / (v_in + v_plate)
        if not quick:
            if 0.5 < got < 1.0:
                self.bounce += 0.4 * (got - self.bounce)
            push = (1 + self.bounce) * (v_in + v_plate)
            for k, (v, v_now, asked) in enumerate(((vy, c[6], roll), (vx, c[4], pitch))):
                off = math.degrees((K.GRIP * v - v_now) / push) - K.TILT_WORKS * asked
                self.level[k] += K.LEARN_LEVEL * (max(-3.0, min(3.0, off / K.TILT_WORKS)) - self.level[k])
            self.cfg["bounce_level"] = [round(v, 3) for v in self.level]
        self.note, self.planned = f"out {v0:.0f} e {got:.2f} top {top:.0f}", None

    def need(self, v_in):
        """Plate speed at contact that sends the ball to the chosen height."""
        return (K.speed_for(self.height) - self.bounce * v_in) / (1 + self.bounce) + self.extra

    @staticmethod
    def up_time(v):
        """Milliseconds for the stroke: a little longer for the fast ones, to be gentle on the gears."""
        return K.UP_MS + 15.0 * max(0.0, min(1.0, (v - 250.0) / 200.0))

    def low(self):
        """Where the plate waits: lower for tall bounces, because they need a longer run-up."""
        if self.hits < 2:
            return K.BASE_LIFT
        v = min(PLATE_SPEED_MAX, max(20.0, self.need(0.94 * K.speed_for(self.height)) + 15.0))
        return max(2.0, min(K.BASE_LIFT, PLATE_TOP - 2 * v * self.up_time(v) * 1e-3 / math.pi))

    def plan(self, c, land, now):
        """Get the plate ready for the next landing, and hit at the right moment. -> tilt to wait with"""
        if self.goal and self.hits >= self.goal:
            return 0.0, 0.0
        need = self.need(land[3])
        quick = land[3] < 1150.0                               # still low: short, fast strokes
        _, _, roll, pitch = K.plan_hit(land, self.height, self.bounce, self.level, self.extra, PLATE_SPEED_MAX)
        v = max(20.0, min(QUICK_SPEED if quick else PLATE_SPEED_MAX, need))
        up = QUICK_UP if quick else self.up_time(v)
        at = self.motors                                       # where the motors really are: they lag behind a new pose
        lift = float(np.interp(sum(at) / 4, self.lift_deg, self.lifts))
        now_r, now_p = (at[2] - at[0]) * self.deg_per_deg, (at[3] - at[1]) * self.deg_per_deg
        full = 2 * v * up * 1e-3 / math.pi                     # too fast or too far for the motors? turn less, then push less
        for part, stroke in [(q, full) for q in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0)] + [(0.0, q * full) for q in (0.85, 0.7, 0.5, 0.3)]:
            peak = (now_r + part * (roll - now_r), now_p + part * (pitch - now_p), lift + stroke)
            goal = B.plate_to_motors(*peak)
            if B.pose_ok(goal) and max(motor_speed(m, goal, up) for m in self.were) < MOTOR_SPEED:
                break
        v *= stroke / full
        hit = K.landing(c, lift - K.BASE_LIFT + stroke / 2) or land
        go = hit[0] - up / 2000.0 - K.SEND_LATENCY
        if math.hypot(hit[1], hit[2]) > SIDE_MAX:
            self.expect = land[0]
            return 0.0, 0.0
        if now < self.busy_until or now < go - 0.004 or now > go + 0.030:   # not yet, or too late: then let it bounce
            self.expect = land[0]
            return roll, pitch
        time.sleep(max(0.0, go - time.time()))
        if not self.t.timed(up, *peak):
            self.expect = land[0]
            return 0.0, 0.0
        fly_ms = 2000.0 * (self.bounce * hit[3] + (1 + self.bounce) * v) / G
        down = QUICK_DOWN if quick else max(K.DOWN_MS, min(160.0, 0.42 * fly_ms))
        if self.contact and self.planned is None and self.hits:    # true height of the last bounce, from its time in the air
            air = hit[0] - self.contact
            rise = G * air * air / 8
            self.rises.append(rise)
            miss = max(-150.0, min(150.0, math.sqrt(2 * G * self.height) - G * air / 2))
            at_limit = self.last_v >= PLATE_SPEED_MAX if miss > 0 else self.last_v <= 20.0    # can't push harder / softer
            if not self.last_quick and not at_limit and 0.1 < air < 0.9:
                self.extra = max(-140.0, min(120.0, self.extra + 0.25 * miss / (1 + self.bounce)))
                self.cfg["bounce_extra"] = round(self.extra, 1)
        self.hits += 1
        rest = (0, 0, self.low())
        down = max(down, down * motor_speed(goal, B.plate_to_motors(*rest), down) / MOTOR_SPEED)
        self.t.timed(down, *rest)
        self.busy_until = max(go, now) + (up + down) / 1000.0 + 0.004
        if self.self_started and self.hits == 1:               # this rhythm works, remember it
            self.cfg["start_wait"], self.start_try = self.start_wait, 0
        self.ran, self.last_quick, self.last_v = True, quick, v
        self.contact, self.planned, self.expect = hit[0], (v, hit[3], hit[4], hit[5], peak[0], peak[1], quick), None
        self.landings.append((hit[1], hit[2]))
        self.fly.clear()
        self.note = (f"hit {self.hits} x {hit[1]:.0f} y {hit[2]:.0f} vin {hit[3]:.0f} vplate {v:.0f} up {up:.0f} "
                     f"tilt {peak[0]:+.2f} {peak[1]:+.2f} level {self.level[0]:+.2f} {self.level[1]:+.2f} goal {self.height:.0f}")
        return roll, pitch

    # ---------------- keys and buttons ----------------
    def set_mode(self, mode, now):
        if mode == self.mode:
            return
        if mode == "BOUNCE" and (self.t.suspect or not bounce_range_ok()):
            self.sorry = now
            print("Bouncing needs a finished calibration with enough range. Press k to calibrate.")
            return
        if self.phase == "AIR" and self.hits:
            self.end_run(now, "stopped")
        self.mode, self.armed, self.auto = mode, False, False
        self.path.choose(None); self.path.reset(); self.ctl.reset(); self.fly.clear()
        self.eye.last, self.sizes, self.rest, self.ball_r = None, [], None, None
        self.hits, self.landings, self.rises = 0, deque(maxlen=40), deque(maxlen=60)
        self.lift.goal = K.BASE_LIFT if mode == "BOUNCE" else self.work_lift
        self.phase = "READY" if mode == "BOUNCE" else "BALANCE"
        self.t_end = now

    def key(self, k, now):
        ch, cfg, bal = chr(k), self.cfg, self.mode == "BALANCE"
        up = 1 if k == UP or ch == 'u' else -1 if k == DOWN or ch == 'j' else 0
        more = 1 if ch in '+=]' else -1 if ch in '-_[' else 0
        fast = 1 if k == RIGHT or ch == '.' else -1 if k == LEFT or ch == ',' else 0
        clip = lambda v, lo, hi: round(max(lo, min(hi, v)), 2)
        if ch == 'q': self.running = False
        elif ch == 'h': self.help = not self.help
        elif ch == 'n': self.set_mode("BALANCE", now)
        elif ch == 'm': self.set_mode("BOUNCE", now)
        elif ch == 'k':
            if self.phase != "AIR":
                self.again, self.running = True, False
        elif ch == ' ':
            self.paused = not self.paused
            if self.paused and self.phase in ("AIR", "HAND"): self.end_run(now, "paused")
            if self.paused: self.armed = self.auto = False
        elif ch in 'gt': cfg["gain"] = clip(cfg["gain"] + (0.1 if ch == 't' else -0.1), 0.1, 3.0)
        elif ch in 'fv': cfg["dark_pct"] = int(clip(cfg["dark_pct"] + (1 if ch == 'v' else -1), 40, 97))
        elif ch in 'wszx':
            n = "trim_roll" if ch in 'ws' else "trim_pitch"
            cfg[n] = clip(cfg[n] + (0.1 if ch in 'wx' else -0.1), -2.0, 2.0)
        elif bal:
            if ch in C.SHAPES: self.path.choose(ch)
            elif ch == '0': self.path.choose(None)
            elif ch == 'l': self.path.learned = {}
            elif up: self.lift.goal = self.work_lift = clip(self.lift.goal + up, 0.0, self.lift_top if not self.t.suspect else 0.0)
            elif more: self.path.size = clip(self.path.size + 2 * more, C.SIZE_MIN, min(C.SIZE_MAX, 0.9 * 240 * B.view_scale(cfg, self.lift.x)))
            elif fast: self.path.speed = round(max(C.SPEED_MIN, min(C.SPEED_MAX, self.path.speed + 0.1 * fast)), 1)
        else:
            if ch == 'b':
                if self.phase == "AIR" or self.armed:
                    self.auto = False
                    if self.phase == "AIR": self.end_run(now, "stopped")
                    self.armed = False
                elif not self.paused:
                    self.armed, self.start_try = True, 0
                    if self.phase == "HAND": self.go_ready(now)
            elif ch == 'a': self.auto = not self.auto
            elif ch in PRESETS: self.height = PRESETS[ch]
            elif up: self.height = clip(self.height + up * (10 if self.height + up < 200 else 20), HEIGHT_MIN, HEIGHT_MAX)
            elif more:
                i = GOALS.index(self.goal) if self.goal in GOALS else 0
                self.goal = GOALS[max(0, min(len(GOALS) - 1, i + more))]
            cfg["bounce_height"], cfg["bounce_goal"] = self.height, self.goal

    def controls(self, bal):
        """What the bottom of the window shows."""
        cfg = self.cfg
        tabs = [("tab", "n", "BALANCE", bal, CYAN), ("tab", "m", "BOUNCE", not bal, AMBER)]
        end = [("keys", ("h",), "more", ""), ("keys", ("q",), "quit", "")]
        pause = ("tab", " ", "GO ON" if self.paused else "PAUSE", self.paused, AMBER)
        if bal:
            now = self.path.next_key or "0"
            shapes = [("tab", k, name, now == k, VIOLET) for k, name in
                      (("0", "middle"), ("1", "circle"), ("2", "square"), ("3", "triangle"), ("4", "star"), ("5", "figure 8"))]
            return [tabs + shapes,
                    [("keys", (DOWN, UP), "height", f"{self.lift.goal:.0f} mm"), ("keys", ("-", "+"), "size", f"{self.path.size:.0f} mm"),
                     ("keys", (LEFT, RIGHT), "speed", f"x{self.path.speed:.1f}"), pause] + end]
        go = self.phase == "AIR" or self.armed
        return [tabs + [("tab", "b", "STOP" if go else "START BY ITSELF", True, RED if go else GREEN)]
                + [("tab", k, f"{mm:.0f} mm", abs(self.height - mm) < 1, AMBER) for k, mm in PRESETS.items()],
                [("keys", (DOWN, UP), "height", f"{self.height:.0f} mm"), ("keys", ("-", "+"), "stop after", f"{self.goal} hits" if self.goal else "never"),
                 ("tab", "a", "REPEAT ON" if self.auto else "REPEAT OFF", self.auto, GREEN), pause] + end]

    def more_controls(self):
        cfg = self.cfg
        return [("gt", "balance strength", f"{cfg['gain']:.1f}"), ("fv", "ball darkness", f"{cfg['dark_pct']} %"),
                ("sw", "level, to the back", f"{cfg['trim_roll']:+.1f}°"), ("zx", "level, to the right", f"{cfg['trim_pitch']:+.1f}°"),
                ("l", "forget learned shapes", ""), ("k", "calibrate again (take the ball off)", ""), ("h", "close this", "")]

    def save(self):
        self.cfg["work_lift"] = self.work_lift if not self.t.suspect else self.cfg["work_lift"]
        B.save_cfg(self.cfg); B.save_learned(self.path)

    # ---------------- what the windows show ----------------
    def state(self, now):
        cfg, v, bal = self.cfg, self.view, self.mode == "BALANCE"
        px = lambda x, y, lift=self.lift.x: B.plate_mm_to_px(x, y, B_W, B_H, cfg, lift)
        ball, xy, z = v.get("ball"), v.get("xy"), v.get("z")
        s = dict(mode=self.mode, phase_id=self.phase, paused=self.paused, fps=self.fps, msg=self.msg, armed=self.armed, auto=self.auto,
                 phase={"READY": "ball on the plate", "HAND": "waiting for the drop", "AIR": "bouncing"}.get(self.phase, self.phase),
                 edges=(cfg["front_edge"], cfg["right_edge"]), mmpp=B.view_scale(cfg, self.lift.x), hits=self.hits, best=self.best,
                 goal=self.goal, height=self.height, gain=cfg["gain"], dark_pct=cfg["dark_pct"], trim=(cfg["trim_roll"], cfg["trim_pitch"]),
                 shape=self.path.next_key or "0", size=self.path.size, rate=self.path.speed, lift=self.lift.x, lift_goal=self.lift.goal,
                 lift_top=self.lift_top, tilt=tuple(self.tilt), motors=tuple(self.t.last), level=tuple(self.level), extra=self.extra,
                 landings=list(self.landings), rises=list(self.rises), z=z, ball=tuple(ball) if ball else None,
                 x=xy[0] if xy else None, y=xy[1] if xy else None)
        vel = None
        if self.phase == "AIR":
            c = self.fly.curve()
            if c:
                vel = (c[4], c[6], c[2])
        elif self.ctl.est:
            vel = (self.ctl.est[2], self.ctl.est[3], 0.0)
        if vel:
            s["speed"] = math.sqrt(sum(q * q for q in vel)) / 1000.0
            a, b = px(0, 0), px(vel[0] * 0.25, vel[1] * 0.25)
            s["arrow"] = (b[0] - a[0], b[1] - a[1])
        if self.land:
            s["land"], s["land_ms"] = px(self.land[1], self.land[2]), (self.land[0] - now) * 1000.0
        if bal and self.ctl.est:
            tgt = self.path.target(plain=True)[0]
            s["error"] = math.hypot(self.ctl.est[0] - tgt[0], self.ctl.est[1] - tgt[1])
            if self.path.active:
                s["target"] = px(*tgt)
                if self.path.key and self.path.r > 1:
                    f = C.SHAPES[self.path.key][1]
                    s["path"] = [px(self.path.r * a, self.path.r * b) for a, b in (f(i / 90) for i in range(90))]
            if not ball or self.ctl.rejected:
                s["ghost"] = (*px(*self.ctl.est[:2]), B.expected_radius(self.lift.x, cfg))
        s["bar"] = self.controls(bal)
        s["help"] = self.more_controls() if self.help else None
        if not bal:
            s["dots"] = [px(x, y, K.BASE_LIFT) for x, y in list(self.landings)[-20:]]
        return s

    def run(self):
        prev, n, t0 = time.time(), 0, time.time()
        while self.running:
            gray = B.grab_gray(self.cap)
            if gray is None:
                print("camera read failed"); return
            now = time.time(); dt = max(1e-3, min(0.05, now - prev)); prev = now
            self.note = ""
            self.lift.step(dt)
            room = 1e9 if now < self.busy_until else STREAM_SPEED * dt
            self.motors = [m + max(-room, min(room, goal - m)) for m, goal in zip(self.motors, self.t.last)]
            self.were.append(self.motors)
            (self.balance_step if self.mode == "BALANCE" else self.bounce_step)(gray, now, dt)
            for m in self.t.messages():
                if m.startswith("ERR") or m.startswith("HOLD"):
                    print("Teensy:", m); self.note += " " + m
            n += 1
            if now - t0 >= 1.0:
                self.fps, n, t0 = n / (now - t0), 0, now
            self.write_log(now)
            while (k := self.link.key()) != 255:
                self.key(k, now)
            self.link.send(gray, self.state(now)) if now - self.link.last > 1 / 30 else None

    def write_log(self, now):
        v, est = self.view, self.ctl.est
        num = lambda q, d=2: "" if q is None else f"{q:.{d}f}"
        xy, ball = v.get("xy") or (None, None), v.get("ball") or (None,) * 4
        tgt = self.path.target(plain=True)[0]
        self.log.write(",".join([f"{now:.4f}", self.mode, self.phase, num(xy[0]), num(xy[1]), num(v.get("z")), num(ball[2]), num(ball[3]),
                                 num(self.tilt[0], 3), num(self.tilt[1], 3), num(self.lift.x), num(tgt[0]), num(tgt[1]), self.note]) + "\n")


B_W, B_H = 640, 480


def motor_speed(a, b, ms):
    """Fastest motor speed (deg/s) in a timed move from motor angles a to b."""
    return max(abs(q - p) for p, q in zip(a, b)) * math.pi / 2 / (ms / 1000.0)


def bounce_range_ok():
    top = PLATE_TOP
    return all(B.pose_ok(B.plate_to_motors(K.TILT_MAX * math.sin(a), K.TILT_MAX * math.cos(a), top))
               for a in np.linspace(0, 6.3, 24))


def open_log():
    d = os.path.join(B.HERE, "logs")
    os.makedirs(d, exist_ok=True)
    for old in sorted(f for f in os.listdir(d) if f.startswith("buddy_"))[:-19]:
        os.remove(os.path.join(d, old))
    f = open(os.path.join(d, time.strftime("buddy_%Y%m%d_%H%M%S.csv")), "w")
    f.write("time,mode,phase,x,y,z,radius,visible,roll,pitch,lift,target_x,target_y,note\n")
    return f


KEYS = {"yes": ("tab", 13, "YES / NEXT", True, GREEN), "stop": ("tab", " ", "STOP", True, RED),
        "move": ("keys", (DOWN, UP), "move the arms", ""), "quit": ("keys", ("q",), "quit", "")}


def use_our_window(link):
    """The start-up steps in balance.py draw with OpenCV; show them in our window instead."""
    def put(vis, lines, **_):
        link.lines = [str(s) for s in lines]

    def imshow(name, vis):
        first = link.lines[0] if link.lines else ""
        if link.bar:
            bar = link.bar
        elif first.endswith("?"):
            bar = [KEYS["yes"], KEYS["move"], KEYS["quit"]]
        elif first.startswith("Camera setup"):
            bar = [KEYS["quit"]]
        else:
            bar = [KEYS["stop"]]
        link.send(vis if vis.ndim == 2 else vis[:, :, 0], {"lines": link.lines, "step": link.step, "bar": [bar]})
    link.bar = link.step = None
    B.put, cv2.imshow, cv2.waitKey = put, imshow, link.key
    cv2.namedWindow = cv2.destroyAllWindows = lambda *a: None
    cv2.setMouseCallback = lambda name, f, param=None: setattr(link, "on_click", lambda x, y: f(cv2.EVENT_LBUTTONDOWN, x, y, 0, param))


def ask(t, cap, link, lines, bar, answers):
    """Show a card and wait for one of the keys in 'answers'."""
    link.bar = bar
    try:
        while True:
            B.show(cap, lines)
            if t.up:
                t.all_to(t.above_rest)                        # keep holding the plate
            t.messages()
            k = link.key()
            if k in answers:
                return k
    finally:
        link.bar = None


STEPS = 5
TOP_MAX = 44.0                                                # degrees, just inside the Teensy's 45
TOP_MARGIN = 3.0                                              # stay this far below the top you found


def calibrate(t, cap, cfg, link):
    """Measure the range together with the user. -> None if all went well, otherwise what went wrong."""
    def step(n, title):
        link.step = (n, STEPS, title)
        print(f"Calibration {n} of {STEPS}: {title}")
    try:
        if not t.up:
            step(1, "horizontal")
            if not B.raise_to_level(t, cap, cfg):
                return "Stopped."
        step(2, "the bottom")
        if not B.find_touchdown(t, cap, cfg):
            return "The bottom was not measured."
        step(3, "back up")
        level = t.zero_at
        if not B.move_all(t, level, cap) or not B.jog(t, cap, ["Are the cranks horizontal again?", "If not, correct it with ↑ and ↓, then press Enter"],
                                                      0.0, level + 15, step=0.5):
            return "Stopped."
        slip = t.above_rest - level
        t.set_zero()
        if abs(slip) > 1.5:
            cfg["down_deg"] = None                            # that measurement can't be trusted
            return f"The arms came back {abs(slip):.1f}° off: a motor skips steps, or a crank slips."
        step(4, "the top")
        level = t.zero_at
        if cfg["motor_max"]:                                  # close to the last top, the rest is yours
            if not B.move_all(t, level + max(0.0, min(TOP_MAX, cfg["motor_max"] + TOP_MARGIN) - 8.0), cap, "Press Space if anything is about to touch"):
                print("Stopped early: go on from here.")
        if not B.jog(t, cap, ["Is this the highest safe point?", "Go up with ↑, stop before anything touches, then press Enter"], level, level + TOP_MAX):
            return "The top was not measured."
        top = t.above_rest - level
        if not B.move_all(t, level, cap):
            return "Stopped."
        if top < 10.0:
            return f"Only {top:.0f}° up. Something is blocking the arms."
        step(5, "tilt check")
        B.MOTOR_MAX = top - TOP_MARGIN
        lift = B.highest_lift()
        while lift >= 0:
            r = B.MAX_TILT
            ring = [(r * math.sin(a), r * math.cos(a), lift, 0.25) for a in np.linspace(0, 2 * math.pi, 33)[1:]]
            ok = B.smooth_moves(t, cap, [(0, 0, lift, 0.6 + lift / 10), (0, r, lift, 1.0)] + ring, title="Tilting all the way round", ease=False)
            B.smooth_moves(t, cap, [(0, 0, lift, 1.0)], can_stop=False, title="Back to level")
            if ok:
                cfg["motor_max"], cfg["work_lift"], t.suspect = round(B.MOTOR_MAX, 1), lift, False
                B.save_cfg(cfg)
                print(f"Calibrated: bottom {cfg['down_deg']:.0f}°, top {top:.0f}°, working height {lift:.0f} mm.")
                return None
            lift -= 5
            B.MOTOR_MAX = max(B.plate_to_motors(0, r, max(lift, 0))[3], 10.0) + 0.5
        return "It binds even at level height. Check the joints."
    finally:
        link.step = None


def start(t, cap, cfg, link):
    """Start screen, calibration. -> True when the machine is ready."""
    if not cfg["front_edge"] and not B.camera_setup(cap, cfg):
        return False
    old = bool(cfg["down_deg"] and cfg["motor_max"])
    while True:
        bar = [("tab", 13, "CALIBRATE AND START", True, GREEN)]
        if old:
            bar.append(("tab", "s", "USE LAST CALIBRATION", False, CYAN))
        bar += [("tab", "c", "CAMERA SETUP", False, CYAN), KEYS["quit"]]
        k = ask(t, cap, link, ["Ready to start?", "Plate resting on the towers, no ball on it, 48 V on"], bar,
                (13, ord('q'), ord('c')) + ((ord('s'),) if old else ()))
        if k == ord('q'):
            return False
        if k == ord('c'):
            B.camera_setup(cap, cfg)
            continue
        break
    if k == ord('s'):
        if not B.raise_to_level(t, cap, cfg):
            return False
        if not t.suspect:
            return True
        k = ask(t, cap, link, ["The last calibration does not fit any more", "It needs a new one before it can bounce"],
                [("tab", 13, "CALIBRATE", True, GREEN), KEYS["quit"]], (13, ord('q')))
        if k == ord('q'):
            return False
    return finish_calibration(t, cap, cfg, link)


def finish_calibration(t, cap, cfg, link):
    why = calibrate(t, cap, cfg, link)
    if why is None:
        return True
    print("Calibration:", why)
    t.suspect = True
    if not t.up or t.above_rest != t.zero_at:                 # not at level: only the way down is left
        ask(t, cap, link, ["Calibration stopped", why, "The plate will go down now"], [("tab", 13, "OK", True, AMBER)], (13, ord('q')))
        return False
    k = ask(t, cap, link, ["Calibration not finished", why, "You can still balance the ball at this height"],
            [("tab", 13, "BALANCE ONLY", True, CYAN), KEYS["quit"]], (13, ord('q')))
    return k == 13


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--port", default="/dev/ttyACM0")
    args = ap.parse_args()
    cfg = B.load_cfg()
    B.MOTOR_MAX = cfg["motor_max"] or B.MOTOR_MAX
    t = B.Teensy(args.port)
    cap = B.open_camera(args.cam, B_W, B_H, cfg["exposure"])
    link = Link()
    use_our_window(link)
    log = None
    try:
        ready = start(t, cap, cfg, link)
        while ready:
            log = log or open_log()
            buddy = Buddy(t, cap, cfg, link, log)
            try:
                buddy.run()
            finally:
                buddy.save()
            ready = False
            if buddy.again:                                   # k: calibrate again
                B.smooth_moves(t, cap, [(0, 0, t.last_pose[2], 0.7), (0, 0, 0, 2.5)], can_stop=False, title="Going to level")
                k = ask(t, cap, link, ["Take the ball off the plate", "Then press Enter to calibrate"], [("tab", 13, "CALIBRATE", True, GREEN), KEYS["quit"]], (13, ord('q')))
                ready = k == 13 and finish_calibration(t, cap, cfg, link)
    except KeyboardInterrupt:
        pass
    finally:
        if log:
            log.close()
        t.cmd("X"); time.sleep(0.05)
        try:
            if t.zero_at or t.above_rest:                     # it has moved: put it down
                B.finish(t, cap, cfg)
        finally:
            link.close()


if __name__ == "__main__":
    main()
