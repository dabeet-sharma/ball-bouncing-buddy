#!/usr/bin/env python3
"""Ball Bouncing Buddy - the whole machine in one program and one window.

Run:  python3 buddy.py

  1. Calibration: it raises the plate, finds the bottom, the top, and checks the tilt. You confirm each step.
     Only the first time. After that it remembers: press Start, or just confirm horizontal if something was switched off.
  2. BALANCE: put the ball on the plate, choose a shape.
  3. BOUNCE: press B (or Start) and it starts by itself, or lift the ball 15-20 cm above the middle and drop it.

Everything can be clicked or dragged. In balance mode, click on the picture and the ball goes there.
Keys: arrows up / down = height,  left / right = speed or height by 1 mm,  + / - = size or number of hits,
space = pause,  h = settings,  F11 = full screen,  q = quit (the plate goes down).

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
from ui import Link, UP, DOWN, LEFT, RIGHT, GOALS

G = K.G
HEIGHT_MIN, HEIGHT_MAX = 80.0, 300.0
PRESETS = {"1": 120.0, "2": 200.0, "3": 250.0, "4": 300.0}          # quick keys; every mm in between works too
LEARN_AIM = 0.04                                    # how fast a landing spot that is always off the middle is corrected
AIM_MAX = 40.0                                       # mm, most it may aim beside the middle (20 was not enough on 24 Dec)
LEARN_AT = np.array([80.0, 150.0, 250.0, 350.0, 500.0])              # heights at which the extra push is remembered
PLATE_TOP = 32.0                                    # mm above level, highest point of a hit
PLATE_SPEED_MAX = 480.0                             # mm/s at contact, for the tall bounces
SUNK = 3.0                                          # mm; smaller differences are measuring noise
CROOKED = 2.5                                       # degrees off level that are worth a warning
GROWN = 1.0                                         # degrees more than right after setting zero: then the arms moved, not the table
VIEW_MARGIN = 11.0                                  # mm between a shape and the edge of the picture, or the ball gets out of sight
CLEAN, ROUGH = 8.0, 14.0                             # mm the sightings may be off the curve: to learn from it, to hit the ball
LEARN_BOUNCE = 0.05                                 # how fast the bounciness of the ball is learned...
LEARN_PUSH, LEARN_PUSH_FIRST = 0.10, 0.25           # ...and the extra push; faster for the first hits at a new height
SIDE_MAX = 88.0                                     # mm from the middle: further out it is not hit any more
QUICK_UP, QUICK_DOWN = 60.0, 60.0                   # ms, short strokes while the ball is still low
QUICK_SPEED = 335.0                                 # mm/s, plate speed for those
START_WAITS = [58.0, 50.0, 66.0, 42.0, 74.0]        # ms between the two pushes; it keeps the one that works best
STREAM_SPEED = 100.0                                # deg/s, a bit under how fast the Teensy follows a new tilt
MOTOR_SPEED = 440.0                                 # deg/s, the Teensy refuses timed moves above 460
GUESS_TIME = 0.6                                    # s: that long physics can tell where a ball is that the camera missed
SOFTER, LOW_HOP = 0.62, 45.0                         # soft landing: every bounce this much lower, until it only hops this high (mm)
SOFT_TIME, HOP_TIME = 4.0, 0.8                      # s: a soft landing takes at most this long; the last hops after it
HOP_TILT = 2.5                                      # degrees, most while it still hops: tilt can't hold a ball that is in the air
FREE_FALL_WAIT = 0.6                                # s without a sighting before a run is over


class Buddy:
    def __init__(self, t, cap, cfg, link, log):
        self.t, self.cap, self.cfg, self.link, self.log = t, cap, cfg, link, log
        self.ctl, self.path, self.eye, self.fly = C.Controller(), C.ShapePath(), K.Eye(cfg), K.Flight()
        B.load_learned(self.path)
        self.path.size = float(np.clip(cfg.get("shape_size", C.SIZE_START), C.SIZE_MIN, C.SIZE_MAX))     # as it was last time
        self.path.speed = round(float(np.clip(cfg.get("shape_speed", 1.0), C.SPEED_MIN, C.SPEED_MAX)), 1)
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
        self.bounce, self.aimed = K.BOUNCINESS, self.height
        old = cfg.get("bounce_push")
        self.extras = np.array(old if old and len(old) == len(LEARN_AT) else [-20.0] * len(LEARN_AT), float)     # -20: from 1800 hits
        self.level = list(cfg.get("bounce_level", (0.0, 0.0)))
        self.hold = None                                       # tilt that held the ball still before the last run
        self.lifts = np.arange(0.0, 37.0, 0.5)
        self.lift_deg = [B.plate_to_motors(0, 0, l)[0] for l in self.lifts]
        self.contact = self.planned = self.expect = self.land = None
        self.t_air = self.t_end = self.t_calm = self.t_up = self.t_held = 0.0
        self.start_wait, self.start_try, self.start_top = float(cfg.get("start_wait", START_WAITS[0])), 0, 0.0
        self.self_started = self.ran = False
        self.last_quick, self.last_v, self.last_in = True, 0.0, 0.0
        self.since = 0                                         # hits since the height was changed
        self.motors = list(t.last)                             # estimate of the real motor angles
        self.were = deque([self.motors], maxlen=5)             # ...and in the last few frames
        m = B.plate_to_motors(1.0, 0.0, K.BASE_LIFT)
        self.deg_per_deg = 1.0 / (m[2] - m[0])                 # plate tilt per degree of difference between two arms
        self.landings, self.rises = deque(maxlen=40), deque(maxlen=60)
        self.view, self.again, self.run_top = {}, False, []
        self.arc = self.leave = None                           # the ball's curve now, and the one after the next contact
        self.soft = self.then = None                           # why it is landing softly now, and what to do after that
        self.soft_height = self.soft_until = 0.0
        self.soft_hits, self.t_hop, self.soft_low = 0, 0.0, False
        self.search = B.NewBall()
        self.glimpse = None                                    # where a new ball was just seen (px), to look there first
        self.warned = self.told_sunk = 0.0
        self.heights, self.h0, t.sunk = [], None, 0.0          # real plate height, seen by the camera
        self.aim = list(cfg.get("bounce_aim", (0.0, 0.0)))     # mm it lands beside the middle on average: aim that much the other way
        self.report, self.notice = None, ("", 0.0)             # the last run in numbers, and something you should know
        self.can_bounce = not t.suspect and bounce_range_ok()
        link.on_set = self.set

    def check_level(self, still, now):
        """still: the tilt (roll, pitch) that holds the ball, so the plate really leans the other way. Tell the user when
        that is a lot. Everything still works, but there is less room to steer."""
        cfg, off = self.cfg, math.hypot(*still)
        cfg["crooked"] = round(off, 1)
        if off < (cfg.get("crooked_start") or 90.0):           # the first time after setting zero, or the table was levelled
            cfg["crooked_start"] = round(off, 1)
        if off > CROOKED and now - self.warned > 300:
            self.warned = now
            sides = [(abs(still[0]), "back" if still[0] < 0 else "front"), (abs(still[1]), "left" if still[1] > 0 else "right")]
            high = " and ".join(name for v, name in sides if v > 0.4 * off)
            what = "Quit, 48 V off and on, then set zero." if crooked_grew(cfg) else "Is the table level?"
            self.notice = (f"The plate leans {off:.1f}°: too high at the {high}. {what}", now + 12)

    def check_height(self, distance, seen, now):
        """The ball lies still on the plate: its size tells how high the plate really is. If steps got lost, the plate is
        lower than the motors were told, and the way down must be shorter. seen: part of the outline that is visible.
        With a poor outline the ball looks smaller than it is, so those pictures don't count."""
        if seen < 0.8:
            if seen < 0.7:
                self.heights = []
            return
        h = distance - 0.86 * self.lift.x                      # 0.86: measured at lift 0, 18 and 36
        self.heights = (self.heights + [h])[-60:]
        if len(self.heights) < 60 or np.std(self.heights) > 1.5:
            return
        h = float(np.median(self.heights))
        self.h0 = h if self.h0 is None else self.h0
        sunk = self.h0 - h
        self.t.sunk = sunk if sunk > SUNK else 0.0
        if sunk > 2 * SUNK and now - self.told_sunk > 60:
            self.told_sunk = now
            self.notice = (f"The plate sank {sunk:.0f} mm: motor steps got lost. Quit soon, then set zero again.", now + 12)

    # ---------------- balancing ----------------
    def control(self, dt, seen, trust, cap_deg):
        """Physics + camera -> tilt, limited in size and speed."""
        want = [0.0, 0.0]
        if self.paused and self.mode == "BALANCE":             # (when bouncing, pause only means no hits: the ball stays in the middle)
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
        if self.ctl.est and self.path.key:
            self.path.wait_for(*self.ctl.est[:2], k < 1.0, dt)
        step = B.MAX_TILT_RATE * dt
        self.tilt = [a + max(-step, min(step, k * w - a)) for a, w in zip(self.tilt, want)]

    def balance_step(self, gray, now, dt):
        cfg, (h, w) = self.cfg, gray.shape
        r_calc = B.expected_radius(self.lift.x, cfg)
        self.path.room = self.size_max()
        _, mask = B.find_ball(gray, B.ball_threshold(gray, cfg), cfg["min_r"], cfg["dark"], cfg["max_r"])
        ball = None
        if self.ctl.est:
            gx, gy = B.plate_mm_to_px(*self.ctl.est[:2], w, h, cfg, self.lift.x)
            ball = B.track_ball(gray, mask, gx, gy, r_calc * (self.ball_r or 1.0))
        elif self.glimpse:                                     # seen one frame ago: much faster than searching everywhere
            ball = B.track_ball(gray, mask, *self.glimpse)
        if ball is None:
            ball = self.search.look(gray, mask, r_calc, self.ball_r if self.ctl.est else None)
        self.glimpse = ball[:3] if ball else None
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
        if self.ctl.resting and ball and self.lift.there:
            self.check_height(math.sqrt((self.eye.f20 / ball[2]) ** 2 + 400.0) / K.HEIGHT_SCALE, ball[3], now)
        else:
            self.heights = []
        if self.ctl.resting:
            self.check_level(self.ctl.calm, now)
        self.phase = ("PAUSED" if self.paused else "looking for the ball" if not self.ctl.est
                      else "holding still" if self.ctl.resting else self.path.name)
        self.msg = ("Calibrate first, then it can bounce" if now - self.sorry < 4 else
                    "" if self.ctl.est or self.paused else "Put the ball on the plate")
        self.view = dict(ball=ball, xy=self.ctl.est, z=None, lift=self.lift.x)

    # ---------------- bouncing ----------------
    def go_ready(self, now, note="ready"):
        self.phase, self.note, self.t_end, self.t_calm = "READY", note, now, 0.0
        self.contact = self.planned = self.expect = self.land = self.arc = self.leave = None
        self.fly.clear(); self.ctl.reset()
        self.tilt = [0.0, 0.0]

    def land_softly(self, now, why, then=None):
        """Stop bouncing without dropping the ball: keep steering it, but let every bounce be lower than the one before.
        then: what comes after that, 'balance', 'pause' or 'quit'."""
        self.then, self.armed = then or self.then, False
        if self.phase != "AIR" or not self.hits:
            self.go_ready(now, f"end {why}")
        elif not self.soft:
            self.soft, self.soft_height, self.soft_until, self.soft_hits = why, SOFTER * self.aimed, now + SOFT_TIME, 0
            self.soft_low = False

    def after_landing(self, now):
        """The ball only hops a little now: do what was asked for."""
        then, self.then = self.then, None
        if then == "balance": self.set_mode("BALANCE", now)
        elif then == "pause": self.paused = True
        elif then == "quit": self.running = False

    @property
    def target(self):
        """The height the next hit is for."""
        return self.soft_height if self.soft else self.height

    def end_run(self, now, why):
        if self.hits:
            print(f"{self.hits} hits ({why}).")
            record = self.hits > self.best
            if record:
                self.best = self.cfg["best_hits"] = self.hits
            tops = [r for r in self.run_top if r[0] == self.aimed]
            self.report = dict(hits=self.hits, record=record, why=why, at=now, goal=self.aimed,
                               top=float(np.median([r[1] for r in tops])) if len(tops) > 2 else None)
        self.go_ready(now, f"end {why} hits {self.hits}")
        self.soft = None
        self.armed = self.auto and not self.then

    def guess(self, t):
        """Where the ball must be in a picture taken at time t, from its curve and the last hit. -> x, y, distance, or None.
        Without it a ball that was missed around the hit stayed lost for up to 0.35 s (24 Dec 17:46)."""
        if self.phase != "AIR" or not self.rest or not self.hits or not self.arc:
            return None
        arc = self.arc
        if self.leave and t > self.leave[0]:                   # it has left the plate since
            arc = self.leave
        if t - arc[0] > GUESS_TIME:                            # too long ago to be sure
            return None
        x, y, z = K.where(arc, t)
        if z < -25:                                            # it bounced without a hit
            return None
        return x + K.LEAN_X * z, y + K.LEAN_Y * z, z + self.rest

    def bounce_step(self, gray, now, dt):
        ball = self.eye.look(gray, self.guess(now - K.CAM_LATENCY))
        z = None
        if ball and self.rest:
            z = ball[2] - self.rest
            ball = (ball[0] - K.LEAN_X * z, ball[1] - K.LEAN_Y * z, ball[2], ball[3])
        self.land = None
        if self.then and self.phase != "AIR" and now - self.t_end > HOP_TIME:
            self.after_landing(now)
            if self.mode != "BOUNCE" or not self.running:
                return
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
        if z is not None and z > 12:
            self.t_hop = now
        self.control(dt, ball[:2] if low else None, 1.0, HOP_TILT + math.hypot(*self.level) if now - self.t_hop < 0.12 else K.TILT_TOTAL)
        if z is not None and z > 6:                           # still hopping: don't learn 'level' from that
            self.ctl.push = level
        if now > self.busy_until:
            self.t.pose(*self.tilt, self.lift.x)
        self.ctl.applied(*self.tilt, dt)
        e = self.ctl.est
        calm = bool(e and ball and self.lift.there and math.hypot(e[0], e[1]) < 15 and math.hypot(e[2], e[3]) < 40)
        self.sizes = (self.sizes + [ball[2]])[-100:] if calm else []
        if calm and abs(z or 0.0) < 5:
            self.check_height(ball[2], ball[3][3], now)
        else:
            self.heights = []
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
        good = good and math.dist(self.ctl.calm or self.tilt, self.tilt) < 0.3 and math.hypot(*self.tilt) < 5.4   # plate steady too
        self.t_calm = (self.t_calm or now) if good else 0.0
        if self.t_calm and now - self.t_calm > 0.3 and now - self.t_end > 1.0:
            still = list(self.ctl.calm or self.tilt)          # the tilt that holds it still IS the true level
            if self.hold and self.ran:
                moved = math.dist(still, self.hold)
                self.note += f" level moved {moved:.2f}"
                if moved > 1.2:
                    self.notice = (f"The plate tilted {moved:.1f}° during that run. Check that no crank slipped.", now + 12)
                    print(f"NOTE: the plate's level moved {moved:.1f} degrees during that run: a motor lost steps, or a crank slipped.")
            self.check_level(still, now)
            self.hold, self.ran = still, False
            self.level = [-still[0], -still[1]]
        if self.paused:
            self.msg = "Paused"
        elif not e:
            self.msg = "Put the ball on the plate"
        elif self.rest is None:
            self.msg = "Getting to know the ball…"
        elif self.armed:
            self.msg = "Get ready…"
            if self.t_calm and now - self.t_calm > 0.35 and now > self.busy_until:
                self.launch(now)
        else:
            self.msg = ""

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
            self.notice = ("Not enough range to start by itself. Calibrate again.", now + 8)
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
        self.msg = "Hold it 15 to 20 cm above the middle"
        if ball and z is not None:
            self.fly.add(now - K.CAM_LATENCY, ball[0], ball[1], z)
            c, off = self.fly.curve(8), math.hypot(*ball[:2])
            if z > 90 and off < 45:
                self.t_up = self.t_up or now
                if now - self.t_up > 0.4:
                    self.msg = f"Let go!   {z / 10:.0f} cm"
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
        self.msg = "Landing softly…" if self.soft else ""
        t_img, fly, pose = now - K.CAM_LATENCY, self.fly, (0.0, 0.0)
        if self.expect and t_img > self.expect + 0.012:       # it landed without a hit: a new flight
            if self.arc:                                       # a still plate: it leaves slower than it came
                x, y, z0 = K.where(self.arc, self.expect)
                v = self.bounce * abs(self.arc[2] - G * (self.expect - self.arc[0]))
                self.leave = (self.expect, z0, v, x, 0.0, y, 0.0)
            self.contact, self.planned, self.expect = self.expect, None, None
            fly.clear()
        if ball and (self.contact is None or t_img > self.contact + 0.015):
            fly.add(t_img, ball[0], ball[1], z)
        c = fly.curve()
        if c and c[7] < (ROUGH if self.hits else CLEAN):
            self.arc = c
            if self.leave and c[0] > self.leave[0]:
                self.leave = None
            top = c[1] + c[2] ** 2 / (2 * G) if c[2] > 0 else 0.0
            if self.self_started and self.hits == 0:
                self.start_top = max(self.start_top, top if len(fly.p) >= 6 else 0.0)
            if self.contact and self.planned and len(fly.p) >= 8 and c[7] < CLEAN:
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
                    self.notice = ("Six starts failed. Drop the ball from 15 to 20 cm instead.", now + 10)
                    print("Six starts in a row failed. Drop the ball by hand, or press START to try again.")
            else:
                self.phase, self.t_up, self.note = "HAND", 0.0, "not a drop"
                fly.clear()
        elif now - newest > FREE_FALL_WAIT:
            self.end_run(now, "lost the ball" if not self.soft_hits else self.soft)
        elif self.soft and now > self.busy_until and (self.soft_low or now > self.soft_until):
            self.end_run(now, self.soft)
        elif started and len(fly.p) == fly.p.maxlen and now > self.busy_until + 0.3 and max(p[3] for p in fly.p) < 8:
            self.end_run(now, "the ball stopped")
        if self.phase == "AIR" and now > self.busy_until:
            for part in (1.0, 0.7, 0.4, 0.0):
                if self.t.pose(part * pose[0], part * pose[1], self.low()):
                    break

    def judge(self, c, top):
        """How well did the last hit go? Learn the true level from it."""
        v_plate, v_in, vx, vy, roll, pitch, quick = self.planned
        v0 = c[2] + G * (c[0] - self.contact)
        got = (v0 - v_plate) / (v_in + v_plate)
        if not quick and 0.4 < got < 1.1:                      # else the camera missed something: learn nothing from it
            push = (1 + self.bounce) * (v_in + v_plate)
            for k, (v, v_now, asked) in enumerate(((vy, c[6], roll), (vx, c[4], pitch))):
                off = math.degrees((K.GRIP * v - v_now) / push) - K.TILT_WORKS * asked
                self.level[k] += K.LEARN_LEVEL * (max(-3.0, min(3.0, off / K.TILT_WORKS)) - self.level[k])
            self.cfg["bounce_level"] = [round(v, 3) for v in self.level]
        self.note, self.planned = f"out {v0:.0f} e {got:.2f} top {top:.0f}", None

    def need(self, v_in):
        """Plate speed at contact that sends the ball to the chosen height."""
        return (K.speed_for(self.target) - self.bounce * v_in) / (1 + self.bounce) + self.extra

    @property
    def extra(self):
        """Extra plate speed (mm/s) this height needs, learned from earlier bounces near it."""
        return float(np.interp(self.target, LEARN_AT, self.extras))

    def learn_extra(self, height, more):
        """The bounce that aimed for 'height' needed this much more. Heights close by learn along with it."""
        near = np.exp(-((LEARN_AT - height) / 90.0) ** 2)
        self.extras = np.clip(self.extras + more * near / np.interp(height, LEARN_AT, near), -140.0, 120.0)
        self.cfg["bounce_push"] = [round(float(v), 1) for v in self.extras]

    def with_speed(self, land):
        """The same landing, with the speed that belongs to its time in the air since the last contact."""
        air = land[0] - self.contact if self.contact else 0.0
        v = K.speed_in(air)
        return (*land[:3], v, *land[4:]) if 0.25 < air < 0.9 and abs(v - land[3]) < 0.35 * land[3] else land

    @staticmethod
    def up_time(v):
        """Milliseconds for the stroke: a little longer for the fast ones, to be gentle on the gears."""
        return K.UP_MS + 15.0 * max(0.0, min(1.0, (v - 250.0) / 200.0))

    def low(self):
        """Where the plate waits: lower for tall bounces, because they need a longer run-up."""
        if self.hits < 2:
            return K.BASE_LIFT
        v = min(PLATE_SPEED_MAX, max(20.0, self.need(0.94 * K.speed_for(self.target)) + 15.0))
        return max(2.0, min(K.BASE_LIFT, PLATE_TOP - 2 * v * self.up_time(v) * 1e-3 / math.pi))

    def plan(self, c, land, now):
        """Get the plate ready for the next landing, and hit at the right moment. -> tilt to wait with"""
        land = self.with_speed(land)
        need = self.need(land[3])
        quick = land[3] < 1150.0                               # still low: short, fast strokes
        there = (land[0], land[1] + self.aim[0], land[2] + self.aim[1], *land[3:])
        _, _, roll, pitch = K.plan_hit(there, self.target, self.bounce, self.level, self.extra, PLATE_SPEED_MAX)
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
        hit = self.with_speed(K.landing(c, lift - K.BASE_LIFT + stroke / 2) or land)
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
        if self.contact and self.planned is None and self.hits and not self.soft_hits:    # true height of the last bounce, from its time in the air
            air = hit[0] - self.contact
            rise = G * air * air / 8
            self.rises.append(rise)
            self.run_top.append((self.aimed, rise))
            miss = max(-150.0, min(150.0, math.sqrt(2 * G * self.aimed) - G * air / 2))   # the height it was hit for, not today's wish
            at_limit = self.last_v >= PLATE_SPEED_MAX if miss > 0 else self.last_v <= 20.0    # can't push harder / softer
            got = (K.speed_out(air) - self.last_v) / (self.last_in + self.last_v)
            if not self.last_quick and 0.1 < air < 0.9 and 0.45 < got < 1.1:      # else a contact was missed
                if not at_limit:
                    rate = max(LEARN_PUSH, min(LEARN_PUSH_FIRST, 0.5 / max(1, self.since)))
                    self.learn_extra(self.aimed, rate * miss / (1 + self.bounce))
                if 0.5 < got < 1.0:
                    self.bounce += LEARN_BOUNCE * (got - self.bounce)
        if self.hits == 0:
            self.run_top = []
        if not self.soft:
            self.since = 0 if self.hits == 0 or abs(self.height - self.aimed) > 15 else self.since + 1
            self.hits, self.aimed, self.soft_hits = self.hits + 1, self.height, 0
        rest = (0, 0, self.low())
        down = max(down, down * motor_speed(goal, B.plate_to_motors(*rest), down) / MOTOR_SPEED)
        self.t.timed(down, *rest)
        self.busy_until = max(go, now) + (up + down) / 1000.0 + 0.004
        if self.self_started and self.hits == 1:               # this rhythm works, remember it
            self.cfg["start_wait"], self.start_try = self.start_wait, 0
        self.ran, self.last_quick, self.last_v, self.last_in = True, quick, v, hit[3]
        self.contact, self.planned, self.expect = hit[0], (v, hit[3], hit[4], hit[5], peak[0], peak[1], quick), None
        self.landings.append((hit[1], hit[2]))
        self.leave = (hit[0], lift - K.BASE_LIFT + stroke / 2, fly_ms * G / 2000.0, hit[1], -1000.0 * hit[1] / fly_ms, hit[2], -1000.0 * hit[2] / fly_ms)
        if not quick and self.hits > 4 and not self.soft:
            self.aim = [max(-AIM_MAX, min(AIM_MAX, a + LEARN_AIM * max(-30.0, min(30.0, p)))) for a, p in zip(self.aim, hit[1:3])]
            self.cfg["bounce_aim"] = [round(a, 2) for a in self.aim]
        self.fly.clear()
        self.note = (f"{'soft' if self.soft else 'hit'} {self.hits} x {hit[1]:.0f} y {hit[2]:.0f} vin {hit[3]:.0f} vplate {v:.0f} up {up:.0f} "
                     f"tilt {peak[0]:+.2f} {peak[1]:+.2f} level {self.level[0]:+.2f} {self.level[1]:+.2f} goal {self.target:.0f}")
        if self.soft:                                          # the next one lower still
            self.soft_height, self.soft_hits = max(20.0, SOFTER * self.soft_height), self.soft_hits + 1
            self.soft_low = G * (fly_ms / 1000.0) ** 2 / 8 < LOW_HOP      # how high it really hops after this one
        elif self.goal and self.hits >= self.goal:
            self.land_softly(now, "goal reached")
        return roll, pitch

    # ---------------- keys and buttons ----------------
    def set_mode(self, mode, now):
        if mode == self.mode:
            return
        if mode == "BOUNCE" and not self.can_bounce:
            self.sorry = now
            print("Bouncing needs a finished calibration with enough range. Press k to calibrate.")
            return
        if self.phase == "AIR" and self.hits:                  # first bring the ball down
            self.land_softly(now, "stopped", "balance")
            return
        if self.mode == "BOUNCE" and self.hits and now - self.t_end < HOP_TIME:     # it still hops
            self.then = "balance"
            return
        self.then = None
        self.mode, self.armed, self.auto = mode, False, False
        self.path.choose(None); self.path.reset(); self.ctl.reset(); self.fly.clear()
        self.eye.last, self.sizes, self.rest, self.ball_r, self.glimpse = None, [], None, None, None
        self.hits, self.landings, self.rises = 0, deque(maxlen=40), deque(maxlen=60)
        self.lift.goal = K.BASE_LIFT if mode == "BOUNCE" else self.work_lift
        self.phase = "READY" if mode == "BOUNCE" else "BALANCE"
        self.t_end = now

    def set(self, name, value):
        """A slider, switch or tap in the window. Everything is checked here, whatever the window sends."""
        cfg, now = self.cfg, time.time()
        if name == "spot":                                     # tapped on the picture: take the ball there
            if self.mode == "BALANCE" and self.ctl.est:
                self.path.choose(None)
                self.path.go_to(*B.ball_to_plate_mm(value[0], value[1], B_W, B_H, cfg, self.lift.x))
            return
        value = float(value)
        if not math.isfinite(value):
            return
        clip = lambda lo, hi, digits=0: round(max(lo, min(hi, value)), digits)
        if name == "height": self.height = cfg["bounce_height"] = clip(HEIGHT_MIN, HEIGHT_MAX)
        elif name == "goal": self.goal = cfg["bounce_goal"] = int(clip(0, 1000))
        elif name == "auto": self.auto = bool(value)
        elif name == "lift":
            if self.mode == "BALANCE" and not self.t.suspect: self.lift.goal = self.work_lift = clip(0.0, self.lift_top)
        elif name == "size": self.path.size = cfg["shape_size"] = clip(C.SIZE_MIN, self.size_max())
        elif name == "speed": self.path.speed = cfg["shape_speed"] = clip(C.SPEED_MIN, C.SPEED_MAX, 1)
        elif name == "gain": cfg["gain"] = clip(0.1, 3.0, 1)
        elif name == "dark_pct": cfg["dark_pct"] = int(clip(40, 97))
        elif name in ("trim_roll", "trim_pitch"): cfg[name] = clip(-2.0, 2.0, 1)
        elif name == "show_data": cfg["show_data"] = bool(value)

    def size_max(self):
        """Biggest shape the camera can follow: a low plate is close to the camera, so it sees less of it."""
        return min(C.SIZE_MAX, B_H / 2 * B.view_scale(self.cfg, self.lift.x) - VIEW_MARGIN)

    def key(self, k, now):
        ch, cfg, bal = chr(k), self.cfg, self.mode == "BALANCE"
        up = 1 if k == UP or ch == 'u' else -1 if k == DOWN or ch == 'j' else 0
        more = 1 if ch in '+=]' else -1 if ch in '-_[' else 0
        fast = 1 if k == RIGHT or ch == '.' else -1 if k == LEFT or ch == ',' else 0
        if ch == 'q':
            if self.phase == "AIR" and self.hits: self.land_softly(now, "stopped", "quit")
            else: self.running = False
        elif ch == 'n': self.set_mode("BALANCE", now)
        elif ch == 'm': self.set_mode("BOUNCE", now)
        elif ch == 'k':
            if self.phase != "AIR":
                self.again, self.running = True, False
        elif ch == ' ':
            if self.phase == "AIR" and self.hits:
                self.auto = False
                self.land_softly(now, "paused", "pause")
                return
            self.paused = not self.paused
            if self.paused and self.phase in ("AIR", "HAND"): self.end_run(now, "paused")
            if self.paused: self.armed = self.auto = False
        elif ch in 'gt': self.set("gain", cfg["gain"] + (0.1 if ch == 't' else -0.1))
        elif ch in 'fv': self.set("dark_pct", cfg["dark_pct"] + (1 if ch == 'v' else -1))
        elif ch in 'wszx':
            n = "trim_roll" if ch in 'ws' else "trim_pitch"
            self.set(n, cfg[n] + (0.1 if ch in 'wx' else -0.1))
        elif ch == 'l': self.path.learned = {}
        elif bal:
            if ch in C.SHAPES: self.path.choose(ch)
            elif ch == '0': self.path.choose(None)
            elif up: self.set("lift", self.lift.goal + up)
            elif more: self.set("size", self.path.full + 2 * more)
            elif fast: self.set("speed", self.path.speed + 0.1 * fast)
        elif ch == 'b':
            if self.phase == "AIR" or self.armed:
                self.auto = False
                if self.phase == "AIR": self.land_softly(now, "stopped")
                self.armed = False
            else:
                self.paused, self.armed, self.start_try = False, True, 0
                if self.phase == "HAND": self.go_ready(now)
        elif ch == 'a': self.auto = not self.auto
        elif ch in PRESETS: self.set("height", PRESETS[ch])
        elif up: self.set("height", 10 * round((self.height + 10 * up) / 10))
        elif fast: self.set("height", self.height + fast)
        elif more:
            i = min(range(len(GOALS)), key=lambda n: abs((GOALS[n] or 1e6) - (self.goal or 1e6)))
            self.set("goal", GOALS[max(0, min(len(GOALS) - 1, i + more))])

    def save(self):
        self.cfg["work_lift"] = self.work_lift if not self.t.suspect else self.cfg["work_lift"]
        B.save_cfg(self.cfg); B.save_learned(self.path)

    # ---------------- what the windows show ----------------
    def state(self, now):
        cfg, v, bal = self.cfg, self.view, self.mode == "BALANCE"
        px = lambda x, y, lift=self.lift.x: B.plate_mm_to_px(x, y, B_W, B_H, cfg, lift)
        ball, xy, z = v.get("ball"), v.get("xy"), v.get("z")
        s = dict(mode=self.mode, phase_id=self.phase, paused=self.paused, fps=self.fps, msg=self.msg, armed=self.armed, auto=self.auto,
                 phase={"READY": "ready" if self.rest and self.ctl.est else "waiting for the ball", "HAND": "waiting for the drop", "AIR": "bouncing"}.get(self.phase, self.phase),
                 edges=(cfg["front_edge"], cfg["right_edge"]), mmpp=B.view_scale(cfg, self.lift.x), hits=self.hits, best=self.best,
                 goal=self.goal, height=self.height, gain=cfg["gain"], dark_pct=cfg["dark_pct"], trim=(cfg["trim_roll"], cfg["trim_pitch"]),
                 shape=self.path.next_key or "0", size=self.path.full, rate=self.path.speed, lift=self.lift.x, lift_goal=self.lift.goal,
                 lift_top=self.lift_top, tilt=tuple(self.tilt), motors=tuple(self.t.last), level=tuple(self.level), extra=self.extra,
                 landings=list(self.landings), rises=list(self.rises), z=z, ball_px=tuple(ball) if ball else None,
                 x=xy[0] if xy else None, y=xy[1] if xy else None, can_bounce=self.can_bounce, height_range=(HEIGHT_MIN, HEIGHT_MAX),
                 size_range=(C.SIZE_MIN, self.size_max()), speed_range=(C.SPEED_MIN, C.SPEED_MAX), show_data=cfg.get("show_data", True),
                 report=self.report if self.report and now - self.report["at"] < 6 else None, spot=self.path.at_spot,
                 ready=bool(self.rest and self.ctl.est), notice=self.notice[0] if now < self.notice[1] else "")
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
            if self.path.active or self.path.at_spot:
                s["target"] = px(*tgt)
                if self.path.key and self.path.r > 1:
                    f, (ox, oy) = C.SHAPES[self.path.key][1], (g.x for g in self.path.spot)
                    s["path"] = [px(ox + self.path.r * a, oy + self.path.r * b) for a, b in (f(i / 90) for i in range(90))]
            if not ball or self.ctl.rejected:
                s["ghost"] = (*px(*self.ctl.est[:2]), B.expected_radius(self.lift.x, cfg))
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
            self.note = ""                                     # (a key below may write the first note of the next line)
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


def crooked_grew(cfg):
    """Does the plate lean more than right after setting zero? Then steps got lost or a crank slipped."""
    return (cfg.get("crooked") or 0.0) - (cfg.get("crooked_start") or 0.0) > GROWN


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


def use_our_window(link):
    """The start-up steps in balance.py draw with OpenCV; show them in our window instead."""
    def put(vis, lines, **_):
        link.lines = [str(s) for s in lines if s]

    def imshow(name, vis):
        lines = [s for s in link.lines if not s.startswith(("cranks at ", "raised "))]
        reading = next((s for s in link.lines if s not in lines), "")
        first = lines[0] if lines else ""
        pick = first.startswith("Where is")
        if link.bar:
            bar = link.bar
        elif pick:
            bar = [QUIT]
        elif first.endswith("?") and link.leaving:             # the last question, it is quitting already
            bar = [("primary", 13, "Yes, it rests"), ("jog", 0, "")]
        elif first.endswith("?"):
            bar = [("primary", 13, "Yes, continue"), ("jog", 0, ""), QUIT]
        else:
            # it moves by itself: the same screen, with Stop where "Yes, continue" was
            bar = [("jog off", 0, ""), ("danger", " ", "Stop") if "Space" in " ".join(lines) else ("none", 0, ""), ("none", 0, "Quit")]
        link.send(vis if vis.ndim == 2 else vis[:, :, 0],
                  {"lines": lines, "reading": reading, "step": link.step, "bar": bar, "pick": pick, "leaving": link.leaving})
    link.bar = link.step = None
    link.leaving = False
    B.put, cv2.imshow, cv2.waitKey = put, imshow, link.key
    cv2.namedWindow = cv2.destroyAllWindows = lambda *a: None
    cv2.setMouseCallback = lambda name, f, param=None: setattr(link, "on_click", lambda x, y: f(cv2.EVENT_LBUTTONDOWN, x, y, 0, param))


QUIT = ("quiet", "q", "Quit")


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
        if not B.move_all(t, level, cap) or not B.jog(t, cap, ["Are the cranks horizontal again?", "If not, correct them with the arrows."],
                                                      level - 15, level + 15, step=0.5):
            return "Stopped."
        slip = t.above_rest - level
        t.set_zero()
        if abs(slip) > 1.5:
            cfg["down_deg"] = None                            # that measurement can't be trusted
            return f"The arms came back {abs(slip):.1f}° off. Lower it only until it just touches, and check the crank screws."
        step(4, "the top")
        level = t.zero_at
        if cfg["motor_max"]:                                  # close to the last top, the rest is yours
            if not B.move_all(t, level + max(0.0, min(TOP_MAX, cfg["motor_max"] + TOP_MARGIN) - 8.0), cap, "Press Space if anything is about to touch"):
                print("Stopped early: go on from here.")
        if not B.jog(t, cap, ["Is this the highest safe point?", "Go up with the up arrow. Stop before anything touches."], level, level + TOP_MAX):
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
    """Start screen. -> True when the machine is ready.
    Nothing was switched off since the last run: go on with the same zero. Otherwise: you confirm horizontal, the
    bottom and the top are remembered. A full calibration is only needed the first time, or when you want it."""
    if not cfg["front_edge"] and not B.camera_setup(cap, cfg):
        return False
    known = bool(cfg["down_deg"] and cfg["motor_max"])
    pos, parked = t.where(), cfg.get("parked")
    same = bool(known and cfg.get("bottom_seen") and parked and pos and max(abs(p + parked) for p in pos) < 0.1)
    held_up = bool(pos and not same and max(map(abs, pos)) > 0.05 and max(pos) > 8.0 - (cfg["down_deg"] or 55.0))
    crooked = cfg.get("crooked") or 0.0
    more = [("quiet", "c", "Camera setup"), QUIT]
    while True:
        if same:
            lines = ["Welcome back", "It still knows its zero and its range from last time.", "• 48 V stayed on since then", "• No ball on the plate"]
            if crooked > CROOKED and crooked_grew(cfg):
                lines[1] = f"The plate was {crooked:.1f}° crooked. To straighten it: 48 V off and on again, then set zero."
            bar = [("primary", 13, "Start"), ("plain", "z", "Set zero again")]
        else:
            lines = ["Ready to start?", "You only confirm horizontal. The bottom and top are remembered." if known else "Check these three things first.",
                     "• Plate resting on the towers", "• No ball on the plate", "• 48 V power switched on"]
            if held_up:
                lines[1] = "The motors may still hold the plate up. Support it and switch the 48 V off and on, so it rests on the towers."
            bar = [("primary", "z", "Set zero and start"), ("plain", "k", "Full calibration")] if known else [("primary", "k", "Calibrate and start")]
        k = ask(t, cap, link, lines, bar + more, [13, ord('q'), ord('c')] + [ord(b[1]) for b in bar if b[1] != 13])
        if k == ord('q'):
            return False
        if k != ord('c'):
            break
        B.camera_setup(cap, cfg)
    if k == 13:                                               # Enter = the blue button
        k = 13 if same else ord('z') if known else ord('k')
    cfg["parked"] = None                                      # from here on it moves
    B.save_cfg(cfg)
    if k == 13:
        t.recall(parked)
        return B.move_all(t, t.zero_at, cap)
    if k == ord('z'):
        if not B.raise_to_level(t, cap, cfg):
            return False
        cfg["crooked"], cfg["crooked_start"] = 0.0, None
        if not t.suspect:
            return True
        k = ask(t, cap, link, ["Really horizontal?", f"It took {t.above_rest:.0f}° to get here, last time {cfg['down_deg']:.0f}°. That is fine if the plate started higher or lower.",
                               "If you are not sure, do the full calibration."],
                [("primary", 13, "Yes, start"), ("plain", "k", "Full calibration"), QUIT], (13, ord('k'), ord('q')))
        if k == 13:
            t.suspect = False
            return True
        if k == ord('q'):
            return False
    cfg["crooked"], cfg["crooked_start"] = 0.0, None
    return finish_calibration(t, cap, cfg, link)


def remember_parked(t, cfg):
    """After the way down: if the plate really is where it belongs, the next start needs no calibration."""
    pos = t.where()
    down = t.zero_at - t.above_rest
    if t.up and not t.suspect and cfg["down_deg"] and cfg["motor_max"] and abs(down - cfg["down_deg"]) < 0.05 \
            and pos and max(abs(p + down) for p in pos) < 0.05:
        cfg["parked"] = round(down, 3)
    B.save_cfg(cfg)


def finish_calibration(t, cap, cfg, link):
    why = calibrate(t, cap, cfg, link)
    if why is None:
        return True
    print("Calibration:", why)
    t.suspect = True
    if not t.up or t.above_rest != t.zero_at:                 # not at level: only the way down is left
        ask(t, cap, link, ["Calibration stopped", why, "The plate will go down now."], [("primary", 13, "OK")], (13, ord('q')))
        return False
    k = ask(t, cap, link, ["Calibration not finished", why, "You can still balance the ball at this height."],
            [("primary", "t", "Try again"), ("plain", 13, "Balance only"), QUIT], (13, ord('q'), ord('t')))
    if k == ord('t'):                                         # still at level: measure the bottom and the top again
        return finish_calibration(t, cap, cfg, link)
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
                time.sleep(max(0.0, min(0.5, buddy.busy_until - time.time())))      # finish the last hit: stopping dead loses steps
                buddy.save()
            ready = False
            if buddy.again:                                   # k: calibrate again
                B.smooth_moves(t, cap, [(0, 0, t.last_pose[2], 0.7), (0, 0, 0, 2.5)], can_stop=False, title="Going to level")
                k = ask(t, cap, link, ["Take the ball off the plate", "Then the calibration can start."], [("primary", 13, "Calibrate"), QUIT], (13, ord('q')))
                ready = k == 13 and finish_calibration(t, cap, cfg, link)
    except KeyboardInterrupt:
        pass
    finally:
        if log:
            log.close()
        t.cmd("X"); time.sleep(0.05)
        link.leaving, link.on_set = True, None
        try:
            if t.zero_at or t.above_rest:                     # it has moved: put it down
                B.finish(t, cap, cfg, look=not link.gone and not t.suspect)
                remember_parked(t, cfg)
        finally:
            link.close()


if __name__ == "__main__":
    main()
