"""Ball Bouncer - ball physics, control and shapes (used by buddy.py; no camera or motors in here).

Tilt convention is the same as balance.py: roll > 0 raises the BACK, pitch > 0 raises the RIGHT,
x = toward the right (M4), y = toward the back (M3), in mm.

How it thinks: a rolling ball speeds up by ROLL_ACC for every degree of tilt. The controller knows
which tilts it sent, so it always has its own idea of where the ball should be. The camera only
corrects that idea. If the camera loses the ball for a moment, the physics carries on. The same
physics looks DELAY seconds ahead, because that is how late the plate reacts.
"""
import cmath
import math
from collections import deque

KP = 0.100                   # degrees of tilt per mm of ball offset
KD = 0.050                   # degrees per (mm/s) of ball speed
ROLL_ACC = 85.0              # mm/s^2 the ball gains per degree of tilt (measured from the 24 Dec log; theory 3/5 g = 103)
DELAY = 0.060                # s from 'the ball moved' to 'the plate reacted' (camera + USB + motors)
OBSERVER = 9.0               # how fast the camera corrects the physics (rad/s): lower = smoother
LEVEL_MAX = 4.5              # most the learned 'true level' may differ from zero, degrees (3.5 was seen on 24 Dec)
COAST = 0.6                  # s to keep going on physics alone when the camera loses the ball
JUMP = 8.0                   # mm; a ball can't be further than this from where physics expects it one frame later
JUMP_GROW = 150.0            # mm/s; ...plus this much for every second it was hidden
MOVED = 0.15                 # s; but if it is seen steadily somewhere else this long, someone moved it: believe it
FIRST_LOOK = 4               # frames in a row a new ball must be seen in one place before we believe it
PLATE_EDGE = 100.0           # mm; if the ball is predicted past this, it has fallen off

# ---------------- resting: ball still and near the middle -> hold the plate still ----------------
REST_POS, REST_SPEED, REST_TIME = 3.0, 6.0, 0.6      # mm, mm/s, s: start holding
WAKE_POS, WAKE_SPEED = 6.0, 15.0                     # mm, mm/s: start balancing again

# ---------------- shapes ----------------
SIZE_MIN, SIZE_MAX, SIZE_START = 10.0, 55.0, 28.0    # mm from the middle to the corners
SPEED_MIN, SPEED_MAX = 0.3, 2.0
LEARN = 0.35                 # how much of the error that repeats every lap is corrected per lap (0 = off)
LEARN_WAVES = 8              # detail of the correction: this many waves per lap, both ways round
LEARN_HZ = 1.2               # corrections faster than this are learned more and more carefully
LEARN_MAX = 18.0             # mm, most a correction may move the target
SPOT_SPEED = 45.0                                    # mm/s, moving to a place you picked
RAMP = 1.5                                           # seconds to grow / shrink a shape
BEHIND, FAR_BEHIND = 8.0, 18.0     # mm the ball is off when the plate can't tilt further / in any case: the shape slows down for it
SLOWEST = 0.35               # ...to this part of the chosen speed at most


def _polygon(points):
    """Closed path through the points; the ball slows down and stops for a moment at every corner."""
    n = len(points)
    def f(u):
        s = (u % 1.0) * n
        i = int(s) % n
        t = s - int(s)
        e = t * t * t * (10 - 15 * t + 6 * t * t)
        (x0, y0), (x1, y1) = points[i], points[(i + 1) % n]
        return x0 + (x1 - x0) * e, y0 + (y1 - y0) * e
    return f


def _corners(n, first_deg, skip=1):
    return [(math.cos(math.radians(first_deg + 360.0 * skip * k / n)),
             math.sin(math.radians(first_deg + 360.0 * skip * k / n))) for k in range(n)]


# key -> (name, path(0..1) with radius 1, seconds for one lap at speed 1)
SHAPES = {
    "1": ("circle", lambda u: (math.cos(2 * math.pi * u), math.sin(2 * math.pi * u)), 5.0),
    "2": ("square", _polygon(_corners(4, 45)), 7.0),
    "3": ("triangle", _polygon(_corners(3, 90)), 6.5),
    "4": ("star", _polygon(_corners(5, 90, 2)), 11.0),
    "5": ("figure 8", lambda u: (math.sin(2 * math.pi * u), 0.5 * math.sin(4 * math.pi * u)), 6.0),
}


class Glide:
    """A number that glides to its goal: eases in, limited speed, eases out."""
    def __init__(self, x, top_speed, stiff=4.0):
        self.x, self.v, self.goal, self.top, self.w = x, 0.0, x, top_speed, stiff

    @property
    def there(self):
        return self.x == self.goal

    def step(self, dt):
        want = max(-self.top, min(self.top, (self.goal - self.x) * self.w / 2))
        self.v += (want - self.v) * min(1.0, 2 * self.w * dt)
        self.x += self.v * dt
        if abs(self.goal - self.x) < 0.02 and abs(self.v) < 0.3:
            self.x, self.v = self.goal, 0.0
        return self.x


class ShapePath:
    """The moving point the ball should follow. Shapes grow from the middle and shrink back to it."""
    def __init__(self):
        self.key = self.next_key = None
        self.size, self.speed = SIZE_START, 1.0
        self.room = SIZE_MAX            # mm the camera can follow at this plate height: shapes stay inside
        self.learned = {}               # "shape@speed" -> {wave: correction}, as a fraction of the size
        self.spot = [Glide(0.0, SPOT_SPEED), Glide(0.0, SPOT_SPEED)]     # where the middle of it all is (x, y)
        self.reset()

    def reset(self):
        """Ball lost: start again from the middle."""
        self.r = self.u = self.rate = 0.0       # present size (mm), place on the path (laps), laps/s
        self.key, self.pace = None, 1.0         # pace: below 1 while the shape waits for the ball
        for g in self.spot:
            g.x = g.v = g.goal = 0.0

    @property
    def full(self):
        """The size it really runs at."""
        return min(self.size, self.room)

    @property
    def name(self):
        return SHAPES[self.next_key][0] if self.next_key else "your spot" if self.at_spot else "middle"

    @property
    def active(self):
        return self.next_key is not None or self.key is not None or not all(g.there for g in self.spot)

    @property
    def at_spot(self):
        return any(g.goal for g in self.spot)

    def choose(self, key):
        self.next_key = key
        self.go_to(0.0, 0.0)

    def go_to(self, x, y):
        """Hold the ball at this place on the plate (mm), instead of in the middle."""
        n = math.hypot(x, y)
        k = min(1.0, min(SIZE_MAX, self.room) / n) if n else 1.0
        self.spot[0].goal, self.spot[1].goal = x * k, y * k

    def step(self, dt):
        for g in self.spot:
            g.step(dt)
        if self.key != self.next_key and self.r <= 0.0:
            self.key, self.u, self.rate = self.next_key, 0.0, 0.0
        if self.key is None:
            return
        goal = self.full if self.key == self.next_key else 0.0
        d = SIZE_START / RAMP * dt
        self.r += max(-d, min(d, goal - self.r))
        want = self.speed * self.pace / SHAPES[self.key][2]
        self.rate += max(-dt * 0.3, min(dt * 0.3, want - self.rate))
        self.u = (self.u + self.rate * dt) % 1.0

    def wait_for(self, x, y, at_limit, dt):
        """A fast, big shape on a crooked plate can need more tilt than there is. Then it slows down instead of losing the ball."""
        (tx, ty), _, _ = self.target(plain=True)
        behind = math.hypot(tx - x, ty - y)
        if behind > (BEHIND if at_limit else FAR_BEHIND):
            self.pace = max(SLOWEST, self.pace - dt * min(2.0, behind / 20.0))
        else:
            self.pace = min(1.0, self.pace + 0.04 * dt)

    def _memory(self):
        return self.learned.setdefault(f"{self.key}@{self.speed:.1f}", {})

    def learn(self, x, y, dt):
        """The ball is at (x, y). Whatever error comes back every lap is added to a correction of the target,
        so next lap the machine aims a little past it. Errors that don't repeat average out."""
        if (self.key is None or self.key != self.next_key or abs(self.r - self.full) > 0.5
                or self.pace < 0.85 or abs(self.rate * SHAPES[self.key][2] - self.speed * self.pace) > 0.02):
            return                          # only at full size and (nearly) full speed
        (tx, ty), _, _ = self.target(plain=True)
        miss = complex(tx - x, ty - y) / self.r
        if abs(miss) * self.r > 25.0:       # pushed by hand or lost: nothing to learn from that
            return
        mem = self._memory()
        for k in range(-LEARN_WAVES, LEARN_WAVES + 1):
            hz = abs(k) * self.rate
            step = LEARN * self.rate * dt / (1.0 + (hz / LEARN_HZ) ** 4)
            mem[k] = mem.get(k, 0j) + step * miss * cmath.exp(-2j * math.pi * k * self.u)
        total = sum(abs(c) for c in mem.values()) * self.r
        if total > LEARN_MAX:
            for k in mem:
                mem[k] *= LEARN_MAX / total

    def target(self, ahead=0.0, plain=False):
        """Position, speed and acceleration of the point, 'ahead' seconds from now.
        plain=True: the true shape, without the learned correction."""
        a, b = self.spot
        if self.key is None:
            return (a.x, b.x), (a.v, b.v), (0.0, 0.0)
        at, going = complex(a.x, b.x), complex(a.v, b.v)
        f, u, h, k = SHAPES[self.key][1], self.u + self.rate * ahead, 0.002, self.r * self.rate
        a, b, c = f(u - h), f(u), f(u + h)
        pos = self.r * complex(*b)
        vel = k * (complex(*c) - complex(*a)) / (2 * h)
        acc = k * self.rate * (complex(*c) - 2 * complex(*b) + complex(*a)) / (h * h)
        if not plain and LEARN > 0:
            for n, m in self._memory().items():
                turn = 2j * math.pi * n * self.rate
                w = self.r * m * cmath.exp(2j * math.pi * n * u)
                pos, vel, acc = pos + w, vel + turn * w, acc + turn * turn * w
        pos, vel = pos + at, vel + going
        return (pos.real, pos.imag), (vel.real, vel.imag), (acc.real, acc.imag)


class Controller:
    """Ball position in, plate tilt (roll, pitch) out."""
    def __init__(self):
        self.sent = deque()             # [seconds it lasts, roll, pitch], oldest first
        self.push = [0.0, 0.0]          # learned steady push on the ball (x, y), mm/s^2: plate not truly level
        self.reset()

    def reset(self):
        """Ball gone. The learned level is kept: it belongs to the machine, not the ball."""
        self.est = None                 # (x, y, vx, vy) now
        self.blind = 0.0                # seconds since the camera last saw the ball
        self.other = None               # [x, y, frames, seconds]: something ball-like where the ball can't be
        self.rejected = False           # this frame's sighting was impossible, so it was ignored
        self.calm = None
        self.still, self.resting = 0.0, False

    def applied(self, roll, pitch, dt):
        """Tell the controller what tilt was really sent."""
        self.sent.append([dt, roll, pitch])
        while len(self.sent) > 1 and sum(s[0] for s in self.sent) - self.sent[0][0] > DELAY:
            self.sent.popleft()

    def _steady(self, seen, dt):
        """How long has this sighting been in (nearly) the same place?"""
        o = self.other
        if o and math.hypot(seen[0] - o[0], seen[1] - o[1]) < JUMP:
            self.other = [seen[0], seen[1], o[2] + 1, o[3] + dt]
        else:
            self.other = [seen[0], seen[1], 1, 0.0]
        return self.other

    def _roll(self, state, roll, pitch, dt):
        x, y, vx, vy = state
        ax, ay = self.push[0] - ROLL_ACC * pitch, self.push[1] - ROLL_ACC * roll
        return x + vx * dt + ax * dt * dt / 2, y + vy * dt + ay * dt * dt / 2, vx + ax * dt, vy + ay * dt

    def advance(self, dt, seen=None, trust=1.0):
        """One frame: physics first, then correct it with what the camera saw (x, y), or None.
        trust: 0..1, lower when only part of the outline was visible."""
        self.rejected = False
        if self.est is None:
            if seen and self._steady(seen, dt)[2] >= FIRST_LOOK:
                self.est, self.blind, self.other = (seen[0], seen[1], 0.0, 0.0), 0.0, None
            elif not seen:
                self.other = None
            return self.est is not None
        roll, pitch = self.sent[0][1:] if self.sent else (0.0, 0.0)
        s = list(self._roll(self.est, roll, pitch, dt))
        if seen and math.hypot(seen[0] - s[0], seen[1] - s[1]) > JUMP + JUMP_GROW * self.blind:
            self.rejected = True                      # balls don't teleport
            if self._steady(seen, dt)[3] >= MOVED:    # ...unless it really is over there
                self.est, self.blind, self.other = (seen[0], seen[1], 0.0, 0.0), 0.0, None
                return True
            seen = None
        elif seen:
            self.other = None
        if seen:
            self.blind = 0.0
            w = OBSERVER * (0.5 + 0.5 * trust)
            for i in (0, 1):
                e = seen[i] - s[i]
                s[i] += min(1.0, 3 * w * dt) * e
                s[i + 2] += 3 * w * w * dt * e
                lim = LEVEL_MAX * ROLL_ACC
                self.push[i] = max(-lim, min(lim, self.push[i] + w ** 3 * dt * e))
        else:
            self.blind += dt
        self.est = tuple(s)
        if self.blind > COAST or math.hypot(s[0], s[1]) > PLATE_EDGE:
            self.reset()
        return self.est is not None

    def ahead(self):
        """Where the ball will be when the next command takes effect."""
        s = self.est
        for d, roll, pitch in self.sent:
            s = self._roll(s, roll, pitch, d)
        return s

    def tilt(self, dt, gain, path):
        x, y, vx, vy = self.est
        off, speed = math.hypot(x - path.spot[0].x, y - path.spot[1].x), math.hypot(vx, vy)
        if path.active:
            self.still, self.resting = 0.0, False
        elif self.resting:
            if off > WAKE_POS or speed > WAKE_SPEED:
                self.still, self.resting = 0.0, False
        else:
            self.still = self.still + dt if off < REST_POS and speed < REST_SPEED else 0.0
            self.resting = self.still > REST_TIME
        if self.resting:
            return list(self.calm)
        x, y, vx, vy = self.ahead()
        pos, vel, acc = path.target(DELAY)
        out = [gain * (KP * (p - tp) + KD * (v - tv)) + (push - ta) / ROLL_ACC
               for p, v, tp, tv, ta, push in ((y, vy, pos[1], vel[1], acc[1], self.push[1]),
                                              (x, vx, pos[0], vel[0], acc[0], self.push[0]))]
        if self.calm is None:
            self.calm = list(out)
        self.calm = [c + min(1.0, dt / 0.4) * (t - c) for c, t in zip(self.calm, out)]
        return out
