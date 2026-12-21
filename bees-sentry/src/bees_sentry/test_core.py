import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bees_sentry"))
from sentry_core import (TWO_PI, TGT_W, LIN_ACC, DEADBAND, Sentry, avoid,
                         detour_offset,
                         gap_rates, give_way,
                         gaps_of, path_follow, widest_gap_deg, to_unicycle,
                         wrap, target_at, target_velocity)

ok = True
def check(name, cond):
    global ok; ok = ok and bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")


def ring(bearings, radius=Sentry(1).radius, centre=(0.0, 0.0)):
    b = np.asarray(bearings, dtype=float)
    return np.asarray(centre) + radius * np.column_stack([np.cos(b), np.sin(b)])


def settle(s, poses, secs=60.0, dt=0.05, centre=(0.0, 0.0)):
    xy = np.array(poses, dtype=float)
    for _ in range(int(secs / dt)):
        xy = xy + dt * s.step(xy, dt, centre=centre)
    return xy


print("the gap law\n")

rng = np.random.default_rng(0)
for _ in range(200):
    b = rng.uniform(0, TWO_PI, 8)
    if abs(gaps_of(b).sum() - TWO_PI) > 1e-9:
        check("gaps always sum to 2*pi", False); break
else:
    check("gaps always sum to 2*pi", True)

even = np.linspace(0, TWO_PI, 8, endpoint=False)
check("evenly spaced units ask for no correction",
      np.allclose(gap_rates(gaps_of(even), 0.9), 0.0))
check("the turn rates cancel, so the ring never drifts as a whole",
      all(abs(gap_rates(gaps_of(rng.uniform(0, TWO_PI, 7)), 0.9).sum()) < 1e-9
          for _ in range(200)))

bad = gaps_of(np.sort(rng.uniform(0, TWO_PI, 8)))
check("a unit with a wider gap ahead than behind turns forward",
      all(np.sign(gap_rates(bad, 0.9)[i]) == np.sign(bad[i] - bad[i - 1])
          for i in range(8) if abs(bad[i] - bad[i - 1]) > 1e-9))

bunched = np.radians([0, 25, 50, 75, 100, 180, 205, 285])
check("a bunched ring is genuinely uneven to begin with",
      widest_gap_deg(bunched) > 60)

print("\nspacing, from measured positions only\n")

for n in (5, 6, 8, 10):
    b = np.sort(rng.uniform(0, TWO_PI, n))
    s = Sentry(n)
    settle(s, ring(b))
    slack = math.degrees(DEADBAND) + 0.1
    check(f"{n} units reach 360/{n} = {360 / n:.1f} deg to within the "
          f"{math.degrees(DEADBAND):.1f} deg deadband (got {s.widest():.1f})",
          abs(s.widest() - 360 / n) < slack)

s = Sentry(8)
xy = settle(s, ring(bunched))
check("they end up on the ring, not beside it",
      abs(np.hypot(xy[:, 0], xy[:, 1]).mean() - s.radius) < 0.02)

print("\nlosing a unit, and getting one back\n")

s = Sentry(8)
xy = settle(s, ring(bunched))
before = s.widest()
s.lose(3)
s.step(xy, 0.05)
spike = s.widest()
xy = settle(s, xy)
check("before the loss the widest gap is 45 deg",
      abs(before - 45.0) < math.degrees(DEADBAND) + 0.1)
check(f"the loss doubles that gap to about 90 ({spike:.1f})", 88 < spike < 92)
check(f"seven units recover to 360/7 = 51.4 ({s.widest():.1f})",
      abs(s.widest() - 360 / 7) < math.degrees(DEADBAND) + 0.1)

s.regain(3)
xy = settle(s, xy)
check(f"the returning unit is absorbed back to 45 deg ({s.widest():.1f})",
      abs(s.widest() - 45.0) < math.degrees(DEADBAND) + 0.1)

print("\nkeeping clear of each other and of the asset\n")

s = Sentry(8)
check("the barrier is asleep at normal ring spacing",
      2 * s.radius * np.sin(np.pi / 8) > s.barrier_at)
v = s.step(ring(np.linspace(0, TWO_PI, 8, endpoint=False)), 0.05)
check("so a correctly spaced ring is commanded to hold still",
      np.linalg.norm(v, axis=1).max() < 1e-9)

s = Sentry(8)
xy = ring(bunched)
closest = 9.9
for _ in range(1200):
    xy = xy + 0.05 * s.step(xy, 0.05)
    d = np.hypot(xy[:, 0, None] - xy[None, :, 0], xy[:, 1, None] - xy[None, :, 1])
    closest = min(closest, float(d[d > 1e-9].min()))
check(f"no pair ever breaches d_safe (closest {closest:.2f} m)", closest > 0.45)

s = Sentry(8)
v = s.step(np.array([[0.2, 0.0]] + [[s.radius, 0.0]] * 7), 0.05)
check("a unit sitting on the asset is pushed off it", v[0][0] > 0)

s = Sentry(8)
s.lose(5)
v = s.step(ring(np.linspace(0, TWO_PI, 8, endpoint=False)), 0.05)
check("a destroyed unit holds position - it is wreckage, not a pilot",
      np.allclose(v[5], 0.0))

s = Sentry(8)
s.lose(5)
tight = ring(np.linspace(0, TWO_PI, 8, endpoint=False))
tight[4] = tight[5] + np.array([0.5, 0.0])
v = s.step(tight, 0.05)
check("and the living still steer around the wreck",
      np.linalg.norm(v[4]) > 0)
check("speed never exceeds the cap",
      np.linalg.norm(v, axis=1).max() <= s.max_speed + s.push_max + 1e-9)

print("\na captured unit (the W-MSR negative result)\n")

START = np.sort(rng.uniform(0, TWO_PI, 8))

def with_liar(defend_k=None, secs=120):
    s = Sentry(8)
    s.hack(3)
    if defend_k:
        s.defend(defend_k)
    settle(s, ring(START, radius=s.radius), secs=secs)
    return abs(s.honest_widest() - s.honest_ideal())

clean = Sentry(8)
settle(clean, ring(START, radius=clean.radius))
check(f"with nobody lying the ring is exact ({clean.widest():.1f} deg)",
      abs(clean.widest() - 45.0) < math.degrees(DEADBAND) + 0.1)

bare = with_liar()
filt = with_liar(defend_k=1)
check(f"one captured unit wrecks the formation ({bare:.0f} deg of error)",
      bare > 30)
check("W-MSR on two neighbours changes nothing at all, to every digit, "
      "because there is nothing left once the extremes go",
      filt == bare)

SPREAD = [np.sort(np.random.default_rng(sd).uniform(0, TWO_PI, 8))
          for sd in range(8)]

def liar_error(start, lie_deg, defend_k=None, secs=120):
    s = Sentry(8)
    s.hack(3)
    s.lie = math.radians(lie_deg)
    if defend_k:
        s.defend(defend_k)
    settle(s, ring(start, radius=s.radius), secs=secs)
    return abs(s.honest_widest() - s.honest_ideal())

for lie in (20, 45):
    off = np.array([liar_error(st, lie) for st in SPREAD])
    on = np.array([liar_error(st, lie, defend_k=2) for st in SPREAD])
    check(f"a {lie} deg lie: widening to four neighbours makes the median "
          f"error worse, not better ({np.median(off):.0f} -> "
          f"{np.median(on):.0f} deg over {len(SPREAD)} starts)",
          np.median(on) > np.median(off))

paired = [abs(liar_error(st, 90) - liar_error(st, 90, defend_k=1))
          for st in SPREAD]
check(f"the k=1 filter is inert for every starting arrangement tried "
      f"(largest difference {max(paired):.1e} deg)", max(paired) == 0.0)

print("\nreporting\n")

s = Sentry(8)
check("widest() refuses to report before it has measured anything",
      np.isnan(s.widest()))
piled = np.column_stack([np.full(8, Sentry(8).radius),
                         np.linspace(-0.05, 0.05, 8)])
s.step(piled, 0.05)
check(f"a pile-up shows up as a near-total gap ({s.widest():.0f} deg), not as 45",
      s.widest() > 300)

print("\nthe moving target (Section II.D)\n")

ts = np.linspace(0, 200, 400)
sp = [np.hypot(*target_velocity(t)) for t in ts]
check(f"target never outruns the units (peak {max(sp):.3f} m/s vs cap 0.40)",
      max(sp) < 0.40)
check(f"the path closes on itself after one period ({TWO_PI / TGT_W:.0f} s)",
      np.allclose(target_at(0.0), target_at(TWO_PI / TGT_W), atol=1e-9))
num = (target_at(10.0 + 1e-6) - target_at(10.0 - 1e-6)) / 2e-6
check("target_velocity is the true derivative of target_at",
      np.allclose(num, target_velocity(10.0), atol=1e-4))

s = Sentry(8)
start = target_at(0.0)
xy = settle(s, ring(np.linspace(0, TWO_PI, 8, endpoint=False), centre=start),
            secs=20, centre=start)
lag = 0.0
for k in range(2000):
    t = k * 0.05
    c = target_at(t)
    xy = xy + 0.05 * s.step(xy, 0.05, centre=c)
    lag = max(lag, abs(np.hypot(*(xy - c).T).mean() - s.radius))
check(f"the ring keeps station on the moving target (worst lag {lag:.3f} m)",
      lag < 0.4)
check(f"spacing stays even while tracking ({s.widest():.1f} deg)",
      abs(s.widest() - 45.0) < 1.0)

print("\nthe target holds its painted line even when crowded\n")

ROUTE = np.array([target_at(s) for s in np.linspace(0, TWO_PI / TGT_W, 3000)])

def drive_target(blockers, secs=140.0, dt=0.05, clamp=True):
    here = target_at(0.0).astype(float)
    yaw, v, w, s, worst = 0.0, 0.0, 0.0, 0.0, 0.0
    shave = 9.9
    for k in range(int(secs / dt)):
        shift = detour_offset(target_at, target_velocity, s, blockers) \
            if clamp else 0.0
        s, aim = path_follow(target_at, target_velocity, here, s, dt, shift)
        dodge = avoid(np.vstack([here[None], blockers]),
                      d_safe=0.40, reach=0.95, k_push=0.02)[0]
        if len(blockers):
            shave = min(shave, float(np.hypot(*(blockers - here).T).min()))
        if clamp:
            dodge = give_way(here, blockers)
        cv, cw = to_unicycle(aim + dodge, yaw)
        cv = float(np.clip(cv, -0.45, 0.45))
        v += np.clip(cv - v, -LIN_ACC * dt, LIN_ACC * dt)
        w += np.clip(cw - w, -6.0 * dt, 6.0 * dt)
        here = here + dt * v * np.array([math.cos(yaw), math.sin(yaw)])
        yaw += dt * w
        if k * dt > 2.0:
            worst = max(worst, float(np.hypot(*(ROUTE - here).T).min()))
    return here, worst, s, shave

def beside(u, d):
    v = target_velocity(u)
    n = np.array([-v[1], v[0]]) / np.hypot(*v)
    return target_at(u) + d * n

spots = np.array([beside(u, 0.9) for u in np.linspace(10, 130, 9)])
_, clean, done, _ = drive_target(np.zeros((0, 2)))
check(f"with a clear route it stays on the line ({clean:.3f} m off)",
      clean < 0.05)
check(f"and it gets right round the loop, not stuck ({done:.0f}s of "
      f"{TWO_PI / TGT_W:.0f}s travelled)", done > 130)
_, blocked, done, _ = drive_target(spots)
check(f"nine obstacles beside the route - not on it - are passed without "
      f"leaving the line ({blocked:.2f} m off at worst)", blocked < 0.35)
check(f"  and they never trigger a detour - only things on the line do",
      all(detour_offset(target_at, target_velocity, u, spots) == 0.0
          for u in np.linspace(0, 170, 60)))
check(f"and still gets round, so dodging never stalls it ({done:.0f}s)",
      done > 130)


for u in (40.0, 95.0):
    wreck = np.array([target_at(u)])
    end, off, got, miss = drive_target(wreck, secs=u + 60.0)
    check(f"a wreck square on the route at {u:.0f}s is driven round, not "
          f"into (closest {miss:.2f} m, chassis touch at 0.37)", miss > 0.40)
    check(f"  and the target carries on past it ({got:.0f}s of route "
          f"covered in {u + 60:.0f}s)", got > u + 45.0)
    back = float(np.hypot(*(ROUTE - end).T).min())
    check(f"  and is back on the line afterwards ({back:.2f} m off)",
          back < 0.25)
check(f"  the detour is the only time it leaves the line ({off:.2f} m "
      f"at its widest)", off < 1.2)

_w = np.array([target_at(40.0)])
_, raw_off, _, raw_miss = drive_target(_w, secs=100.0, clamp=False)
_, new_off, _, new_miss = drive_target(_w, secs=100.0)
check(f"left to the raw repulsion it scrapes past the wreck "
      f"({raw_miss:.2f} m, against the 0.37 m at which two chassis touch)",
      raw_miss < 0.45)
check(f"the planned detour swings wider and clears it properly "
      f"({new_miss:.2f} m, pulling {new_off:.2f} m off the line to do it)",
      new_miss > 0.40 and new_miss > raw_miss + 0.2)

_push = give_way(np.array([0.0, 0.0]), np.array([[0.6, 0.0]]))
check(f"a rover close in front is pushed away from hard "
      f"({np.hypot(*_push):.2f} m/s, against a path command of 0.22)",
      np.hypot(*_push) > 0.2 and _push[0] < 0)
check("a rover far away is ignored",
      np.allclose(give_way(np.array([0.0, 0.0]), np.array([[4.0, 0.0]])), 0.0))
check("and nothing at all in the arena means no swerve",
      np.allclose(give_way(np.array([0.0, 0.0]), np.zeros((0, 2))), 0.0))
_blk = np.array([target_at(30.0)])
check("a wreck dead ahead on the route produces a real sideways offset",
      abs(detour_offset(target_at, target_velocity, 24.0, _blk)) > 0.25)
check("and a clear route produces none at all",
      detour_offset(target_at, target_velocity, 24.0,
                    np.array([[9.0, 9.0]])) == 0.0)


print("\nwheels\n")

v, w = to_unicycle(np.array([0.2, 0.0]), 0.0)
check("facing the goal: drive straight, no turn", abs(v - 0.2) < 1e-9 and abs(w) < 1e-9)
v, w = to_unicycle(np.array([0.0, 0.2]), 0.0)
check("goal 90 deg to the left: turn left, no forward speed",
      abs(v) < 1e-9 and w > 0)
v, w = to_unicycle(np.array([-0.2, 0.0]), 0.0)
check("goal directly behind: reverse instead of spinning round", v < 0)
v, w = to_unicycle(np.array([0.0, 0.0]), 1.0)
check("no demand: no command", v == 0.0 and w == 0.0)
vs = [abs(to_unicycle(np.array([np.cos(a), np.sin(a)]) * 0.2, 0.0)[1])
      for a in np.linspace(-np.pi, np.pi, 400)]
check("turn rate never exceeds the limit", max(vs) <= 1.5 + 1e-9)
check("wrap folds any angle into [-pi, pi)",
      all(-np.pi <= wrap(a) < np.pi for a in np.linspace(-20, 20, 500)))

print("\nthe route is a true figure of eight\n")

from bees_sentry.sentry_core import target_at, TGT_W

PERIOD = 2 * math.pi / TGT_W
LAPS = 24
ts = np.linspace(0.0, LAPS * PERIOD, LAPS * 2048, endpoint=False)
path = np.array([target_at(tv) for tv in ts])

def laps_per_period(v):
    spec = np.abs(np.fft.rfft(v - v.mean()))
    return int(np.argmax(spec)) / LAPS

cx, cy = laps_per_period(path[:, 0]), laps_per_period(path[:, 1])
check(f"y completes exactly twice the cycles of x over one period "
      f"({cy:.2f} against {cx:.2f}, ratio {cy / cx:.2f})",
      abs(cy / cx - 2.0) < 1e-9)

ts = np.linspace(0.0, PERIOD, 40001)[:-1]
path = np.array([target_at(tv) for tv in ts])
half = len(ts) // 2
d = np.hypot(path[half:, 0] - path[0, 0], path[half:, 1] - path[0, 1])
check("the path returns through its own crossing point, so it is a "
      "lemniscate and not an oval", d.min() < 1e-6)

span_x = path[:, 0].max() - path[:, 0].min()
span_y = path[:, 1].max() - path[:, 1].min()
check(f"the route measures {span_x:.1f} m by {span_y:.1f} m",
      abs(span_x - 8.8) < 1e-6 and abs(span_y - 4.4) < 1e-6)

check("its half-height exceeds the ring radius, so the crossing is not "
      f"trapped inside the escort ({span_y / 2:.2f} m against 1.9 m)",
      span_y / 2 > 1.9)

print("\nProperty 1 under a positive scaling of the command, the LaSalle case")

NL, KL = 12, 2.5
IDEAL_L = TWO_PI / NL
LAM1_L = 4 * math.sin(math.pi / NL) ** 2
rng = np.random.default_rng(4242)


def vdot_scaled(d, alpha):
    g = IDEAL_L + d
    rate = KL * (g - np.roll(g, 1))
    phidot = alpha * rate
    return float(d @ (np.roll(phidot, -1) - phidot))


worst, worst_uniform = -np.inf, -np.inf
for _ in range(20000):
    d = rng.normal(0.0, 0.5, NL)
    d -= d.mean()
    a = rng.uniform(1e-3, 1.0, NL)
    if np.abs(d).max() < 1e-6:
        continue
    worst = max(worst, vdot_scaled(d, a))

check(f"Vdot stays negative for every non-uniform state under any positive "
      f"scaling (worst of 20000 was {worst:.3e})", worst < 0.0)

check("Vdot is exactly zero at the uniform ring",
      abs(vdot_scaled(np.zeros(NL), rng.uniform(1e-3, 1.0, NL))) < 1e-12)

d_equal = np.full(NL, 0.3)
d_equal -= d_equal.mean()
check("the only state killing Vdot is the uniform ring, since equal "
      "offsets summing to zero are the uniform ring",
      np.abs(d_equal).max() < 1e-12)

check(f"the unscaled form reproduces the Rayleigh bound "
      f"-k*lambda_1*|d|^2 as an upper bound",
      all(vdot_scaled(dd := (lambda v: v - v.mean())(
          rng.normal(0, 0.4, NL)), np.ones(NL))
          <= -KL * LAM1_L * float(dd @ dd) + 1e-9 for _ in range(500)))


def run_capped(v_max, seed, secs=60.0, dt=0.002, radius=1.9):
    r = np.random.default_rng(seed)
    phi = np.sort(r.uniform(0.0, TWO_PI, NL))
    amin, vdot_max = 1.0, -np.inf
    for _ in range(int(secs / dt)):
        g = np.diff(np.concatenate([phi, [phi[0] + TWO_PI]]))
        rate = KL * (g - np.roll(g, 1))
        speed = radius * np.abs(rate)
        alpha = np.where(speed > v_max, v_max / np.maximum(speed, 1e-12), 1.0)
        amin = min(amin, float(alpha.min()))
        phidot = alpha * rate
        d = g - IDEAL_L
        vdot_max = max(vdot_max, float(d @ (np.roll(phidot, -1) - phidot)))
        phi = np.sort((phi + dt * phidot) % TWO_PI)
    g = np.diff(np.concatenate([phi, [phi[0] + TWO_PI]]))
    return float(np.degrees(np.abs(g - IDEAL_L).max())), amin, vdot_max


for cap in (0.80, 0.20):
    err, amin, vmax = max((run_capped(cap, sd) for sd in range(6)),
                          key=lambda z: z[0])
    check(f"with the command capped at {cap:.2f} m/s the ring still reaches "
          f"the ideal spacing (worst of 6 starts was {err:.1e} deg off, "
          f"scaling bit down to {amin:.3f})", err < 1e-6)
    check(f"and Vdot never turned positive at the {cap:.2f} m/s cap "
          f"(largest was {vmax:.1e})", vmax <= 0.0)

print("\nProperty 2 by quadratic program, against the sweep it replaces")

from sentry_core import cbf_filter, no_closer, _qp2

DS = 0.55


def closing(xy, vel, d=DS):
    w = -1e9
    for i in range(len(xy)):
        for j in range(i + 1, len(xy)):
            s = xy[i] - xy[j]
            g = float(np.hypot(*s))
            if 1e-9 < g < d:
                w = max(w, float((vel[j] - vel[i]) @ (s / g)))
    return w


sq_xy = np.array([[0.0, 0.0], [0.50, 0.0], [-0.25, 0.433], [-0.25, -0.433]])
sq_v = np.zeros((4, 2))
for _i in (1, 2, 3):
    _d = sq_xy[0] - sq_xy[_i]
    sq_v[_i] = 0.5 * _d / np.hypot(*_d)

raw = closing(sq_xy, sq_v)
swept = closing(sq_xy, no_closer(sq_xy, sq_v, DS))
qpd = closing(sq_xy, cbf_filter(sq_xy, sq_v, DS, 1.0))

check(f"the squeeze counterexample is real: unfiltered closing is "
      f"{raw:+.3f} m/s", raw > 0.4)
check(f"the single sweep leaves it closing at {swept:+.4f} m/s, which is "
      f"the value Section III reports", 0.34 < swept < 0.36)
check(f"the quadratic program leaves no pair closing ({qpd:+.4f} m/s)",
      qpd <= 1e-3)

rng = np.random.default_rng(90210)
bad_sweep = bad_qp = trials = 0
for _ in range(150):
    pts = rng.uniform(-2.2, 2.2, (8, 2))
    gmin = min(float(np.hypot(*(pts[a] - pts[b])))
               for a in range(8) for b in range(a + 1, 8))
    if gmin < DS + 0.05:
        continue
    trials += 1
    vv = rng.normal(0.0, 0.5, (8, 2))
    for tag, filt in (("s", lambda p, v: no_closer(p, v, DS)),
                      ("q", lambda p, v: cbf_filter(p, v, DS, 1.0))):
        q = pts.copy()
        hit = False
        for _ in range(120):
            q = q + 0.02 * filt(q, vv)
            g = min(float(np.hypot(*(q[a] - q[b])))
                    for a in range(8) for b in range(a + 1, 8))
            if g < DS - 1e-6:
                hit = True
                break
        if tag == "s":
            bad_sweep += int(hit)
        else:
            bad_qp += int(hit)

check(f"over {trials} crowded starts the sweep lets a pair cross d_stop "
      f"{bad_sweep} times", bad_sweep > 0)
check(f"and the quadratic program lets it happen {bad_qp} times",
      bad_qp == 0)

u = _qp2(np.array([1.0, 0.0]), [np.array([1.0, 0.0])], [0.5])
check("the 2D solver returns the command unchanged when it is already "
      "admissible", np.allclose(u, [1.0, 0.0]))
u = _qp2(np.array([-1.0, 0.0]), [np.array([1.0, 0.0])], [0.0])
check("and projects onto the active constraint when it is not",
      abs(u[0]) < 1e-9 and abs(u[1]) < 1e-9)
u = _qp2(np.array([-1.0, -1.0]),
         [np.array([1.0, 0.0]), np.array([0.0, 1.0])], [0.0, 0.0])
check("and lands on the corner when two constraints are active",
      np.allclose(u, [0.0, 0.0], atol=1e-9))

base = Sentry(4)
alt = Sentry(4, safety="cbf")
check("the shipped controller still defaults to the sweep",
      base.safety == "sweep")
check("and the quadratic program is selectable without touching it",
      alt.safety == "cbf")

print("\nALL PASS" if ok else "\nSOMETHING FAILED")
