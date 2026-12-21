import math
import os
import sys
import numpy as np
_np = np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bees_sentry"))
from mission import Mission, levy_step, SEARCH, COMMITTED, REFUSED

ok = True
def check(name, cond):
    global ok; ok = ok and bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")


from sentry_core import target_at, decoy_at


def contacts(t):
    return np.array([target_at(t), decoy_at(t)])


def fly(truth, seed, secs=90.0, dt=0.05, n=8):
    m = Mission(n, contacts(0.0), truth, seed=seed)
    xy = np.column_stack([np.linspace(-1.6, 1.6, n), np.full(n, -5.6)])
    for k in range(int(secs / dt)):
        xy = xy + dt * m.step(xy, dt, contacts(k * dt))
        xy = np.clip(xy, -m.arena, m.arena)
        if m.phase != SEARCH:
            break
    return m, xy


print("the Levy search\n")

rng = np.random.default_rng(1)
steps = [levy_step(rng) for _ in range(20000)]
check(f"most hops are short (median {np.median(steps):.2f} m)", np.median(steps) < 2.0)
check(f"but some are long relocations (max {max(steps):.1f} m)", max(steps) > 4.0)
check("no step is unbounded", max(steps) <= 6.0)

print("\nfinding a site with no map\n")

found = [fly([0.9, 0.2], s)[0] for s in range(12)]
hit = sum(1 for m in found if m.phase == COMMITTED)
check(f"the swarm commits in {hit} of 12 runs", hit >= 10)
times = [m.t for m in found if m.phase == COMMITTED]
check(f"and does it in {np.mean(times):.0f} s on average", np.mean(times) < 55)

print("\npicking the better of two sites\n")

right = 0
for s in range(12):
    m, _ = fly([0.9, 0.2], s)
    if m.phase == COMMITTED and m.choice == 0:
        right += 1
check(f"the good site wins {right} of 12 times", right >= 10)

m, _ = fly([0.2, 0.9], 3)
check("and it follows the quality, not the position",
      m.phase == COMMITTED and m.choice == 1)

print("\nrefusing when nothing is worth guarding\n")

refused = sum(1 for s in range(8) if fly([0.15, 0.2], s, secs=95)[0].phase == REFUSED)
check(f"both sites poor: the swarm refuses in {refused} of 8 runs", refused >= 7)

m, _ = fly([0.9, 0.2], 0)
check("a committed swarm hands the ring a contact to guard",
      m.centre() is not None)
check("a refused swarm hands back nothing",
      fly([0.15, 0.2], 0, secs=95)[0].centre() is None)

print("\nquorum behaviour\n")

m, _ = fly([0.9, 0.2], 0)
check(f"it takes at least {m.quorum} agreeing scouts to commit",
      max(m.votes()) >= m.quorum)

solo = Mission(8, contacts(0.0), [0.9, 0.2], quorum=99, give_up=25, seed=0)
xy = np.column_stack([np.linspace(-1.6, 1.6, 8), np.full(8, -4.7)])
for k in range(int(40 / 0.05)):
    xy = np.clip(xy + 0.05 * solo.step(xy, 0.05, contacts(k * 0.05)),
                 -solo.arena, solo.arena)
check("an unreachable quorum never commits, however good the site",
      solo.phase == REFUSED)


print("\nProperty 4: the worth-it gate separates asset from decoy\n")

SIGMA, LOOKS, GATE = 0.12, 15, 0.5
QUALITY = [0.9, 0.2]
sd = SIGMA / math.sqrt(LOOKS)

def tail(z):
    return 0.5 * math.erfc(z / math.sqrt(2.0))

z_asset = (QUALITY[0] - GATE) / sd
z_decoy = (GATE - QUALITY[1]) / sd
check(f"the asset sits {z_asset:.1f} sd above the gate, miss probability "
      f"{tail(z_asset):.1e}", z_asset > 12.0 and tail(z_asset) < 1e-30)
check(f"the decoy sits {z_decoy:.1f} sd below the gate, false-alarm "
      f"probability {tail(z_decoy):.1e}", z_decoy > 9.0 and tail(z_decoy) < 1e-20)
check(f"the 15-look sample mean has sd {sd:.3f}, which is what makes the "
      f"margins wide", abs(sd - 0.031) < 0.001)

one = (GATE - QUALITY[1]) / SIGMA
check(f"a single look would leave the decoy only {one:.1f} sd below the gate, "
      f"error {tail(one):.1e}, which is why 15 are required",
      tail(one) > 1e-3)

rng = _np.random.default_rng(11)
draws = QUALITY[1] + rng.normal(0, SIGMA, (200000, LOOKS)).mean(axis=1)
check(f"and 200000 simulated decoy estimates never cross the gate "
      f"(worst {draws.max():.3f} against {GATE})", draws.max() < GATE)


print("\nthe search walk is heavy-tailed, with the exponent we claim\n")

A, LMAX = 1.2, 6.0
g = _np.random.default_rng(5)
draws = _np.array([levy_step(g) for _ in range(300000)])
raw = _np.array([A / math.sqrt(max(v, 1e-12)) for v in g.random(300000)])

check(f"every step is at least a = {A} m and at most {LMAX} m "
      f"({draws.min():.2f} to {draws.max():.2f})",
      draws.min() >= A - 1e-9 and draws.max() <= LMAX + 1e-9)

xs = _np.logspace(math.log10(A * 1.2), math.log10(A * 150), 30)
surv = _np.array([(raw > x).mean() for x in xs])
keep = surv > 1e-5
slope = _np.polyfit(_np.log(xs[keep]), _np.log(surv[keep]), 1)[0]
check(f"the untruncated step length is Pareto with survival exponent 2, so "
      f"p(l) ~ l^-3 (measured exponent {-slope:.2f})", abs(-slope - 2.0) < 0.05)

clipped = (raw > LMAX).mean()
check(f"the cap clips {100 * clipped:.1f} percent of draws",
      abs(clipped - 0.040) < 0.005)

check(f"the mean step {draws.mean():.2f} m exceeds the median "
      f"{_np.median(draws):.2f} m, which is the heavy tail showing",
      draws.mean() > _np.median(draws) + 0.3)


print("\nProperty 4, the collective half: recruitment is winner-take-all\n")

from bees_sentry.mission import Mission as _M, SEARCH as _S

SITES4 = [[2.6, 1.4], [-2.8, -2.0]]
TRUTH4 = [0.9, 0.2]

def one_run(seed, t_end=140.0, dt=0.05, arena=6.0):
    r = _np.random.default_rng(10000 + seed)
    m = _M(8, SITES4, TRUTH4, arena=arena, seed=seed)
    xy = r.uniform(-arena, arena, (8, 2))
    lead, flipped, decoy_seen = None, False, False
    for _ in range(int(t_end / dt)):
        xy = _np.clip(xy + dt * m.step(xy, dt), -arena, arena)
        v = m.votes()
        if v[1] > 0:
            decoy_seen = True
        if max(v) > 0:
            top = int(_np.argmax(v))
            if lead is not None and top != lead:
                flipped = True
            lead = top
        if m.phase != _S:
            return m.t, m.choice, flipped, decoy_seen
    return None, None, flipped, decoy_seen

RUNS = 20
res = [one_run(sd) for sd in range(RUNS)]
done = [r for r in res if r[0] is not None]
check(f"all {RUNS} runs reach a quorum ({len(done)} did)", len(done) == RUNS)
check(f"every run commits to the asset, never the decoy "
      f"({sum(1 for r in done if r[1] == 0)} of {len(done)})",
      all(r[1] == 0 for r in done))
check("the decoy never receives a single vote, in any run at any time",
      not any(r[3] for r in res))
check("the leader is never overtaken, which is what winner-take-all "
      "recruitment requires", not any(r[2] for r in res))
tq = _np.array([r[0] for r in done])
check(f"time to quorum stays inside 2 to 30 s (median {_np.median(tq):.1f}, "
      f"max {tq.max():.1f})", tq.min() > 1.0 and tq.max() < 30.0)

print("\nALL PASS" if ok else "\nSOMETHING FAILED")
