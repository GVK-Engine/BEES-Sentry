import math
import sys
import numpy as np

sys.path.insert(0, ".")
from bees_sentry.sentry_core import Sentry, TWO_PI, target_at

DT = 0.05
SETTLE = 40.0
MEASURE = 120.0
DRIFT = 0.09


def ring(bearings, radius, centre):
    b = np.asarray(bearings, dtype=float)
    return np.asarray(centre) + radius * np.column_stack(
        [np.cos(b), np.sin(b)])


def run(seed, tau, k_gap, moving=True):
    rng = np.random.default_rng(seed)
    s = Sentry(8, k_gap=k_gap)
    start = np.sort(rng.uniform(0, TWO_PI, 8))
    centre = np.zeros(2)
    xy = ring(start, s.radius, centre)
    realised = np.zeros_like(xy)
    err = []
    steps = int((SETTLE + MEASURE) / DT)
    for n in range(steps):
        t = n * DT
        if moving:
            centre = target_at(t)
        want = s.step(xy, DT, centre=centre)
        if tau <= 0.0:
            realised = want
        else:
            a = DT / (tau + DT)
            realised = realised + a * (want - realised)
        xy = xy + DT * realised
        if t >= SETTLE:
            err.append(abs(s.widest() - 360.0 / 8))
    return float(np.mean(err))


def sweep(taus, gains, seeds=range(6)):
    out = {}
    for tau in taus:
        for k in gains:
            vals = [run(sd, tau, k) for sd in seeds]
            out[(tau, k)] = (float(np.mean(vals)), float(np.std(vals)))
    return out


if __name__ == "__main__":
    TAUS = [0.0, 0.15, 0.35, 0.55]
    GAINS = [1.2, 2.5]
    res = sweep(TAUS, GAINS)

    print("mean ring error in degrees, 8 units, moving centre, 6 seeds each\n")
    print(f"{'wheel lag tau':>14} " + " ".join(f"{'k='+str(k):>14}" for k in GAINS))
    for tau in TAUS:
        row = " ".join(f"{res[(tau,k)][0]:7.3f} +-{res[(tau,k)][1]:5.3f}"
                       for k in GAINS)
        print(f"{tau:>11.2f} s  {row}")

    base = res[(0.0, 2.5)][0]
    worst = res[(0.55, 2.5)][0]
    print(f"\nlag alone takes the error from {base:.2f} to {worst:.2f} deg, "
          f"a factor of {worst/base:.1f}")
    for tau in TAUS:
        a, b = res[(tau, 1.2)][0], res[(tau, 2.5)][0]
        better = "k=1.2" if a < b else "k=2.5"
        print(f"  at tau={tau:.2f}s the better gain is {better} "
              f"({a:.3f} vs {b:.3f} deg)")
