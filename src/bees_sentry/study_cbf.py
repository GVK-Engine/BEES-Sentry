import sys
import numpy as np

sys.path.insert(0, "bees_sentry")
from sentry_core import cbf_filter, no_closer

D_STOP = 0.55
CONTACT = 0.37
DT = 0.02
STEPS = 200


def worst_closing(xy, vel, d_stop=D_STOP):
    xy = np.asarray(xy, dtype=float)
    vel = np.asarray(vel, dtype=float)
    worst = -np.inf
    for i in range(len(xy)):
        for j in range(i + 1, len(xy)):
            d = xy[i] - xy[j]
            gap = float(np.hypot(d[0], d[1]))
            if not 1e-9 < gap < d_stop:
                continue
            worst = max(worst, float((vel[j] - vel[i]) @ (d / gap)))
    return worst if np.isfinite(worst) else 0.0


def squeeze_case():
    xy = np.array([[0.0, 0.0], [0.50, 0.0],
                   [-0.25, 0.433], [-0.25, -0.433]])
    vel = np.zeros((4, 2))
    for i in (1, 2, 3):
        d = xy[0] - xy[i]
        vel[i] = 0.5 * d / np.hypot(*d)
    return xy, vel


def min_gap(xy):
    n = len(xy)
    return min(float(np.hypot(*(xy[i] - xy[j])))
               for i in range(n) for j in range(i + 1, n))


def drift(xy0, vel, filt):
    xy = np.array(xy0, dtype=float)
    worst = min_gap(xy)
    for _ in range(STEPS):
        xy = xy + DT * filt(xy, vel)
        worst = min(worst, min_gap(xy))
    return worst


def crowd(rng, n, box):
    for _ in range(400):
        xy = rng.uniform(-box, box, (n, 2))
        if min_gap(xy) > D_STOP + 0.05:
            return xy, rng.normal(0.0, 0.5, (n, 2))
    return None, None


def bench(filt, seeds, n, box):
    rng = np.random.default_rng(seeds)
    gaps = []
    for _ in range(120):
        p, v = crowd(rng, n, box)
        if p is None:
            continue
        gaps.append(drift(p, v, filt))
    return np.array(gaps)


if __name__ == "__main__":
    sweep = lambda p, v: no_closer(p, v, D_STOP)

    print("1. the counterexample stated in Section III")
    print("   three units each commanded 0.5 m/s straight at a fourth that "
          "is commanded nothing\n")
    xy, vel = squeeze_case()
    rows = [("no filter at all", lambda p, v: v),
            ("single sweep, what shipped", sweep)]
    for g in (1.0, 5.0, 20.0):
        rows.append((f"CBF QP, cubic, gamma={g:g}",
                     lambda p, v, g=g: cbf_filter(p, v, D_STOP, g, power=3)))
    for g in (1.0, 5.0, 20.0):
        rows.append((f"CBF QP, linear, gamma={g:g}",
                     lambda p, v, g=g: cbf_filter(p, v, D_STOP, g, power=1)))
    for name, f in rows:
        print(f"   {name:<30} worst closing left {worst_closing(xy, f(xy, vel)):+.4f} m/s")

    print("\n2. does the pair separation actually hold?")
    print(f"   200 steps of {DT} s from crowded but legal starts, "
          f"d_stop = {D_STOP} m, contact = {CONTACT} m\n")
    cfgs = [("single sweep, what shipped", sweep)]
    for g in (1.0, 5.0, 20.0):
        cfgs.append((f"CBF QP, cubic, gamma={g:g}",
                     lambda p, v, g=g: cbf_filter(p, v, D_STOP, g, power=3)))
    for g in (1.0, 5.0, 20.0):
        cfgs.append((f"CBF QP, linear, gamma={g:g}",
                     lambda p, v, g=g: cbf_filter(p, v, D_STOP, g, power=1)))

    for name, f in cfgs:
        allg = []
        for n, box in ((4, 1.4), (8, 2.2), (12, 2.8)):
            allg.append(bench(f, 101 + n, n, box))
        g = np.concatenate(allg)
        print(f"   {name:<30} worst gap {g.min():.4f} m   "
              f"below d_stop {100*(g < D_STOP - 1e-6).mean():5.1f}%   "
              f"reached contact {100*(g < CONTACT).mean():5.1f}%")

    print("\n3. how invasive each form is, which is what decides between "
          "them\n")
    variants = [("sweep, what shipped", sweep),
                ("CBF QP, cubic, gamma=1",
                 lambda p, v: cbf_filter(p, v, D_STOP, 1.0, power=3)),
                ("CBF QP, linear, gamma=20",
                 lambda p, v: cbf_filter(p, v, D_STOP, 20.0, power=1))]
    for name, f in variants:
        rng = np.random.default_rng(3)
        dev, touched, total = [], 0, 0
        for _ in range(300):
            p, v = crowd(rng, 8, 2.2)
            if p is None:
                continue
            out = f(p, v)
            for i in range(len(p)):
                total += 1
                dd = float(np.hypot(*(out[i] - v[i])))
                if dd > 1e-9:
                    touched += 1
                    dev.append(dd)
        dev = np.array(dev) if dev else np.array([0.0])
        print(f"   {name:<26} altered {100*touched/max(total,1):5.1f}% of "
              f"commands, median change {np.median(dev):.3f} m/s, "
              f"p90 {np.percentile(dev,90):.3f} m/s")
