import math
import sys
import numpy as np

sys.path.insert(0, ".")
from bees_sentry.sentry_core import TWO_PI

N0 = 8
K = 2.5
DT = 0.02
T_END = 60.0
T_LOSS = 20.0
LOST = 3


def wrap(a):
    return (a + math.pi) % TWO_PI - math.pi


def gaps(phi):
    s = np.sort(phi % TWO_PI)
    return np.diff(np.concatenate([s, [s[0] + TWO_PI]]))


def cover_cost(phi):
    return 0.5 * gaps(phi).max()


def step_gap(phi):
    s = np.argsort(phi % TWO_PI)
    g = gaps(phi)
    rate = np.zeros_like(phi)
    n = len(phi)
    for r in range(n):
        rate[s[r]] = K * (g[r] - g[(r - 1) % n])
    return rate


def step_bearing(phi, targets):
    return K * np.array([wrap(t - p) for p, t in zip(phi, targets)])


def run(mode, relabel):
    rng = np.random.default_rng(4)
    phi = np.sort(rng.uniform(0, TWO_PI, N0))
    alive = np.ones(N0, dtype=bool)
    targets = np.arange(N0) * TWO_PI / N0
    ts, cost = [], []
    for n in range(int(T_END / DT)):
        t = n * DT
        if abs(t - T_LOSS) < DT / 2:
            for i in np.where(alive)[0][:LOST]:
                alive[i] = False
            if relabel:
                m = int(alive.sum())
                targets = np.zeros(N0)
                targets[alive] = np.arange(m) * TWO_PI / m
        idx = np.where(alive)[0]
        if mode == "gap":
            rate = np.zeros(N0)
            rate[idx] = step_gap(phi[idx])
        else:
            rate = np.zeros(N0)
            rate[idx] = step_bearing(phi[idx], targets[idx])
        phi = phi + DT * rate
        ts.append(t)
        cost.append(math.degrees(cover_cost(phi[idx])))
    return np.array(ts), np.array(cost), int(alive.sum())


def settled(ts, cost, ideal, tol=0.5):
    after = ts >= T_LOSS
    bad = np.where(np.abs(cost[after] - ideal) > tol)[0]
    if len(bad) == 0:
        return 0.0
    return float(ts[after][bad[-1]] - T_LOSS)


if __name__ == "__main__":
    runs = {
        "gap control, nothing told to anyone": run("gap", relabel=False),
        "bearing control, no commander": run("bearing", relabel=False),
        "bearing control, commander reassigns": run("bearing", relabel=True),
    }
    ideal = math.degrees(math.pi / (N0 - LOST))
    print(f"coverage cost H in degrees, ideal after the loss = {ideal:.2f}\n")
    for name, (ts, c, left) in runs.items():
        pre = c[ts < T_LOSS][-1]
        end = c[-1]
        print(f"{name:<40} before {pre:6.2f}   after {end:6.2f}   "
              f"recovery {settled(ts, c, ideal):5.1f} s")
    np.savez("baseline_runs.npz",
             **{f"{k}": np.vstack(v[:2]) for k, v in
                zip(["gap", "bearing_none", "bearing_cmd"], runs.values())},
             ideal=ideal, t_loss=T_LOSS)
    print("\nsaved baseline_runs.npz")
