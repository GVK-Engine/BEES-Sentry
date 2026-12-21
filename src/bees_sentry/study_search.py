import sys
import numpy as np

sys.path.insert(0, ".")
from bees_sentry.mission import levy_step

ARENA = 6.0
SENSE = 2.2
SPEED = 0.55
DT = 0.05
T_MAX = 400.0
N_SCOUTS = 8
TRIALS = 400
START = np.array([-ARENA + 0.8, -ARENA + 0.8])


def draw(kind, rng):
    if kind == "levy":
        return levy_step(rng)
    if kind == "brownian":
        return 1.2
    if kind == "ballistic":
        return 6.0
    raise ValueError(kind)


def first_detection(kind, seed):
    rng = np.random.default_rng(seed)
    while True:
        target = rng.uniform(-ARENA + 1.0, ARENA - 1.0, 2)
        if np.hypot(*(target - START)) > 2.0 * SENSE:
            break
    xy = START + rng.normal(0, 0.45, (N_SCOUTS, 2))
    head = rng.uniform(0, 2 * np.pi, N_SCOUTS)
    goal = xy.copy()
    have = np.zeros(N_SCOUTS, dtype=bool)
    for n in range(int(T_MAX / DT)):
        for i in range(N_SCOUTS):
            if not have[i] or np.hypot(*(goal[i] - xy[i])) < 0.15:
                head[i] += rng.normal(0, 0.6)
                d = draw(kind, rng)
                g = xy[i] + d * np.array([np.cos(head[i]), np.sin(head[i])])
                if np.any(np.abs(g) > ARENA):
                    head[i] += np.pi
                    g = xy[i] + d * np.array([np.cos(head[i]),
                                              np.sin(head[i])])
                goal[i] = np.clip(g, -ARENA, ARENA)
                have[i] = True
            v = goal[i] - xy[i]
            m = np.hypot(*v)
            if m > 1e-9:
                xy[i] = xy[i] + DT * SPEED * v / m
        if np.min(np.hypot(*(xy - target).T)) < SENSE:
            return n * DT
    return None


if __name__ == "__main__":
    print(f"time for any of {N_SCOUTS} scouts, all deployed together at one "
          f"corner, to come within {SENSE} m of a target placed uniformly in "
          f"a {2*ARENA:.0f} m square")
    print(f"{TRIALS} trials per walk, speed {SPEED} m/s\n")
    out = {}
    for kind in ("levy", "brownian", "ballistic"):
        ts = [first_detection(kind, sd) for sd in range(TRIALS)]
        found = np.array([t for t in ts if t is not None])
        rate = len(found) / len(ts)
        out[kind] = found
        print(f"{kind:<10} found {100*rate:5.1f}%   median {np.median(found):6.2f} s"
              f"   mean {found.mean():6.2f} s   p90 {np.percentile(found,90):6.2f} s")
    np.savez("search_runs.npz", **out)
    b = np.median(out["brownian"]) / np.median(out["levy"])
    a = np.median(out["ballistic"]) / np.median(out["levy"])
    print(f"\nheavy tail beats the fixed-step walk by {b:.2f}x on the median")
    print(f"heavy tail beats the ballistic walk by {a:.2f}x on the median")
    print("\nsaved search_runs.npz")
