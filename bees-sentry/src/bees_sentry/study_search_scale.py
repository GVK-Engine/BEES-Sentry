import sys
import numpy as np

sys.path.insert(0, ".")
from bees_sentry.mission import levy_step

SENSE = 2.2
SPEED = 0.55
DT = 0.05
N_SCOUTS = 8
TRIALS = 250


def draw(kind, rng, scale):
    if kind == "levy":
        return levy_step(rng, scale=1.2, cap=scale)
    return 1.2


def first_detection(kind, seed, arena, t_max):
    rng = np.random.default_rng(seed)
    start = np.array([-arena + 0.8, -arena + 0.8])
    while True:
        target = rng.uniform(-arena + 1.0, arena - 1.0, 2)
        if np.hypot(*(target - start)) > 2.0 * SENSE:
            break
    xy = start + rng.normal(0, 0.45, (N_SCOUTS, 2))
    head = rng.uniform(0, 2 * np.pi, N_SCOUTS)
    goal = xy.copy()
    have = np.zeros(N_SCOUTS, dtype=bool)
    for n in range(int(t_max / DT)):
        for i in range(N_SCOUTS):
            if not have[i] or np.hypot(*(goal[i] - xy[i])) < 0.15:
                head[i] += rng.normal(0, 0.6)
                d = draw(kind, rng, arena)
                g = xy[i] + d * np.array([np.cos(head[i]), np.sin(head[i])])
                if np.any(np.abs(g) > arena):
                    head[i] += np.pi
                    g = xy[i] + d * np.array([np.cos(head[i]),
                                              np.sin(head[i])])
                goal[i] = np.clip(g, -arena, arena)
                have[i] = True
            v = goal[i] - xy[i]
            m = np.hypot(*v)
            if m > 1e-9:
                xy[i] = xy[i] + DT * SPEED * v / m
        if np.min(np.hypot(*(xy - target).T)) < SENSE:
            return n * DT
    return t_max


print("median time to first detection, scouts deployed together at a corner")
print(f"{'arena':>8} {'width/sense':>12} {'levy':>9} {'fixed step':>12} {'gain':>7}")
rows = []
for arena in (6.0, 10.0, 16.0, 24.0):
    tmax = 60.0 * arena
    lv = np.median([first_detection("levy", s, arena, tmax)
                    for s in range(TRIALS)])
    bw = np.median([first_detection("brownian", s, arena, tmax)
                    for s in range(TRIALS)])
    rows.append((arena, 2 * arena / SENSE, lv, bw, bw / lv))
    print(f"{2*arena:7.0f}m {2*arena/SENSE:11.1f} {lv:8.1f}s {bw:11.1f}s "
          f"{bw/lv:6.2f}x")
np.save("search_scale.npy", np.array(rows))
print("\nsaved search_scale.npy")
