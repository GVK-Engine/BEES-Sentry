import math
import numpy as np
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bees_sentry"))
from sentry_core import LIN_ACC, Sentry, to_unicycle

START_DEG = [0, 25, 50, 75, 100, 180, 205, 285, 315]
DUTY = 8
N = len(START_DEG)
START_R, DT, CHASSIS, RING = 3.2, 0.05, 0.30, 1.8

EVENTS = [(22.0, "lose", 3), (44.0, "lose", 6), (66.0, "back", 8)]
MARKS = ((20, 8, 1.5, ""),
         (42, 7, 1.5, ""),
         (64, 6, 1.5, ""),
         (94, 7, 3.0, "two wrecks are parked on the ring itself here, so "
                      "the seven have to spread around the debris"))

ok = True
def check(name, cond):
    global ok; ok = ok and bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")


def fly(secs=95.0, events=EVENTS):
    sw = Sentry(N, radius=RING, d_safe=0.45, max_speed=0.40)
    sw.lose(DUTY)
    a = np.radians(START_DEG)
    x, y, yaw = START_R * np.cos(a), START_R * np.sin(a), a + np.pi
    v, w = np.zeros(N), np.zeros(N)
    closest, when = 9.9, 0.0
    todo = list(events)
    marks = {}

    for k in range(int(secs / DT)):
        t = k * DT
        while todo and t >= todo[0][0]:
            _, kind, unit = todo.pop(0)
            sw.lose(unit) if kind == "lose" else sw.regain(unit)
        for at, *_ in MARKS:
            if abs(t - at) < DT / 2:
                marks[at] = sw.widest()
        cmd = sw.step(np.column_stack([x, y]), DT, centre=(0.0, 0.0))
        for i in range(N):
            vc, wc = to_unicycle(cmd[i], yaw[i])
            v[i] += np.clip(vc - v[i], -LIN_ACC * DT, LIN_ACC * DT)
            w[i] += np.clip(wc - w[i], -6.0 * DT, 6.0 * DT)
            x[i] += DT * v[i] * math.cos(yaw[i])
            y[i] += DT * v[i] * math.sin(yaw[i])
            yaw[i] += DT * w[i]
        p = np.column_stack([x, y])[sw.alive]
        d = np.hypot(p[:, 0, None] - p[None, :, 0], p[:, 1, None] - p[None, :, 1])
        m = float(d[d > 1e-9].min())
        if m < closest:
            closest, when = m, t
    return closest, when, sw, np.column_stack([x, y]), marks


print("control law on real unicycle dynamics\n")

closest, when, sw, pos, marks = fly()
live = pos[sw.alive]
r = np.hypot(live[:, 0], live[:, 1])

check(f"no two rovers on station ever touch "
      f"(closest {closest:.2f} m at t={when:.0f} s)", closest > CHASSIS)
check(f"the survivors sit on the painted ring (radius {r.mean():.2f} m)",
      abs(r.mean() - RING) < 0.15)
check("none of them ends up on the asset", r.min() > RING - 0.3)

for at, units, tol, why in MARKS:
    want = 360 / units
    check(f"t={at:>2}s  {units} on station  gap {marks[at]:5.1f} deg "
          f"(ideal {want:.1f})" + (f"  - {why}" if why else ""),
          abs(marks[at] - want) < tol)

for j in (3, 6):
    check(f"unit {j} is still lying where it died "
          f"({np.hypot(*pos[j]):.2f} m out), it was never revived",
          not sw.alive[j])
check(f"the spare that replaced one of them is on station "
      f"({np.hypot(*pos[DUTY]):.2f} m, holding just outside the debris)",
      sw.alive[DUTY] and abs(np.hypot(*pos[DUTY]) - RING) < 0.4)

print("\nALL PASS" if ok else "\nSOMETHING FAILED")
print("\nthis says the control law is sound. only a Gazebo run tests Gazebo.")
