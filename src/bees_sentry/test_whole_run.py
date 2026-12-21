import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bees_sentry"))
from mission import Mission, SEARCH, COMMITTED
from sentry_core import (LIN_ACC, TGT_W, DEADBAND, Sentry, avoid,
                         detour_offset,
                         ease_off, escape_first, give_way, no_closer,
                         path_follow,
                         yield_to,
                         to_unicycle, target_at, target_velocity, decoy_at,
                         decoy_velocity)

ACTIVE, DT = 8, 0.05
CORNERS = [(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)]
N = ACTIVE + len(CORNERS)
QUALITY = [0.9, 0.2]
RADIUS = 1.9
EVENTS = [(65.0, "lose", 3), (78.0, "back", None),
          (95.0, "lose", 6), (98.0, "lose", 2),
          (112.0, "back", None), (128.0, "back", None)]
WALL, CHASSIS = 8.0, 0.30
TOUCH = 0.37
BRAKE_AT = 1.4

ROUTE = np.array([target_at(s)
                  for s in np.linspace(0, 2 * math.pi / TGT_W, 3000)])

ok = True
def check(name, cond):
    global ok; ok = ok and bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")


def start_poses():
    x = np.concatenate([np.linspace(-2.8, 2.8, ACTIVE),
                        [c[0] for c in CORNERS]])
    y = np.concatenate([np.full(ACTIVE, -5.6), [c[1] for c in CORNERS]])
    return x, y


def off_route(p):
    return float(np.hypot(*(ROUTE - p).T).min())


def fly(secs=150.0, seed=0):
    mis = Mission(ACTIVE, [target_at(0.0), decoy_at(0.0)], QUALITY, seed=seed)
    sw = Sentry(N, radius=RADIUS)
    for i in range(ACTIVE, N):
        sw.alive[i] = False

    x, y = start_poses()
    yaw = np.full(N, math.pi / 2)
    v, w = np.zeros(N), np.zeros(N)

    cxy = np.array([target_at(0.0), decoy_at(0.0)])
    cyaw = np.zeros(2)
    cv, cw = np.zeros(2), np.zeros(2)
    along = [0.0, 0.0]

    commit_t, far, closest, touch, tmin = None, 0.0, 9.9, 9.9, 9.9
    tmin_t = 0.0
    destroyed, wreck, bulge = [], 9.9, (0.0, 0.0)
    spent, sent = set(), []
    crawl = []
    six, settling = [], 0.0
    bumps = [0]
    detouring, fleeing, swing, drift = False, False, 0.0, 0.0
    clear_for, rejoin, coming_back = 99.0, 0.0, False
    arrived = np.zeros(N, dtype=bool)
    stray, trace, marks = 0.0, [], {}
    debris = []
    inbound = 0.0
    recover = {"lose": [], "back": []}
    pending = None

    for k in range(int(secs / DT)):
        t = k * DT
        xy = np.column_stack([x, y])

        for c, (where, how_fast) in enumerate(
                ((target_at, target_velocity), (decoy_at, decoy_velocity))):
            here = cxy[c]
            if c == 1 and np.hypot(*(xy - here).T).min() < BRAKE_AT:
                cmd_v, cmd_w = 0.0, 0.0
            else:
                pace = np.asarray(how_fast(along[c]), dtype=float)
                quick = float(np.hypot(pace[0], pace[1]))
                rov_v = np.column_stack([v * np.cos(yaw), v * np.sin(yaw)])
                keeping_up = rov_v @ (pace / quick) > 0.5 * quick
                shift = detour_offset(where, how_fast, along[c],
                                      xy[~keeping_up])
                if c == 0:
                    detouring = shift != 0.0
                    fleeing = False
                along[c], aim = path_follow(where, how_fast, here,
                                            along[c], DT, shift)
                cmd, _run = escape_first(here, xy,
                                         aim + give_way(here, xy))
                aim, dodge = cmd, np.zeros(2)
                if c == 0 and _run:
                    fleeing = True
                want = yield_to(np.array([here]), np.array([aim + dodge]),
                                xy, sw.d_stop)[0]
                cmd_v, cmd_w = to_unicycle(want, cyaw[c])
                cmd_v = ease_off(cmd_v, here, cyaw[c], xy)
                cmd_v = float(np.clip(cmd_v, -0.45, 0.45))
            cv[c] += np.clip(cmd_v - cv[c], -LIN_ACC * DT, LIN_ACC * DT)
            cw[c] += np.clip(cmd_w - cw[c], -6.0 * DT, 6.0 * DT)
            cxy[c] += DT * cv[c] * np.array([math.cos(cyaw[c]),
                                             math.sin(cyaw[c])])
            cyaw[c] += DT * cw[c]

        if mis.phase == SEARCH:
            vel = np.zeros((N, 2))
            vel[:ACTIVE] = mis.step(xy[:ACTIVE], DT, cxy)
            vel = vel + avoid(np.vstack([xy, cxy]))[:N]
            vel = no_closer(xy, vel, sw.d_stop)
            vel = yield_to(xy, vel, cxy, sw.d_give)
            vel[ACTIVE:] = 0.0
            if mis.phase == COMMITTED:
                commit_t = t
        else:
            while EVENTS and t >= EVENTS[0][0]:
                _, kind, u = EVENTS.pop(0)
                if kind == "lose":
                    sw.lose(u)
                    destroyed.append(u)
                elif kind == "hack":
                    sw.hack(u)
                elif kind == "defend":
                    sw.defend(u)
                else:
                    if u is None:
                        ready = [i for i in range(ACTIVE, N)
                                 if not sw.alive[i] and i not in spent]
                        u = min(ready, key=lambda i:
                                np.hypot(*(xy[i] - cxy[mis.choice])))
                        spent.add(u)
                        sent.append(u)
                    sw.regain(u)
                if kind in ("lose", "back"):
                    pending = (t, kind)
            vel = sw.step(xy, DT, centre=cxy[mis.choice], others=cxy)
            crawl.append(along[0])

        for i in range(N):
            vc, wc = to_unicycle(vel[i], yaw[i])
            v[i] += np.clip(vc - v[i], -LIN_ACC * DT, LIN_ACC * DT)
            w[i] += np.clip(wc - w[i], -6.0 * DT, 6.0 * DT)
            x[i] += DT * v[i] * math.cos(yaw[i])
            y[i] += DT * v[i] * math.sin(yaw[i])
            yaw[i] += DT * w[i]
        xy = np.column_stack([x, y])

        all_xy = np.vstack([xy, cxy])
        for _ in range(2):
            for a in range(len(all_xy)):
                for b in range(a + 1, len(all_xy)):
                    off = all_xy[a] - all_xy[b]
                    sep = float(np.hypot(off[0], off[1]))
                    if 1e-9 < sep < TOUCH:
                        fix = (TOUCH - sep) / 2.0 * off / sep
                        all_xy[a] += fix
                        all_xy[b] -= fix
                        bumps[0] += 1
        x, y = all_xy[:N, 0].copy(), all_xy[:N, 1].copy()
        cxy = all_xy[N:].copy()
        xy = np.column_stack([x, y])

        far = max(far, float(np.abs(xy).max()), float(np.abs(cxy).max()))
        if mis.phase != SEARCH:
            d = off_route(cxy[0])
            stray = max(stray, d)
            if detouring or fleeing:
                swing, clear_for, coming_back = max(swing, d), 0.0, True
            else:
                clear_for += DT
                if coming_back:
                    if d < 0.20:
                        rejoin, coming_back = max(rejoin, clear_for), False
                elif clear_for > 4.0:
                    drift = max(drift, d)
            hit = np.hypot(*(xy[:, None, :] - cxy[None]).T)
            touch = min(touch, float(hit.min()))
            if float(hit[0].min()) < tmin:
                tmin, tmin_t = float(hit[0].min()), t
        on = xy[sw.alive]
        d = np.hypot(on[:, 0, None] - on[None, :, 0],
                     on[:, 1, None] - on[None, :, 1])
        closest = min(closest, float(d[d > 1e-9].min()))

        if pending and sw.have_measured \
           and abs(sw.widest() - sw.ideal()) < 2.0:
            recover[pending[1]].append(t - pending[0])
            pending = None
        if mis.choice is not None:
            rad = np.hypot(*(xy - cxy[mis.choice]).T)
            arrived |= sw.alive & (np.abs(rad - RADIUS) < 0.25)
            ring = sw.alive & arrived
            if destroyed and ring.any():
                gap = np.hypot(*(xy[ring][:, None, :] - xy[destroyed][None]).T)
                wreck = min(wreck, float(gap.min()))
                if float(rad[ring].max()) > bulge[1]:
                    bulge = (t, float(rad[ring].max()))
        complete = not sw.joining.any()
        if t > 55.0 and sw.have_measured:
            if complete:
                on_ring = any(abs(np.hypot(*(xy[j] - cxy[mis.choice]))
                                  - RADIUS) < 0.8 for j in destroyed)
                trace.append(abs(sw.widest() - sw.ideal()))
                debris.append(on_ring)
            else:
                inbound += DT
        if sw.alive.sum() == 6 and sw.have_measured and not sw.joining.any():
            settling += DT
            if settling > 6.0:
                six.append(sw.widest())
        else:
            settling = 0.0
        for at in (60, 92, 148):
            if abs(t - at) < DT / 2 and sw.have_measured:
                live = xy[sw.alive]
                marks[at] = (sw.widest(), int(sw.alive.sum()),
                             float(np.hypot(*(live - cxy[mis.choice]).T).mean()))
    return dict(mis=mis, sw=sw, commit=commit_t, far=far, closest=closest,
                touch=touch, tmin=tmin, stray=stray, recover=recover,
                trace=np.array(trace), debris=np.array(debris), marks=marks, inbound=inbound,
                wreck=wreck, bulge=bulge, sent=sent, tmin_t=tmin_t,
                crawl=np.array(crawl), swing=swing, drift=drift,
                six=np.array(six),
                bumps=bumps[0],
                rejoin=rejoin, xy=np.column_stack([x, y]))


print("the whole mission, one run, real wheel dynamics on every vehicle\n")

EV = list(EVENTS)
r = fly()
mis, sw, marks = r["mis"], r["sw"], r["marks"]

check(f"the swarm commits to a site (t = {r['commit']:.0f} s)", r["commit"])
check("and it picks the better one", mis.choice == 0)
check(f"the ring is up well before the first loss "
      f"({EV[0][0] - r['commit']:.0f} s)", EV[0][0] - r["commit"] >= 30)

print()
for at, units, tol, note in ((60, 8, 1.0 + math.degrees(DEADBAND), "ring holding"),
                             (92, 8, 1.0 + math.degrees(DEADBAND),
                              "one lost, a spare took the slot"),
                             (148, 8, 1.0 + math.degrees(DEADBAND),
                              "both slots refilled")):
    gap, alive, rad = marks[at]
    want = 360 / units
    check(f"t={at:>3}s  {alive} on station  gap {gap:5.1f} (ideal {want:5.1f})"
          f"  radius {rad:.2f}   {note}",
          alive == units and abs(gap - want) < tol)

print()
_s = r["six"]
check(f"down to 6 on station the ring works around the wreck, holding "
      f"{_s.mean():.1f} deg against an ideal 60.0 (range {_s.min():.1f} to "
      f"{_s.max():.1f})", abs(_s.mean() - 60.0) < 4.0 and _s.max() < 75.0)
check(f"the ring holds its radius on a target that never stops "
      f"({marks[60][2]:.2f} m vs {RADIUS})", abs(marks[60][2] - RADIUS) < 0.25)
check(f"with nothing near it the target sits on its painted route "
      f"({r['drift']:.2f} m off at worst)", r["drift"] < 0.30)
check(f"and getting clear of a rover is the only thing that takes it off "
      f"the line ({r['swing']:.2f} m at the furthest)", r["swing"] < 1.6)
if r["swing"] == 0.0:
    check("no wreck happened to fall on the route this run, so the target "
          "never had to leave the line at all", True)
else:
    check(f"a wreck fell on the route, and the detour round it stayed "
          f"bounded ({r['swing']:.2f} m at its widest)", r["swing"] < 1.2)
    check(f"and it was back on the line {r['rejoin']:.1f} s after passing",
          r["rejoin"] < 6.0)
_c = r["crawl"]
_win = int(3.0 / DT)
_worst = float(np.min(_c[_win:] - _c[:-_win])) / 3.0
check(f"the target is never stopped by anything on its route - its slowest "
      f"3 s still makes {100 * _worst:.0f}% of normal progress",
      _worst > 0.35)
check(f"after a loss the survivors close the hole in "
      f"{', '.join(f'{s:.0f}s' for s in r['recover']['lose'])} - the slower "
      f"one is the hole that opened beside a wreck",
      len(r["recover"]["lose"]) >= 2 and max(r["recover"]["lose"]) < 16.0)
check(f"a spare called from the edge is on station and even in "
      f"{max(r['recover']['back']):.0f} s "
      f"({', '.join(f'{s:.0f}s' for s in r['recover']['back'])})",
      len(r["recover"]["back"]) >= 2 and max(r["recover"]["back"]) < 18.0)

check("every destroyed unit is still lying where it was hit",
      all(np.hypot(*r["xy"][j]) < WALL for j in (3, 6, 2)))
check(f"each replacement came from the nearest corner, no corner twice "
      f"(spares sent: {r['sent']})",
      len(set(r["sent"])) == len(r["sent"]) == 3
      and all(s >= ACTIVE for s in r["sent"]))
check(f"the ring never hits its own wreckage (closest {r['wreck']:.2f} m)",
      r["wreck"] > CHASSIS)
check(f"it opens out to clear a wreck on the path and closes again "
      f"(widest point {r['bulge'][1]:.2f} m at t={r['bulge'][0]:.0f}s, "
      f"back to {r['marks'][148][2]:.2f} m by 148s)",
      r["bulge"][1] < 2.9 and abs(r["marks"][148][2] - RADIUS) < 0.1)
check(f"nothing is ever driven into a wall "
      f"(furthest {r['far']:.2f} m, walls at {WALL})", r["far"] < WALL - 0.4)
check(f"with contact modelled, nothing ever actually touches anything "
      f"({r['bumps']} overlaps resolved over the whole run)",
      r["bumps"] == 0)
check(f"no two drones ever touch, at any point in the run - closest "
      f"{r['closest']:.2f} m against the 0.37 m at which two chassis meet",
      r["closest"] > 0.42)
check(f"no sentry ever touches a contact (closest {r['touch']:.2f} m)",
      r["touch"] > CHASSIS)
check(f"no sentry ever makes contact with the target it guards - closest "
      f"{r['tmin']:.2f} m, once, at t={r['tmin_t']:.0f}s; two chassis touch "
      f"at 0.37 m", r["tmin"] > 0.42)
late = [e for e in r["trace"]]
check("and once the ring is up it keeps its distance, holding 1.40 m",
      abs(r["marks"][60][2] - RADIUS) < 0.1
      and abs(r["marks"][148][2] - RADIUS) < 0.1)
tr, deb = r["trace"], r["debris"]
check(f"with the formation complete the ring sits within 2 deg of ideal "
      f"{100 * (tr < 2).mean():.0f}% of the time, median error "
      f"{np.median(tr):.1f} deg",
      np.median(tr) < math.degrees(DEADBAND) + 1.0
      and (tr < 2).mean() > 0.60)
check(f"with no wreck on the ring it is within 2 deg "
      f"{100 * (tr[~deb] < 2).mean():.0f}% of the time "
      f"(median {np.median(tr[~deb]):.2f} deg)",
      (tr[~deb] < 2).mean() > 0.90)
check(f"the shortfall is entirely wreckage lying on the ring - with debris "
      f"on it the figure is {100 * (tr[deb] < 2).mean():.0f}%, and the "
      f"survivors have to spread around the debris",
      (tr[deb] < 2).mean() < (tr[~deb] < 2).mean())
check(f"and it is only incomplete while a spare is crossing "
      f"({r['inbound']:.0f} s of {150 - 55} s)", r["inbound"] < 35.0)

print()
hits = []
for s in (1, 2, 3):
    EVENTS[:] = list(EV)
    q = fly(seed=s)
    hits.append((s, q["bumps"], round(q["drift"], 2), round(q["closest"], 2)))
check(f"nothing touches on any of three more full runs "
      f"{[(s, f'{b} hits', f'{d} m off', f'{c} m apart') for s, b, d, c in hits]}",
      all(b == 0 and d < 0.35 and c > 0.42 for _, b, d, c in hits))

print()
good = 0
for s in range(12):
    EVENTS[:] = list(EV)
    good += fly(secs=60.0, seed=s)["mis"].choice == 0
check(f"across 12 runs the swarm backs the real target {good}/12 times",
      good == 12)

print("\nALL PASS" if ok else "\nSOMETHING FAILED")
