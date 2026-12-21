import math
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, "stub"))
sys.path.insert(0, os.path.join(_here, "bees_sentry"))
import stubs
from stubs import install, fake_odom
Pub = install()

import numpy as np
from sentry_core import off_route, target_at
from sentry_node import (SentryNode, yaw_of, CLEAR_FRACTION, WAIT_CLEAR)

ok = True
def check(name, cond):
    global ok; ok = ok and bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")


print("sentry_node checks (ROS stubbed out)\n")

n = SentryNode()
topics = [t for t, _ in n.subs]
ROBOTS, ACTIVE = n.n, n.active
check(f"listens to all {ROBOTS} sentries ({ACTIVE} on duty, "
      f"{ROBOTS - ACTIVE} spare) and both contacts",
      topics == [f"/robot{i}/odom" for i in range(ROBOTS)]
      + ["/target/odom", "/decoy/odom"])
check("the spares start off station, so they are not in the ring yet",
      n.swarm.alive[:ACTIVE].all() and not n.swarm.alive[ACTIVE:].any())
check("node has one timer", len(n.timers) == 1)

tick = n.timers[0]
tick()
check("stays quiet until everything has reported", len(Pub.sent) == 0)

for i in range(ROBOTS):
    n.subs[i][1](fake_odom(-1.6 + 0.45 * i, -5.6, math.pi / 2))
n.subs[ROBOTS][1](fake_odom(0.0, 0.0, 0.0))
n.subs[ROBOTS + 1][1](fake_odom(-1.0, 0.0, 0.0))
tick()

check("it reads both contacts' live positions",
      n.contact[0] == [0.0, 0.0] and n.contact[1] == [-1.0, 0.0])
check("it drives the sentries and both contacts",
      sorted({t for t, _, _ in Pub.sent}) ==
      sorted([f"/robot{i}/cmd_vel" for i in range(ROBOTS)]
             + ["/target/cmd_vel", "/decoy/cmd_vel"]))
check("the contacts are moving from the first tick",
      any(t == "/target/cmd_vel" and (v, w) != (0.0, 0.0)
          for t, v, w in Pub.sent))

for a in (-2.5, -1.0, 0.0, 0.7, 3.0):
    q = fake_odom(0, 0, a).pose.pose.orientation
    if abs(yaw_of(q) - a) > 1e-9:
        check(f"yaw_of recovers {a}", False); break
else:
    check("yaw_of recovers the yaw from a quaternion", True)

check("it searches before it guards anything", n.mission.phase == "search")

n.mission.phase = "committed"
n.mission.choice = 0
for _ in range(int(150 / n.dt)):
    tick()

check("the whole script ran", not n.events)
check(f"{ACTIVE} on station at the end, so the ideal gap is 360/{ACTIVE}",
      n.swarm.alive.sum() == ACTIVE
      and abs(n.swarm.ideal() - 360 / ACTIVE) < 0.01)
gone = [i for i in range(ACTIVE) if not n.swarm.alive[i]]
check(f"three of the units on duty were destroyed and stayed destroyed "
      f"({gone})", len(gone) == 3)
wrecks = [off_route(np.asarray(n.poses[i], dtype=float)) for i in gone]
check(f"and none of the wreckage landed on the route "
      f"(nearest {min(wrecks):.2f} m off it)", min(wrecks) > 0.6)
check("the slots were filled by spares instead",
      n.swarm.alive[8] and n.swarm.alive[9] and n.swarm.alive[10])
check("a log row is kept per tick", len(n.log) > 2000)

n.swarm.lose(6)
Pub.sent.clear()
tick()
last = {t: (v, w) for t, v, w in Pub.sent}
check("a destroyed unit is commanded to stop, not to drive off",
      last["/robot6/cmd_vel"] == (0.0, 0.0))
script = SentryNode().get_parameter("events").value
lost = [e.split(",")[2].strip() for e in script if ",lose," in e]
killed = {int(c) for c in lost if c != "clear"}
called = [e.split(",")[2].strip() for e in script if ",back," in e]
named = {int(c) for c in called if c != "near"}
check(f"nothing destroyed is ever revived (lost {lost}, "
      f"replacements {called})", not (killed & named))
check("every spare called in is one of the reserves, not a duty unit",
      all(c >= ACTIVE for c in named))
check(f"there are {ROBOTS - ACTIVE} spares for {len(lost)} losses",
      ROBOTS - ACTIVE >= len(lost))
n2 = SentryNode()
for i in range(n2.n):
    n2.poses[i] = [0.0, 0.0] if i < n2.active else [float(i), 0.0]
n2.contact[0] = [0.0, 0.0]
n2.mission.choice = 0
first = n2.nearest_spare()
check(f"'near' sends the closest parked spare (chose {first})",
      first == n2.active)
check("and never sends the same spare twice",
      n2.nearest_spare() == n2.active + 1)

n3 = SentryNode()
n3.contact[0] = [0.0, 0.0]
n3.mission.choice = 0
rad = n3.swarm.radius
for k in range(n3.active):
    a = -math.pi / 2 + math.pi * k / (n3.active - 1)
    n3.poses[k] = [rad * math.cos(a), rad * math.sin(a)]
for k in range(n3.active, n3.n):
    n3.poses[k] = [0.0, 9.0]
n3.poses[n3.active] = [0.6, 0.0]
n3.poses[n3.active + 1] = [-2.6, 0.0]
check("the replacement is the spare nearest the hole, not the centre",
      n3.nearest_spare() == n3.active + 1)
check("while the living are still being driven",
      last["/robot0/cmd_vel"] != (0.0, 0.0))

n4 = SentryNode()
n4.contact[0] = [0.0, 0.0]
n4.mission.choice = 0
ring = n4.swarm.radius
want = CLEAR_FRACTION * ring
for k in range(n4.active):
    a = 2 * math.pi * k / n4.active
    n4.poses[k] = [ring * math.cos(a), 0.02 * ring * math.sin(a)]
check("with the whole ring lying along the route, nobody may be lost",
      n4.clear_of_route_unit(want) is None)

a = np.linspace(0, 2 * math.pi, 180, endpoint=False)
spots = ring * np.stack([np.cos(a), np.sin(a)], 1)
flank = spots[int(np.argmax([off_route(p) for p in spots]))]
check(f"the rule asks for {want:.2f} m, and this ring can reach "
      f"{off_route(flank):.2f} m, so it is satisfiable",
      off_route(flank) >= want)
n4.poses[2] = list(flank)
check("and a unit out on the flank is the one taken",
      n4.clear_of_route_unit(want) == 2)

n.save("/tmp/_t.csv")
rows = [r.split(",") for r in open("/tmp/_t.csv").read().strip().split("\n")]
head, body = rows[0], rows[1:]
col = {name: k for k, name in enumerate(head)}
ROBOTS = n.n

check("csv has one row per tick plus the header", len(body) == len(n.log))
check("every row is the same width as the header",
      all(len(r) == len(head) for r in body))

want = ["time_s", "n_alive", "widest_gap_deg", "ideal_gap_deg",
        "honest_gap_deg", "honest_ideal_deg",
        "min_pair_m", "min_to_target_m",
        "target_x", "target_y", "target_off_route_m",
        "phase", "committed_to", "votes_target", "votes_decoy",
        "found_target", "found_decoy", "captured_unit", "wmsr_on",
        "wrecks_on_ring"]
lead = len(want)
check("csv leads with the columns Section III is plotted from",
      head[:lead] == want)
check("every gap is logged, not just the widest",
      head[lead:lead + ROBOTS] == [f"gap_{i}" for i in range(ROBOTS)])
poses = []
for i in range(ROBOTS):
    poses += [f"x{i}", f"y{i}", f"alive{i}"]
check("every rover's pose is logged, so plots and video share one source",
      head[lead + ROBOTS:] == poses)

pairs = [float(r[col["min_pair_m"]]) for r in body
         if r[col["min_pair_m"]] not in ("", "nan")]
check(f"closest-pair distance recorded every tick ({len(pairs)} values)",
      len(pairs) > 0)
check("and it is never negative or absurd",
      all(0.0 <= v < 50.0 for v in pairs))
check("the run reports the closest any two rovers came",
      hasattr(n, "closest_pair") and n.closest_pair <= min(pairs) + 1e-6)
check("n_alive never exceeds the fleet",
      all(0 <= int(r[col["n_alive"]]) <= ROBOTS for r in body))
check("each alive flag is 0 or 1",
      all(r[col[f"alive{i}"]] in ("0", "1")
          for r in body for i in range(ROBOTS)))

phases = {r[col["phase"]] for r in body}
check(f"the mission phase is logged every tick ({sorted(phases)})",
      phases <= {"search", "committed", "refused"} and len(phases) >= 1)
check("votes on a contact never exceed the scouts that have seen it",
      all(int(r[col["votes_target"]]) <= int(r[col["found_target"]]) and
          int(r[col["votes_decoy"]]) <= int(r[col["found_decoy"]])
          for r in body))

kinds = [e.split(",")[1].strip() for e in n.get_parameter("events").value]
check("the shipped run has no capture in it, only losses and reinforcements",
      set(kinds) == {"lose", "back"})
check("nothing is logged as captured, and W-MSR stays off",
      {int(r[col["captured_unit"]]) for r in body} == {-1}
      and {r[col["wmsr_on"]] for r in body} == {"0"})
check("capture still works when it is asked for",
      (n.swarm.hack(5) or n.swarm.liar == 5))
check("switching the defence on sets the wider listening window",
      (n.swarm.defend(2) or (n.swarm.defended and n.swarm.k_side == 2)))
n.swarm.liar, n.swarm.defended, n.swarm.k_side = None, False, 1

check("the run records how far the target strayed from its painted line",
      hasattr(n, "stray"))

print("\nALL PASS" if ok else "\nSOMETHING FAILED")
