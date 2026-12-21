import math
import os
import sys
import types
import xml.etree.ElementTree as ET

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)

ok = True
def check(name, cond):
    global ok; ok = ok and bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")


class Rec:
    def __init__(self, **kw): self.__dict__.update(kw)

def _mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m

_mod("launch", LaunchDescription=lambda a: Rec(actions=a))
_mod("launch.actions",
     DeclareLaunchArgument=lambda *a, **k: Rec(kind="arg"),
     IncludeLaunchDescription=lambda src, launch_arguments=None:
         Rec(kind="include", args=dict(launch_arguments or {})),
     TimerAction=lambda period, actions: Rec(kind="timer", period=period,
                                             actions=actions))
_mod("launch.launch_description_sources",
     PythonLaunchDescriptionSource=lambda p: p)
_mod("launch.substitutions",
     LaunchConfiguration=lambda name: Rec(kind="arg_ref", name=name))
_mod("launch_ros.actions",
     Node=lambda **k: Rec(kind="node", **k))
_mod("launch_ros.parameter_descriptions",
     ParameterValue=lambda sub, value_type=None: sub)
_mod("ament_index_python.packages",
     get_package_directory=None,
     get_package_share_directory=lambda p: "/opt/ros/humble/share/" + p)

sys.path.insert(0, os.path.join(_here, "bees_sentry"))
_pkg = types.ModuleType("bees_sentry")
_pkg.__path__ = []
sys.modules["bees_sentry"] = _pkg
import sentry_core as _core
_pkg.sentry_core = _core
sys.modules["bees_sentry.sentry_core"] = _core
import world as _world
_pkg.world = _world
sys.modules["bees_sentry.world"] = _world

spec = os.path.join(_here, "launch", "bees_sentry.launch.py")
mod = types.ModuleType("launchfile")
mod.__file__ = spec
exec(compile(open(spec).read(), spec, "exec"), mod.__dict__)

print("launch file, ROS stubbed out\n")
ld = mod.generate_launch_description()
acts = ld.actions

inc = [a for a in acts if getattr(a, "kind", "") == "include"]
timer = [a for a in acts if getattr(a, "kind", "") == "timer"]
nodes = [a for a in acts if getattr(a, "kind", "") == "node"]
nodes += [n for tm in timer for n in tm.actions]
at = {id(n): tm.period for tm in timer for n in tm.actions}

check("gazebo is launched with our own world file",
      len(inc) == 1 and inc[0].args.get("world", "").endswith(".world"))

wf = inc[0].args["world"]
root = ET.parse(wf).getroot()
w = root.find("world")
models = {m.get("name"): m for m in w.findall("model")}
check("the world holds only the walls and the painted route",
      set(models) == {"site_walls", "escape_route"})
route = models["escape_route"].findall("link")
check(f"the target's route is painted on the ground ({len(route)} dashes)",
      len(route) > 150)
span = max(abs(float(L.find("pose").text.split()[0])) for L in route)
check(f"and it is a big loop, {2 * span:.1f} m across", 2 * span > 8.0)
import numpy as _np
from sentry_core import TGT_W as _W, target_at as _TA
_dash = _np.array([[float(v) for v in L.find("pose").text.split()[:2]]
                   for L in route])
_path = _np.array([_TA(s) for s in _np.linspace(0, 2 * math.pi / _W, 4000)])
_off = max(float(_np.hypot(*(_path - p).T).min()) for p in _dash)
check(f"every painted dash sits on the path the target actually drives "
      f"(worst {_off * 1000:.0f} mm)", _off < 0.02)
_w = max(abs(v) for p in _dash for v in p)
check(f"the painted loop is the same size as the driven one "
      f"({2 * _dash[:, 0].max():.1f} x {2 * _dash[:, 1].max():.1f} m)",
      abs(2 * _dash[:, 0].max() - 2 * max(abs(_TA(s)[0]) for s in
          _np.linspace(0, 2 * math.pi / _W, 2000))) < 0.05)
check("the scene opens framed on the site", w.find("gui/camera/pose") is not None)
check("everything in the world is static",
      all(m.findtext("static") == "true" for m in models.values()))

spawns = [n for n in nodes if n.executable == "spawn_entity.py"]
check(f"{mod.ROBOTS} sentries ({mod.ACTIVE} on duty, "
      f"{mod.ROBOTS - mod.ACTIVE} spare) plus two contacts are spawned",
      len(spawns) == mod.ROBOTS + 2)

colours, poses = [], []
names = [s.arguments[s.arguments.index("-entity") + 1] for s in spawns]
rovers = [s for s in spawns if s.arguments[s.arguments.index("-entity") + 1]
          not in ("target", "decoy")]
check("both contacts are vehicles, so both can actually move",
      "target" in names and "decoy" in names)
tgtset = [s for s in spawns
          if s.arguments[s.arguments.index("-entity") + 1] in ("target", "decoy")]
tgt = [s for s in spawns if "target" in s.arguments][0].arguments
import re as _re
_u = _re.search(r'URDF = """(.*?)"""', open(spec).read(), _re.S).group(1)
for _name, _body in (("sentry", mod.SENTRY_BODY), ("contact", mod.CONTACT_BODY)):
    _h = float(_body.split()[2])
    _floor = -_h / 2
    _wheel = -0.02 - 0.05
    check(f"the {_name} chassis clears the ground "
          f"({_floor - _wheel:+.3f} m above the wheel contact)",
          _floor > _wheel)

from sentry_core import target_at as _ta, decoy_at as _da
for _s in tgtset:
    _a = _s.arguments
    _nm = _a[_a.index("-entity") + 1]
    _want = _ta(0.0) if _nm == "target" else _da(0.0)
    _got = (float(_a[_a.index("-x") + 1]), float(_a[_a.index("-y") + 1]))
    check(f"the {_nm} spawns on its own path, not beside the other one",
          math.hypot(_got[0] - _want[0], _got[1] - _want[1]) < 0.05)

check("the target is the only red thing in the scene",
      "Gazebo/Red" in open(tgt[tgt.index("-file") + 1]).read())
for s in rovers:
    a = s.arguments
    urdf = a[a.index("-file") + 1]
    txt = open(urdf).read()
    ET.fromstring(txt)
    colours.append(txt.split("<material>")[1].split("</material>")[0])
    poses.append((float(a[a.index("-x") + 1]), float(a[a.index("-y") + 1])))

check(f"the {mod.ACTIVE} on duty are all one colour - they are "
      f"interchangeable, the formation is the point",
      len(set(colours[:mod.ACTIVE])) == 1)
check("every spare is black, so a replacement sweeping in is obvious",
      set(colours[mod.ACTIVE:]) == {"Gazebo/Black"})
check("and black is not used on duty, so the two never look alike",
      "Gazebo/Black" not in colours[:mod.ACTIVE])
check("no rover is red", not any("Red" in c for c in colours))
from sentry_core import target_at, decoy_at
near = min(math.hypot(x - cx, y - cy) for x, y in poses
           for cx, cy in (target_at(0.0), decoy_at(0.0)))
check(f"no contact is detectable at launch (nearest {near:.2f} m vs 2.2 m range)",
      near > 2.2 + 0.3)
duty, spare = poses[:mod.ACTIVE], poses[mod.ACTIVE:]
check("the ones on duty launch bunched on one edge, not on a ring",
      max(y for _, y in duty) - min(y for _, y in duty) < 0.1)
check(f"a spare is parked in each of the {len(spare)} corners",
      len(spare) == 4
      and len({(x > 0, y > 0) for x, y in spare}) == 4)
reach = max(math.hypot(x, y) for x, y in spare)
check(f"every corner is inside the walls (furthest {reach:.2f} m)",
      all(abs(v) < 6.0 for p in spare for v in p))
worst = max(min(math.hypot(x - cx, y - cy) for x, y in spare)
            for cx, cy in [target_at(t / 10.0) for t in range(0, 1400, 20)])
check(f"wherever the target goes, some spare is within {worst:.1f} m of it",
      worst < 7.5)
check("no spare is parked on the duty line",
      min(math.hypot(x - dx, y - dy) for x, y in spare
          for dx, dy in duty) > 1.0)

sep = min(math.hypot(poses[i][0] - poses[j][0], poses[i][1] - poses[j][1])
          for i in range(len(poses)) for j in range(i + 1, len(poses)))
check(f"no two rovers overlap at spawn (closest {sep:.2f} m)", sep > 0.35)

ctrl = [n for n in nodes if n.executable == "sentry_node"][0]
p = ctrl.parameters[0]
when = sorted(at[id(s)] for s in spawns)
apart = min(b - a for a, b in zip(when, when[1:]))
check(f"the vehicles are spawned one at a time, {apart:.1f} s apart, "
      f"not all at once", apart >= 0.5)
check(f"the controller starts after the last vehicle is in "
      f"({at[id(ctrl)]:.1f} s vs last spawn {when[-1]:.1f} s)",
      at[id(ctrl)] >= when[-1] + 2.0)
check("controller is not fed any pose offset (diff_drive reports world)",
      "start_x" not in p and "start_y" not in p)
check("controller runs on simulation time", p["use_sim_time"] is True)
check("controller is told how valuable each contact is",
      p["quality"] == [0.9, 0.2])
check("it is given no site positions - it has to find them",
      "sites" not in p and "evade_at" not in p)
ev = [e.split(",") for e in p["events"]]
check("every scripted event names a rover that exists, or 'near'/'clear'",
      all(u.strip() in ("near", "clear") or 0 <= int(u) < p["robots"]
          for _, _, u in ev))
check("events are in time order and start after the ring forms",
      [float(t) for t, _, _ in ev] == sorted(float(t) for t, _, _ in ev)
      and float(ev[0][0]) > 60.0)
check("the demo shows loss and reinforcement",
      {k.strip() for _, k, _ in ev} == {"lose", "back"})
lost = [u.strip() for _, k, u in ev if k.strip() == "lose"]
killed = {int(u) for u in lost if u not in ("near", "clear")}
called = [u.strip() for _, k, u in ev if k.strip() == "back"]
named = {int(u) for u in called if u != "near"}
check(f"a destroyed unit is never revived - a spare is sent instead "
      f"(lost {lost}, replacements {called})",
      not (killed & named) and all(c >= p["active"] for c in named))
check("there are at least as many spares as units destroyed",
      p["robots"] - p["active"] >= len(lost))

sys.path.insert(0, os.path.join(_here, "stub"))
sys.path.insert(0, os.path.join(_here, "bees_sentry"))
from stubs import install as _install
_install()
from sentry_node import SentryNode as _Node
_n = _Node()
for key in ("events", "radius", "k_gap", "active", "robots"):
    if key == "k_gap":
        continue
    mine = _n.get_parameter(key).value
    check(f"the launch file and the node agree on {key}",
          list(mine) == list(p[key]) if isinstance(mine, list)
          else mine == p[key])
check("k_gap is a launch argument, so it is passed not hardcoded",
      not isinstance(p["k_gap"], float))

print("\nALL PASS" if ok else "\nSOMETHING FAILED")
