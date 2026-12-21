import math

from bees_sentry.sentry_core import TGT_W, target_at, target_velocity

ARENA = 16.0
WALL_H = 0.35
RING_TILES = 72


def _tile(i, n, radius):
    a = 2 * math.pi * i / n
    x, y = radius * math.cos(a), radius * math.sin(a)
    return f"""
    <link name="tile{i}">
      <pose>{x:.3f} {y:.3f} 0.003 0 0 {a + math.pi / 2:.4f}</pose>
      <visual name="v">
        <geometry><box><size>0.10 0.035 0.006</size></box></geometry>
        <material>
          <ambient>0.95 0.85 0.15 1</ambient>
          <diffuse>0.95 0.85 0.15 1</diffuse>
          <emissive>0.35 0.30 0.05 1</emissive>
        </material>
      </visual>
    </link>"""


def _wall(name, x, y, sx, sy):
    return f"""
    <link name="{name}">
      <pose>{x} {y} {WALL_H / 2} 0 0 0</pose>
      <collision name="c">
        <geometry><box><size>{sx} {sy} {WALL_H}</size></box></geometry>
      </collision>
      <visual name="v">
        <geometry><box><size>{sx} {sy} {WALL_H}</size></box></geometry>
        <material>
          <ambient>0.22 0.24 0.28 1</ambient>
          <diffuse>0.28 0.30 0.35 1</diffuse>
        </material>
      </visual>
    </link>"""


def escape_route(n=240):
    out = ""
    period = 2 * math.pi / TGT_W
    for i in range(n):
        t = period * i / n
        x, y = target_at(t)
        nx, ny = target_velocity(t)
        out += f"""
    <link name="r{i}">
      <pose>{x:.3f} {y:.3f} 0.002 0 0 {math.atan2(ny, nx):.4f}</pose>
      <visual name="v">
        <geometry><box><size>0.14 0.030 0.004</size></box></geometry>
        <material><ambient>0.70 0.12 0.10 1</ambient><diffuse>0.85 0.15 0.12 1</diffuse>
          <emissive>0.30 0.04 0.03 1</emissive></material>
      </visual>
    </link>"""
    return out


def beacon(name, x, y, rgb):
    r, g, b = rgb
    return f"""
  <model name="{name}">
    <static>true</static>
    <link name="pad"><pose>{x} {y} 0.01 0 0 0</pose>
      <visual name="v"><geometry><cylinder><radius>0.45</radius><length>0.02</length></cylinder></geometry>
        <material><ambient>0.30 0.30 0.33 1</ambient><diffuse>0.38 0.38 0.42 1</diffuse></material>
      </visual></link>
    <link name="mast"><pose>{x} {y} 0.55 0 0 0</pose>
      <visual name="v"><geometry><cylinder><radius>0.16</radius><length>1.10</length></cylinder></geometry>
        <material><ambient>{r*.6:.2f} {g*.6:.2f} {b*.6:.2f} 1</ambient><diffuse>{r} {g} {b} 1</diffuse></material>
      </visual></link>
    <link name="lamp"><pose>{x} {y} 1.22 0 0 0</pose>
      <visual name="v"><geometry><sphere><radius>0.17</radius></sphere></geometry>
        <material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse>
          <emissive>{r*.7:.2f} {g*.7:.2f} {b*.7:.2f} 1</emissive></material>
      </visual></link>
  </model>"""


def build(radius=1.8, path="bees_sentry.world", sites=((2.2, 1.4), (-2.2, -1.5))):
    half = ARENA / 2
    walls = (_wall("n", 0, half, ARENA, 0.12) + _wall("s", 0, -half, ARENA, 0.12)
             + _wall("e", half, 0, 0.12, ARENA) + _wall("w", -half, 0, 0.12, ARENA))

    route = escape_route()
    sdf = f"""<?xml version="1.0"?>
<sdf version="1.6">
  <world name="bees_sentry">
    <include><uri>model://sun</uri></include>
    <include><uri>model://ground_plane</uri></include>

    <scene>
      <ambient>0.55 0.56 0.60 1</ambient>
      <background>0.14 0.16 0.20 1</background>
      <shadows>true</shadows>
    </scene>

    <!-- open the view already framed on the site -->
    <gui>
      <camera name="user_camera">
        <pose>0 -13.0 13.5 0 0.84 1.5708</pose>
      </camera>
    </gui>

    <model name="site_walls"><static>true</static>{walls}
    </model>

    <!-- the route the target is already running when the swarm launches -->
    <model name="escape_route"><static>true</static>{route}
    </model>

  </world>
</sdf>
"""
    with open(path, "w") as f:
        f.write(sdf)
    return path
