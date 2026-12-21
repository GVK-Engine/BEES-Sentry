import sys, types, math

said = []
import numpy as np

def install():
    rclpy = types.ModuleType("rclpy"); node_mod = types.ModuleType("rclpy.node")

    class Param:
        def __init__(self, v): self.value = v

    class Logger:
        def info(self, m): said.append(("info", m))
        def warn(self, m): said.append(("warn", m))
        def error(self, m): said.append(("error", m))

    class Node:
        def __init__(self, name): self._p = {}; self.timers = []; self.subs = []
        def declare_parameter(self, k, v): self._p[k] = Param(v)
        def get_parameter(self, k): return self._p[k]
        def get_logger(self): return Logger()
        def create_subscription(self, t, topic, cb, q): self.subs.append((topic, cb)); return object()
        def create_publisher(self, t, topic, q): return Pub(topic)
        def create_timer(self, dt, cb): self.timers.append(cb)
        def destroy_node(self): pass

    class Pub:
        sent = []
        def __init__(self, topic): self.topic = topic
        def publish(self, msg): Pub.sent.append((self.topic, msg.linear.x, msg.angular.z))

    node_mod.Node = Node
    rclpy.node = node_mod
    rclpy.init = lambda *a, **k: None
    rclpy.shutdown = lambda *a, **k: None
    rclpy.spin = lambda n: None
    sys.modules["rclpy"] = rclpy; sys.modules["rclpy.node"] = node_mod

    nav = types.ModuleType("nav_msgs"); navm = types.ModuleType("nav_msgs.msg")
    class Odometry: pass
    navm.Odometry = Odometry; nav.msg = navm
    sys.modules["nav_msgs"] = nav; sys.modules["nav_msgs.msg"] = navm

    geo = types.ModuleType("geometry_msgs"); geom = types.ModuleType("geometry_msgs.msg")
    class V:
        def __init__(self): self.x = self.y = self.z = 0.0
    class Twist:
        def __init__(self): self.linear = V(); self.angular = V()
    geom.Twist = Twist; geo.msg = geom
    sys.modules["geometry_msgs"] = geo; sys.modules["geometry_msgs.msg"] = geom

    bs = types.ModuleType("bees_sentry"); bs.__path__ = []
    sys.modules["bees_sentry"] = bs
    import sentry_core
    sys.modules["bees_sentry.sentry_core"] = sentry_core
    import mission
    sys.modules["bees_sentry.mission"] = mission
    return Pub


def fake_odom(x, y, yaw):
    class Q: pass
    class P: pass
    class PP: pass
    class M: pass
    q = Q(); q.w = math.cos(yaw/2); q.x = 0.0; q.y = 0.0; q.z = math.sin(yaw/2)
    pos = P(); pos.x = x; pos.y = y; pos.z = 0.0
    pp = PP(); pp.position = pos; pp.orientation = q
    outer = type("O", (), {})(); outer.pose = pp
    m = M(); m.pose = outer
    return m
