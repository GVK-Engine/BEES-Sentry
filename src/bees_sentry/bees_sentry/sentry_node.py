import csv
import math

import numpy as np

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist

from bees_sentry.mission import Mission, SEARCH, COMMITTED, REFUSED
from bees_sentry.sentry_core import (Sentry, avoid, detour_offset, gaps_of,
                                     escape_first, give_way,
                                     ease_off, no_closer, off_route,
                                     path_follow,
                                     to_unicycle, yield_to, target_at,
                                     target_velocity, decoy_at,
                                     decoy_velocity)

CLEAR_FRACTION = 0.7
WAIT_CLEAR = 20.0


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class SentryNode(Node):
    def __init__(self):
        super().__init__("sentry_node")
        self.declare_parameter("robots", 12)
        self.declare_parameter("active", 8)
        self.declare_parameter("radius", 1.9)
        self.declare_parameter("k_gap", 2.5)
        self.declare_parameter("quality", [0.9, 0.2])
        self.declare_parameter("events", ["65,lose,clear", "78,back,near",
                                          "95,lose,clear", "98,lose,clear",
                                          "112,back,near", "128,back,near"])

        self.n = self.get_parameter("robots").value
        self.active = self.get_parameter("active").value
        self.events = []
        for line in self.get_parameter("events").value:
            t, kind, unit = line.split(",")
            pick = {"near": -1, "clear": -2}.get(unit.strip())
            self.events.append((float(t), kind.strip(),
                                pick if pick is not None else int(unit)))
        self.events.sort()

        self.mission = Mission(self.active, [[0.0, 0.0], [-1.0, 0.0]],
                               list(self.get_parameter("quality").value))
        self.swarm = Sentry(self.n,
                            radius=self.get_parameter("radius").value,
                            k_gap=self.get_parameter("k_gap").value)
        for i in range(self.active, self.n):
            self.swarm.alive[i] = False
        self.announced = False

        self.poses = [[0.0, 0.0] for _ in range(self.n)]
        self.yaws = [0.0] * self.n
        self.seen = [False] * self.n

        self.contact = [[0.0, 0.0], [-1.0, 0.0]]
        self.contact_yaw = [0.0, 0.0]
        self.contact_seen = [False, False]
        self.along = [0.0, 0.0]
        self.asked = 0.0
        self.brake_at = 1.4

        self.log = []
        self.t = 0.0
        self.waited = 0.0
        self.spent = set()
        self.stray = 0.0
        self.nearest, self.nearest_at, self.nearest_who = 9.9, 0.0, -1
        self.closest_pair, self.pair_at = 9.9, 0.0
        self.last_moan = -9.0
        self.detours = 0.0
        self.fleeing = 0.0
        self.last_poses = None
        self.rover_v = np.zeros((self.n, 2))

        self.cmd = []
        for i in range(self.n):
            self.create_subscription(
                Odometry, f"/robot{i}/odom", self.rover_cb(i), 10)
            self.cmd.append(
                self.create_publisher(Twist, f"/robot{i}/cmd_vel", 10))

        self.contact_cmd = []
        for k, name in enumerate(("target", "decoy")):
            self.create_subscription(
                Odometry, f"/{name}/odom", self.contact_cb(k), 10)
            self.contact_cmd.append(
                self.create_publisher(Twist, f"/{name}/cmd_vel", 10))

        self.dt = 0.05
        self.create_timer(self.dt, self.tick)
        self.get_logger().info(
            f"BEES-Sentry up: {self.n} sentries, 2 contacts already moving")

    def rover_cb(self, i):
        def cb(msg):
            p = msg.pose.pose
            self.poses[i] = [p.position.x, p.position.y]
            self.yaws[i] = yaw_of(p.orientation)
            self.seen[i] = True
        return cb

    def contact_cb(self, k):
        def cb(msg):
            p = msg.pose.pose
            self.contact[k] = [p.position.x, p.position.y]
            self.contact_yaw[k] = yaw_of(p.orientation)
            self.contact_seen[k] = True
        return cb

    def drive(self, vel):
        self.asked = float(np.linalg.norm(vel, axis=1).max())
        for i in range(self.n):
            v, w = to_unicycle(vel[i], self.yaws[i])
            msg = Twist()
            msg.linear.x = v
            msg.angular.z = w
            self.cmd[i].publish(msg)

    def drive_contacts(self):
        rovers = np.asarray(self.poses, dtype=float)
        if self.last_poses is None:
            self.last_poses = rovers.copy()
        seen = (rovers - self.last_poses) / self.dt
        self.rover_v = 0.7 * self.rover_v + 0.3 * seen
        self.last_poses = rovers.copy()
        for k, (where, how_fast) in enumerate(
                ((target_at, target_velocity), (decoy_at, decoy_velocity))):
            here = np.asarray(self.contact[k], dtype=float)
            if k == 1 and np.hypot(*(rovers - here).T).min() < self.brake_at:
                self.contact_cmd[k].publish(Twist())
                continue
            pace = np.asarray(how_fast(self.along[k]), dtype=float)
            quick = float(np.hypot(pace[0], pace[1]))
            if quick > 1e-9:
                keeping_up = self.rover_v @ (pace / quick) > 0.5 * quick
                blockers = rovers[~keeping_up]
            else:
                blockers = rovers
            shift = detour_offset(where, how_fast, self.along[k], blockers)
            self.along[k], aim = path_follow(where, how_fast, here,
                                             self.along[k], self.dt, shift)
            if shift:
                self.detours += self.dt
            cmd, running = escape_first(here, rovers,
                                        aim + give_way(here, rovers))
            if running:
                self.fleeing += self.dt
            want = yield_to(np.array([here]), np.array([cmd]),
                            rovers, self.swarm.d_stop)[0]
            v, w = to_unicycle(want, self.contact_yaw[k])
            v = ease_off(v, here, self.contact_yaw[k], rovers)
            msg = Twist()
            msg.linear.x = float(np.clip(v, -0.45, 0.45))
            msg.angular.z = w
            self.contact_cmd[k].publish(msg)

    def tick(self):
        if not (all(self.seen) and all(self.contact_seen)):
            self.waited += self.dt
            if self.waited % 5.0 < self.dt:
                gone = [f"robot{i}" for i, s in enumerate(self.seen) if not s]
                gone += [n for n, s in zip(("target", "decoy"),
                                           self.contact_seen) if not s]
                self.get_logger().warn(
                    f"waiting {self.waited:.0f}s for odometry from "
                    f"{', '.join(gone)} - did they spawn?")
            return

        self.t += self.dt
        self.drive_contacts()
        xy = np.asarray(self.poses, dtype=float)
        contacts = np.asarray(self.contact, dtype=float)

        if self.mission.phase == SEARCH:
            vel = np.zeros((self.n, 2))
            vel[:self.active] = self.mission.step(xy[:self.active], self.dt,
                                                  contacts)
            vel = vel + avoid(np.vstack([xy, contacts]))[:self.n]
            vel = no_closer(xy, vel, self.swarm.d_stop)
            vel = yield_to(xy, vel, contacts, self.swarm.d_give)
            vel[self.active:] = 0.0
            if self.mission.phase == COMMITTED:
                self.get_logger().warn(
                    f"quorum at t={self.t:.0f}s: contact "
                    f"{'TARGET' if self.mission.choice == 0 else 'DECOY'}"
                    f", votes {self.mission.votes()}")
            elif self.mission.phase == REFUSED:
                self.get_logger().warn("no contact reached quorum")
            self.drive(vel)
            self.note(float("nan"))
            return

        if self.mission.phase == REFUSED:
            self.drive(np.zeros((self.n, 2)))
            return

        while self.events and self.t >= self.events[0][0]:
            due, kind, unit = self.events[0]
            if kind == "lose" and unit < 0:
                unit = self.clear_of_route_unit(
                    CLEAR_FRACTION * self.swarm.radius)
                if unit is None and self.t - due < WAIT_CLEAR:
                    break
                if unit is None:
                    unit = self.furthest_from_route()
            self.events.pop(0)
            if kind == "lose":
                if unit is None:
                    self.get_logger().warn("nobody on station to lose")
                    continue
                self.swarm.lose(unit)
                self.get_logger().warn(
                    f"unit {unit} destroyed -> {self.swarm.alive.sum()} on "
                    f"station, ideal gap {self.swarm.ideal():.1f} deg")
            elif kind == "back":
                if unit < 0:
                    unit = self.nearest_spare()
                if unit is None:
                    self.get_logger().warn("no spares left to send")
                    continue
                self.swarm.regain(unit)
                self.get_logger().info(
                    f"spare {unit} called in -> {self.swarm.alive.sum()} on "
                    f"station, ideal gap {self.swarm.ideal():.1f} deg")
            elif kind == "hack":
                self.swarm.hack(unit)
                self.get_logger().error(
                    f"unit {unit} CAPTURED - reporting a bearing 120 deg "
                    f"off. Listening to 2 neighbours, there is nothing to "
                    f"filter")
            else:
                self.swarm.defend(unit)
                self.get_logger().warn(
                    f"W-MSR on, listening {unit} neighbours each side - "
                    f"now the lie can be discarded")

        centre = contacts[self.mission.choice]
        if not self.announced:
            self.get_logger().warn("ring established - monitoring under way")
            self.announced = True
        self.drive(self.swarm.step(xy, self.dt, centre=centre,
                                   others=contacts))
        self.note(self.swarm.widest())

    def hole_in_the_ring(self, centre, xy):
        on = [i for i in range(self.n) if self.swarm.alive[i]]
        if len(on) < 2:
            return centre + np.array([self.swarm.radius, 0.0])
        d = xy[on] - centre
        a = np.sort(np.arctan2(d[:, 1], d[:, 0]) % (2 * np.pi))
        gaps = np.diff(np.r_[a, a[0] + 2 * np.pi])
        k = int(np.argmax(gaps))
        mid = a[k] + gaps[k] / 2.0
        return centre + self.swarm.radius * np.array([np.cos(mid),
                                                      np.sin(mid)])

    def nearest_spare(self):
        xy = np.asarray(self.poses, dtype=float)
        centre = np.asarray(self.contact[self.mission.choice or 0])
        ready = [i for i in range(self.active, self.n)
                 if not self.swarm.alive[i] and i not in self.spent]
        if not ready:
            return None
        hole = self.hole_in_the_ring(centre, xy)
        pick = min(ready, key=lambda i: np.hypot(*(xy[i] - hole)))
        self.spent.add(pick)
        return pick

    def clear_of_route_unit(self, want):
        pick = self.furthest_from_route()
        if pick is None:
            return None
        xy = np.asarray(self.poses, dtype=float)
        return pick if off_route(xy[pick]) >= want else None

    def furthest_from_route(self):
        xy = np.asarray(self.poses, dtype=float)
        live = [i for i in range(self.n) if self.swarm.alive[i]]
        centre = np.asarray(self.contact[self.mission.choice or 0])
        on = [i for i in live
              if abs(float(np.hypot(*(xy[i] - centre))) - self.swarm.radius)
              < 0.6]
        if not on:
            on = live
        if not on:
            return None
        return max(on, key=lambda i: off_route(xy[i]))

    def note(self, gap):
        c = self.contact[self.mission.choice or 0]
        stray = off_route(self.contact[0])
        self.stray = max(self.stray, stray)
        gaps = np.hypot(*(np.asarray(self.poses, dtype=float)
                          - np.asarray(self.contact[0])).T)
        who, shut = int(np.argmin(gaps)), float(gaps.min())
        if shut < self.nearest:
            self.nearest, self.nearest_at, self.nearest_who = shut, self.t, who
        if shut < 0.60 and self.t - self.last_moan > 1.0:
            self.last_moan = self.t
            self.get_logger().error(
                f"t={self.t:.0f}s  robot{who} is {shut:.2f} m from the "
                f"target - chassis meet at 0.37 m")
        P = np.asarray(self.poses, dtype=float)
        live = np.flatnonzero(self.swarm.alive)
        pair = float("nan")
        if len(live) > 1:
            dd = np.linalg.norm(P[live][:, None] - P[live][None], axis=2)
            pair = float(dd[np.triu_indices(len(live), 1)].min())
            if pair < self.closest_pair:
                self.closest_pair, self.pair_at = pair, self.t
        ring = (np.degrees(gaps_of(self.swarm.bearings_of(P[live])))
                if len(live) > 1 else [])
        votes, found = self.mission.votes(), self.mission.found()
        gone = [i for i in range(self.n)
                if not self.swarm.alive[i]
                and (i < self.active or i in self.spent)]
        on_ring = sum(1 for i in gone
                      if abs(float(np.hypot(*(P[i] - np.asarray(c))))
                             - self.swarm.radius) < 0.8)

        row = [round(self.t, 2), len(live), round(gap, 2),
               round(self.swarm.ideal(), 2),
               round(self.swarm.honest_widest(), 2),
               round(self.swarm.honest_ideal(), 2),
               round(pair, 3), round(shut, 3),
               round(c[0], 3), round(c[1], 3), round(stray, 3),
               self.mission.phase,
               -1 if self.mission.choice is None else int(self.mission.choice),
               votes[0], votes[1], found[0], found[1],
               -1 if self.swarm.liar is None else int(self.swarm.liar),
               int(self.swarm.defended), on_ring]
        row += [round(g, 2) for g in ring] + [""] * (self.n - len(ring))
        for i in range(self.n):
            row += [round(P[i, 0], 3), round(P[i, 1], 3),
                    int(self.swarm.alive[i])]
        self.log.append(row)
        if len(self.log) % 40 == 0 and not math.isnan(gap):
            self.get_logger().info(
                f"t={self.t:5.1f}s  widest gap {gap:5.1f} deg"
                f"  (ideal {self.swarm.ideal():.1f})"
                f"  target {stray:.2f} m off its line (worst {self.stray:.2f})"
                f"  fastest command {self.asked:.2f} m/s")

    def save(self, path="gazebo_widest_gap.csv"):
        with open(path, "w", newline="") as f:
            out = csv.writer(f)
            head = ["time_s", "n_alive", "widest_gap_deg", "ideal_gap_deg",
                    "honest_gap_deg", "honest_ideal_deg",
                    "min_pair_m", "min_to_target_m",
                    "target_x", "target_y", "target_off_route_m",
                    "phase", "committed_to",
                    "votes_target", "votes_decoy",
                    "found_target", "found_decoy",
                    "captured_unit", "wmsr_on", "wrecks_on_ring"]
            head += [f"gap_{i}" for i in range(self.n)]
            for i in range(self.n):
                head += [f"x{i}", f"y{i}", f"alive{i}"]
            out.writerow(head)
            out.writerows(self.log)
        self.get_logger().info(
            f"wrote {path} ({len(self.log)} rows)")
        self.get_logger().warn(
            f"SUMMARY  target never more than {self.stray:.2f} m off its "
            f"painted line; closest any rover came to it was "
            f"{self.nearest:.2f} m (robot{self.nearest_who} at "
            f"t={self.nearest_at:.0f}s); two chassis meet at 0.37 m")


def main():
    rclpy.init()
    node = SentryNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
