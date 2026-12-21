import numpy as np

TWO_PI = 2 * np.pi

LOOK, ON_ROUTE, CLEAR_BY = 1.5, 0.40, 0.85

WHEEL_R = 0.05
WHEEL_ACC = 20.0
LIN_ACC = WHEEL_R * WHEEL_ACC


def gaps_of(bearings):
    s = np.sort(bearings)
    return np.diff(np.concatenate([s, [s[0] + TWO_PI]]))


def widest_gap_deg(bearings):
    return np.degrees(gaps_of(bearings).max())


DEADBAND = np.radians(0.0)


def gap_rates(gaps, k_gap, k_side=1, defended=False, deadband=DEADBAND):
    gaps = np.asarray(gaps, dtype=float)
    m = len(gaps)
    ideal = gaps.sum() / m
    off = gaps - ideal
    held = ideal + np.sign(off) * np.maximum(np.abs(off) - deadband, 0.0)

    rate = np.zeros(m)
    for i in range(m):
        if defended and k_side > 1:
            near = range(-k_side + 1, k_side)
            ahead = np.median([held[(i + d) % m] for d in near])
            behind = np.median([held[(i - 1 + d) % m] for d in near])
        else:
            ahead, behind = held[i], held[i - 1]
        rate[i] = k_gap * (ahead - behind)
    return rate


def avoid(xy, d_safe=0.45, reach=0.80, k_push=0.02, push_max=1.6):
    xy = np.asarray(xy, dtype=float)
    out = np.zeros_like(xy)
    for i in range(len(xy)):
        for j in range(len(xy)):
            if i == j:
                continue
            away = xy[i] - xy[j]
            gap = float(np.hypot(away[0], away[1]))
            if 1e-9 < gap < reach:
                p = k_push * (1.0 / max(gap - d_safe, 1e-3) - 1.0 / (reach - d_safe))
                out[i] += min(max(p, 0.0), push_max) * away / gap
    return out


def detour_offset(where, how_fast, s, blockers, out=0.85, on=0.45,
                  look=22.0, n=18):
    if blockers is None or len(blockers) == 0:
        return 0.0
    blockers = np.asarray(blockers, dtype=float)
    us = np.linspace(0.0, look, n)
    worst, lean = 0.0, 0.0
    for u in us:
        p = np.asarray(where(s + u), dtype=float)
        v = np.asarray(how_fast(s + u), dtype=float)
        sp = float(np.hypot(v[0], v[1]))
        if sp < 1e-9:
            continue
        across = np.array([-v[1], v[0]]) / sp
        d = blockers - p
        lat = d @ across
        close = (np.hypot(*d.T) < on) & (np.abs(lat) < on)
        if close.any():
            near = 1.0 - u / look
            if near > worst:
                worst, lean = near, float(np.mean(lat[close]))
    if worst == 0.0:
        return 0.0
    side = -1.0 if lean > 0.02 else 1.0
    return side * out * float(np.clip(worst * 2.0, 0.35, 1.0))


def ease_off(v, here, yaw, others, near=0.85, cone=0.7, floor=0.3):
    if others is None or len(others) == 0 or v <= 0:
        return v
    d = np.asarray(others, dtype=float) - np.asarray(here, dtype=float)
    gap = np.hypot(*d.T)
    look = np.array([np.cos(yaw), np.sin(yaw)])
    ahead = (gap > 1e-9) & (gap < near) & ((d @ look) > np.cos(cone) * gap)
    if not ahead.any():
        return v
    return v * float(np.clip(gap[ahead].min() / near, floor, 1.0))


def escape_first(here, rovers, route, clear=1.25, speed=0.45, wall=7.2,
                 ahead=1.2, ways=24, keep_going=0.9):
    here = np.asarray(here, dtype=float)
    rovers = np.asarray(rovers, dtype=float)
    if not len(rovers):
        return route, False
    gap = np.hypot(*(here - rovers).T)
    if gap.min() >= clear:
        return route, False

    route = np.asarray(route, dtype=float)
    pace = float(np.hypot(route[0], route[1]))
    on = route / pace if pace > 1e-9 else np.zeros(2)

    best, pick = -1e9, None
    for a in np.linspace(0, TWO_PI, ways, endpoint=False):
        step = np.array([np.cos(a), np.sin(a)])
        there = here + ahead * step
        room = float(np.hypot(*(there - rovers).T).min())
        if max(abs(there[0]), abs(there[1])) > wall:
            room -= 10.0
        room += keep_going * float(step @ on)
        if room > best:
            best, pick = room, step
    return speed * pick, True


def give_way(here, others, d_safe=0.50, reach=1.70, k_push=0.05, cap=0.45):
    if others is None or len(others) == 0:
        return np.zeros(2)
    here = np.asarray(here, dtype=float)
    out = avoid(np.vstack([here[None], np.asarray(others, dtype=float)]),
                d_safe=d_safe, reach=reach, k_push=k_push)[0]
    fast = float(np.hypot(out[0], out[1]))
    return out * cap / fast if fast > cap else out


def path_follow(where, how_fast, here, s, dt=0.05, offset=0.0,
                lead=2.0, span=5.0):
    ts = s + np.linspace(-1.0, span, 70)
    pts = np.array([where(t) for t in ts])
    at = float(ts[int(np.argmin(np.hypot(*(pts - here).T)))])
    s = min(max(s + dt, at), at + lead)
    v = np.asarray(how_fast(s), dtype=float)
    sp = float(np.hypot(v[0], v[1]))
    want = np.asarray(where(s), dtype=float)
    if offset and sp > 1e-9:
        want = want + offset * np.array([-v[1], v[0]]) / sp
    return s, v + 0.8 * (want - here)


def no_closer(xy, vel, d_stop=0.55):
    xy = np.asarray(xy, dtype=float)
    vel = np.array(vel, dtype=float)
    for i in range(len(xy)):
        for j in range(i + 1, len(xy)):
            away = xy[i] - xy[j]
            gap = float(np.hypot(away[0], away[1]))
            if not 1e-9 < gap < d_stop:
                continue
            n = away / gap
            shut = float(np.dot(vel[j] - vel[i], n))
            if shut > 0:
                vel[i] += 0.5 * shut * n
                vel[j] -= 0.5 * shut * n
    return vel


def _qp2(u0, A, b):
    if len(A) == 0:
        return u0
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.all(A @ u0 >= b - 1e-12):
        return u0
    best, best_d = None, np.inf
    cand = []
    for k in range(len(A)):
        nn = float(A[k] @ A[k])
        if nn < 1e-18:
            continue
        cand.append(u0 + A[k] * (b[k] - float(A[k] @ u0)) / nn)
    for k in range(len(A)):
        for m in range(k + 1, len(A)):
            M = np.array([A[k], A[m]])
            if abs(float(np.linalg.det(M))) < 1e-12:
                continue
            cand.append(np.linalg.solve(M, np.array([b[k], b[m]])))
    for u in cand:
        if np.all(A @ u >= b - 1e-9):
            d = float((u - u0) @ (u - u0))
            if d < best_d:
                best, best_d = u, d
    return u0 if best is None else best


def cbf_filter(xy, vel, d_stop=0.55, gamma=1.0, reach=None, power=3):
    xy = np.asarray(xy, dtype=float)
    vel = np.asarray(vel, dtype=float)
    out = np.array(vel, dtype=float)
    n = len(xy)
    span = 2.2 * d_stop if reach is None else reach
    for i in range(n):
        A, b = [], []
        for j in range(n):
            if i == j:
                continue
            d = xy[i] - xy[j]
            gap = float(np.hypot(d[0], d[1]))
            if gap > span or gap < 1e-9:
                continue
            h = gap * gap - d_stop * d_stop
            A.append(2.0 * d)
            b.append(-0.5 * gamma * np.sign(h) * abs(h) ** power)
        out[i] = _qp2(vel[i], A, b)
    return out


def yield_to(xy, vel, fixed, d_stop):
    xy = np.asarray(xy, dtype=float)
    vel = np.array(vel, dtype=float)
    for o in np.asarray(fixed, dtype=float):
        away = xy - o
        gap = np.hypot(*away.T)
        for i in np.where((gap > 1e-9) & (gap < d_stop))[0]:
            n = away[i] / gap[i]
            shut = -float(np.dot(vel[i], n))
            if shut > 0:
                vel[i] += shut * n
    return vel


class Sentry:
    def __init__(self, n, radius=1.9, centre=(0.0, 0.0), k_gap=2.5,
                 k_r=0.8, max_speed=0.80, d_safe=0.45, k_push=0.02, k_side=1,
                 push_max=None, safety="sweep", cbf_gamma=1.0):
        self.safety = safety
        self.cbf_gamma = cbf_gamma
        self.n = n
        self.radius = radius
        self.centre = np.asarray(centre, dtype=float)
        self.k_gap = k_gap
        self.k_r = k_r
        self.max_speed = max_speed
        self.d_safe = d_safe
        self.k_push = k_push
        self.push_max = push_max if push_max is not None else 4.0 * max_speed
        self.barrier_at = d_safe + 0.35
        self.contact_at = d_safe + 0.60
        self.alive = np.ones(n, dtype=bool)
        self.joining = np.zeros(n, dtype=bool)
        self.joining_at = 0.5
        self.d_give = 1.10
        self.d_stop = 0.95
        self.pull_in, self.pull_from = 1.5, 0.15
        self.dash = 2.0 * max_speed
        self.keep_out = 1.2
        self.arena = 5.0
        self.measured = np.zeros(n)
        self.have_measured = False
        self.last_centre = None
        self.k_side = k_side
        self.defended = False
        self.liar = None
        self.lie = TWO_PI / 3

    def lose(self, i):
        self.alive[i] = False
        self.joining[i] = False

    def hack(self, i):
        self.liar = i

    def defend(self, k_side=2):
        self.k_side = k_side
        self.defended = True

    def regain(self, i):
        self.alive[i] = True
        self.joining[i] = True

    def bearings_of(self, poses):
        d = np.asarray(poses, dtype=float) - self.centre
        return np.arctan2(d[:, 1], d[:, 0]) % TWO_PI

    def step(self, poses, dt, centre=None, others=None):
        if centre is not None:
            self.centre = np.asarray(centre, dtype=float)
        xy = np.asarray(poses, dtype=float)
        off = xy - self.centre
        r = np.hypot(off[:, 0], off[:, 1])
        theta = np.arctan2(off[:, 1], off[:, 0]) % TWO_PI
        self.measured = theta
        self.have_measured = True

        live = np.where(self.alive)[0]
        vel = np.zeros((self.n, 2))

        drift = np.zeros(2)
        if self.last_centre is not None and dt > 0:
            drift = (self.centre - self.last_centre) / dt
        self.last_centre = self.centre.copy()

        self.joining &= self.alive
        self.joining[np.abs(r - self.radius) < self.joining_at] = False
        joining = self.joining.copy()
        if (self.alive & ~joining).sum() < 3:
            joining[:] = False
        live = np.where(self.alive & ~joining)[0]

        if len(live):
            order = live[np.argsort(theta[live])]
            heard = theta[order].copy()
            if self.liar is not None and self.alive[self.liar]:
                where = int(np.where(order == self.liar)[0][0])
                heard[where] = (heard[where] + self.lie) % TWO_PI
            spin = gap_rates(gaps_of(np.sort(heard)), self.k_gap,
                             self.k_side, self.defended)
            turn = np.zeros(self.n)
            turn[order] = spin
            for i in live:
                tangent = np.array([-np.sin(theta[i]), np.cos(theta[i])])
                radial = np.array([np.cos(theta[i]), np.sin(theta[i])])
                shoved = r[i] > self.radius + self.pull_from
                pull = self.k_r * (self.pull_in if shoved else 1.0)
                vel[i] = (self.radius * turn[i] * tangent
                          + pull * (self.radius - r[i]) * radial
                          + drift)

            for i in np.where(joining)[0]:
                tangent = np.array([-np.sin(theta[i]), np.cos(theta[i])])
                radial = np.array([np.cos(theta[i]), np.sin(theta[i])])
                near = theta[order][int(np.argmin(
                    np.abs(wrap(theta[order] - theta[i]))))]
                side = wrap(theta[i] - near)
                clear = 0.0 if abs(side) > 0.35 else np.sign(side or 1.0)
                head = (self.radius * clear * tangent
                        + self.k_r * (self.radius - r[i]) * radial)
                d = float(np.hypot(head[0], head[1]))
                if d > 1e-9:
                    sp = np.clip(self.dash * abs(r[i] - self.radius) / 1.5,
                                 0.4 * self.max_speed, self.dash)
                    vel[i] = sp * head / d + drift

        cap = np.where(joining, self.dash, self.max_speed)
        speed = np.linalg.norm(vel, axis=1)
        fast = speed > cap
        vel[fast] = cap[fast, None] * vel[fast] / speed[fast, None]

        for i in range(self.n):
            if 1e-9 < r[i] < self.keep_out:
                vel[i] += self._push(r[i], 0.5, self.keep_out) * off[i] / r[i]

        vel += avoid(xy, self.d_safe, self.barrier_at,
                     self.k_push, self.push_max)
        if others is not None and len(others):
            crowd = np.vstack([xy, np.asarray(others, dtype=float)])
            vel += avoid(crowd, self.d_safe, self.contact_at,
                         self.k_push, self.push_max)[:self.n]

        if self.safety == "cbf":
            vel = cbf_filter(xy, vel, self.d_stop, self.cbf_gamma)
        else:
            vel = no_closer(xy, vel, self.d_stop)
        if others is not None and len(others):
            vel = yield_to(xy, vel, others, self.d_give)

        vel[~self.alive] = 0.0

        return vel

    def _push(self, d, floor, reach):
        p = self.k_push * (1.0 / max(d - floor, 1e-3) - 1.0 / (reach - floor))
        return min(max(p, 0.0), self.push_max)

    def widest(self):
        if not self.have_measured:
            return float("nan")
        return widest_gap_deg(self.measured[self.alive])

    def honest(self):
        keep = self.alive.copy()
        if self.liar is not None:
            keep[self.liar] = False
        return keep

    def honest_widest(self):
        if not self.have_measured:
            return float("nan")
        return widest_gap_deg(self.measured[self.honest()])

    def honest_ideal(self):
        return 360.0 / max(self.honest().sum(), 1)

    def ideal(self):
        return 360.0 / max(self.alive.sum(), 1)


def wrap(a):
    return (a + np.pi) % TWO_PI - np.pi


def to_unicycle(vel_xy, yaw, k_ang=2.0, max_turn=1.5):
    speed = float(np.hypot(vel_xy[0], vel_xy[1]))
    if speed < 1e-6:
        return 0.0, 0.0
    err = wrap(np.arctan2(vel_xy[1], vel_xy[0]) - yaw)
    v = speed * np.cos(err)
    w = float(np.clip(k_ang * err, -max_turn, max_turn))
    return float(v), w


TGT_A, TGT_B, TGT_W = 4.4, 2.2, 0.035
DEC_X, DEC_Y, DEC_R, DEC_W = 0.0, 4.6, 1.0, 0.045


def target_at(t):
    a = TGT_W * t
    return np.array([TGT_A * np.sin(a), TGT_B * np.sin(2 * a)])


def target_velocity(t):
    a = TGT_W * t
    return np.array([TGT_A * TGT_W * np.cos(a),
                     2 * TGT_B * TGT_W * np.cos(2 * a)])


ROUTE = np.array([target_at(s) for s in
                  np.linspace(0, TWO_PI / TGT_W, 2000)])


def off_route(p):
    return float(np.hypot(*(ROUTE - np.asarray(p, dtype=float)).T).min())


def decoy_at(t):
    a = DEC_W * t
    return np.array([DEC_X + DEC_R * np.cos(a), DEC_Y + DEC_R * np.sin(a)])


def decoy_velocity(t):
    a = DEC_W * t
    return np.array([-DEC_R * DEC_W * np.sin(a), DEC_R * DEC_W * np.cos(a)])
