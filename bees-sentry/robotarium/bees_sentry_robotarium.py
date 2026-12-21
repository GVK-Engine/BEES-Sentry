import numpy as np

import rps.robotarium as robotarium
from rps.utilities.transformations import create_si_to_uni_dynamics
from rps.utilities.barrier_certificates import \
    create_uni_barrier_certificate_with_boundary

TWO_PI = 2 * np.pi
DT = 0.033

ACTIVE, SPARES = 8, 2
NGAP = ACTIVE + SPARES
TARGET, DECOY = ACTIVE + SPARES, ACTIVE + SPARES + 1
N = DECOY + 1

RING = 0.38
SPEED = 0.10
CONTACT_SPEED = 0.05
K_GAP, K_R = 1.2, 0.9

SENSE = 0.35
SPREAD = 0.65
RECRUIT = 1.1
WORTH = (0.85, 0.25)
LOOKS, QUORUM = 8, 4
WORTH_IT = 0.50
LOOK_AROUND = 25.0

A, B, W = 0.70, 0.45, 0.10
DEC_X, DEC_Y, DEC_R = -1.34, 0.80, 0.13

EVENTS = [(40.0, "lose", 2), (65.0, "back", 8)]

PARK = np.array([[1.45, -0.88], [-1.45, -0.88]])
RUNTIME = 240.0


def gaps_of(b):
    s = np.sort(b)
    return np.diff(np.concatenate([s, [s[0] + TWO_PI]]))


def gap_rates(g, k):
    return k * np.array([g[i] - g[i - 1] for i in range(len(g))])


def eight(u):
    return np.array([A * np.sin(W * u), B * np.sin(2 * W * u)])


ROUTE = None


def off_route(q):
    return float(np.min(np.hypot(ROUTE[:, 0] - q[0], ROUTE[:, 1] - q[1])))


def circuit(u):
    return np.array([DEC_X + DEC_R * np.cos(W * u),
                     DEC_Y + DEC_R * np.sin(W * u)])


def follow(path, here, s, speed=CONTACT_SPEED, ahead=0.18):
    win = (np.arange(0.0, TWO_PI / W, 0.4)
           if np.hypot(*(path(s) - here)) > 0.5
           else s + np.arange(-6.0, 6.01, 0.25))
    pts = np.array([path(w) for w in win])
    s = float(win[int(np.argmin(np.hypot(pts[:, 0] - here[0],
                                         pts[:, 1] - here[1])))])
    rate = np.hypot(*(path(s + 0.5) - path(s - 0.5)))
    if rate < 1e-9:
        return s, np.zeros(2)
    s += speed * DT / rate
    step = path(s + ahead / rate) - here
    far = np.hypot(*step)
    return s, (speed * step / far if far > 1e-9 else np.zeros(2))


def main():
    global ROUTE
    ROUTE = np.array([eight(u) for u in np.linspace(0, TWO_PI / W, 1200)])
    rng = np.random.default_rng(1)

    r = robotarium.Robotarium(number_of_robots=N, show_figure=True,
                              sim_in_real_time=False)
    si_to_uni = create_si_to_uni_dynamics(linear_velocity_gain=1.0,
                                          angular_velocity_limit=2.0)
    barrier = create_uni_barrier_certificate_with_boundary(
        safety_radius=0.15, velocity_magnitude_limit=0.15)

    ax = getattr(r, "_axes_handle", None)
    ring_line = status = gone = trail = None
    halo, breadcrumbs = [], []
    if ax is not None:
        loop = np.array([eight(u) for u in np.linspace(0, TWO_PI / W, 400)])
        ax.plot(loop[:, 0], loop[:, 1], "-", color="#e53935", lw=4.0,
                alpha=.95, zorder=2)
        ring_line, = ax.plot([], [], ":", color="#1565c0", lw=3.0, zorder=4)
        gone = ax.scatter([], [], s=230, marker="x", color="#111", lw=3,
                          zorder=9)
        trail, = ax.plot([], [], "-", color="#e53935", lw=4.0, alpha=.6,
                         zorder=3)
        status = ax.text(0, 0.86, "", ha="center", fontsize=13,
                         fontweight="bold", color="#111", zorder=10,
                         bbox=dict(fc="white", ec="none", alpha=.85,
                                   pad=3))
        halo = []
        for i in range(N):
            col = ("#e53935" if i == TARGET else "#1e88e5" if i == DECOY
                   else "#111111" if i >= ACTIVE else "#fb8c00")
            big = i in (TARGET, DECOY)
            h, = ax.plot([], [], "o", ms=56 if i == TARGET else
                         (44 if big else 34), color=col, alpha=1.0,
                         mec="white", mew=3 if i == TARGET else 2, zorder=5)
            halo.append(h)
        for name, col in (("sentry", "#fb8c00"), ("reserve", "#111111"),
                          ("TARGET", "#e53935"), ("decoy", "#1e88e5")):
            ax.plot([], [], "o", ms=9, color=col, label=name)
        ax.legend(loc="lower right", fontsize=11, framealpha=.9, ncol=4)

    alive = np.ones(N, dtype=bool)
    alive[ACTIVE:] = False
    heading = rng.uniform(0, TWO_PI, N)
    looks, total = np.zeros((N, 2)), np.zeros((N, 2))
    committed, chosen, t_commit = False, None, None
    su = sd = 0.0
    todo, votes = list(EVENTS), [0, 0]
    gaps, closest, log = [], 9.9, []

    for k in range(int(RUNTIME / DT)):
        t = k * DT
        x = r.get_poses()
        p = x[:2].T
        dxi = np.zeros((2, N))

        pace = CONTACT_SPEED if committed else 0.6 * CONTACT_SPEED
        su, dxi[:, TARGET] = follow(eight, p[TARGET], su, pace)
        sd, dxi[:, DECOY] = follow(circuit, p[DECOY], sd, pace)
        contacts = (p[TARGET], p[DECOY])

        if not committed:
            danced, best, vigour = None, -9.0, 0.0
            for i in range(ACTIVE):
                for s in (0, 1):
                    if looks[i, s] >= LOOKS and total[i, s] / looks[i, s] > best:
                        best = total[i, s] / looks[i, s]
                        danced, vigour = contacts[s], float(np.clip(best, 0, 1))

            for i in range(ACTIVE):
                for s, c in enumerate(contacts):
                    if np.hypot(*(p[i] - c)) < SENSE:
                        looks[i, s] += 1
                        total[i, s] += WORTH[s] + rng.normal(0, 0.25)
                if rng.random() < 0.02:
                    heading[i] += rng.normal(0, 1.0)
                step = SPEED * np.array([np.cos(heading[i]),
                                         np.sin(heading[i])])
                for j in range(ACTIVE):
                    if j != i:
                        away = p[i] - p[j]
                        d = np.hypot(*away)
                        if 1e-9 < d < SPREAD:
                            step += 0.8 * SPEED * (1 - d / SPREAD) * away / d
                if danced is not None and looks[i].max() < LOOKS:
                    toward = danced - p[i]
                    d = np.hypot(*toward)
                    if d > 1e-9:
                        step += RECRUIT * vigour * SPEED * toward / d
                fast = np.hypot(*step)
                dxi[:, i] = step * SPEED / fast if fast > SPEED else step
                if abs(p[i, 0]) > 1.3:
                    heading[i] = np.pi - heading[i]
                if abs(p[i, 1]) > 0.75:
                    heading[i] = -heading[i]

            seen = looks >= LOOKS
            mean = np.divide(total, np.maximum(looks, 1))
            votes = [0, 0]
            for i in range(ACTIVE):
                if seen[i].any():
                    votes[int(np.argmax(np.where(seen[i], mean[i], -9)))] += 1
            front = int(np.argmax(votes))
            backing = [mean[i, front] for i in range(ACTIVE)
                       if looks[i, front] >= LOOKS]
            if (max(votes) >= QUORUM and t > LOOK_AROUND
                    and backing and np.mean(backing) > WORTH_IT):
                committed, chosen, t_commit = True, front, t
                print(f"t={t:6.1f}s  QUORUM: {votes[front]} of {ACTIVE} back "
                      f"the {'TARGET' if front == 0 else 'DECOY'}"
                      f"  (votes {votes})", flush=True)
        else:
            while todo and t - t_commit >= todo[0][0]:
                _, kind, u = todo.pop(0)
                alive[u] = (kind == "back")
                word = "lost" if kind == "lose" else "called in"
                print(f"t={t:6.1f}s  unit {u} {word} -> {alive.sum()} on "
                      f"station, ideal gap {360 / alive.sum():.1f} deg",
                      flush=True)

            centre = contacts[chosen]
            off = p - centre
            rad = np.hypot(*off.T)
            th = np.arctan2(off[:, 1], off[:, 0]) % TWO_PI

            live = np.where(alive)[0]
            order = live[np.argsort(th[live])]
            turn = np.zeros(N)
            turn[order] = gap_rates(gaps_of(th[order]), K_GAP)
            for i in live:
                tang = np.array([-np.sin(th[i]), np.cos(th[i])])
                radial = np.array([np.cos(th[i]), np.sin(th[i])])
                v = RING * turn[i] * tang + K_R * (RING - rad[i]) * radial
                fast = np.hypot(*v)
                dxi[:, i] = v * SPEED / fast if fast > SPEED else v

            gaps.append(np.degrees(gaps_of(th[live]).max()))

        for j, u in enumerate(range(ACTIVE, ACTIVE + SPARES)):
            if not alive[u]:
                away = PARK[j] - p[u]
                far = np.hypot(*away)
                dxi[:, u] = (SPEED * away / far if far > 0.05
                             else np.zeros(2))

        d = np.hypot(p[:, 0, None] - p[None, :, 0],
                     p[:, 1, None] - p[None, :, 1])
        closest = min(closest, float(d[d > 1e-9].min()))

        live = np.where(alive)[0]
        ring_gaps = []
        if committed and len(live) > 1:
            off = p[live] - contacts[chosen]
            ring_gaps = list(np.degrees(
                gaps_of(np.arctan2(off[:, 1], off[:, 0]) % TWO_PI)))
        pair = np.copy(d); np.fill_diagonal(pair, 9.9)
        row = [t, len(live),
               max(ring_gaps) if ring_gaps else 0.0,
               360 / len(live) if len(live) else 0.0,
               float(pair.min()), float(pair[TARGET].min()),
               p[TARGET, 0], p[TARGET, 1], off_route(p[TARGET]),
               1.0 if committed else 0.0,
               -1.0 if chosen is None else float(chosen),
               float(votes[0]), float(votes[1]),
               float((looks[:ACTIVE, 0] > 0).sum()),
               float((looks[:ACTIVE, 1] > 0).sum())]
        ring_gaps = (list(ring_gaps) + [0.0] * NGAP)[:NGAP]
        row += [float(g) for g in ring_gaps]
        row += [float(v) for v in p.reshape(-1)]
        log.append(row)

        if ax is not None and k % 8 == 0:
            for i in range(N):
                halo[i].set_data([p[i, 0]], [p[i, 1]])
            breadcrumbs.append(p[TARGET].copy())
            if len(breadcrumbs) > 160:
                breadcrumbs.pop(0)
            bc = np.array(breadcrumbs)
            trail.set_data(bc[:, 0], bc[:, 1])
            if committed and gaps:
                c = contacts[chosen]
                a = np.linspace(0, TWO_PI, 80)
                ring_line.set_data(c[0] + RING * np.cos(a),
                                   c[1] + RING * np.sin(a))
                lost = [i for i in range(ACTIVE) if not alive[i]]
                gone.set_offsets(p[lost] if lost else np.empty((0, 2)))
                status.set_text(
                    f"t={t:5.1f}s   ring on the "
                    f"{'TARGET' if chosen == 0 else 'DECOY'}   "
                    f"{int(alive.sum())} on station   widest gap "
                    f"{gaps[-1]:.0f}° (ideal "
                    f"{360 / max(int(alive.sum()), 1):.0f}°)")
            else:
                status.set_text(f"t={t:5.1f}s   searching - no map, no "
                                f"positions given   votes {votes}")

        r.set_velocities(np.arange(N), barrier(si_to_uni(dxi, x), x))
        r.step()

    if not committed:
        print("\nREFUSED: no contact was backed by a quorum and judged "
              f"worth guarding within {RUNTIME:.0f}s. That is the second "
              "half of experiment 3 - agreeing on a bad contact is not "
              "success.")
    else:
        g = np.array(gaps)
        print(f"\ncommitted at t={t_commit:.1f}s to the "
              f"{'TARGET' if chosen == 0 else 'DECOY'}")
        print(f"widest gap once holding: mean {g[-600:].mean():.1f} deg "
              f"against an ideal {log[-1][3]:.1f}")
    head = ["time_s", "n_alive", "widest_gap_deg", "ideal_gap_deg",
            "min_pair_m", "min_to_target_m",
            "target_x", "target_y", "target_off_route_m",
            "committed", "committed_to",
            "votes_target", "votes_decoy", "found_target", "found_decoy"]
    head += [f"gap_{i}" for i in range(NGAP)]
    for i in range(N):
        head += [f"x{i}", f"y{i}"]
    np.savetxt("robotarium_gap.csv", np.array(log), delimiter=",",
               header=",".join(head), comments="", fmt="%.4f")
    print(f"wrote robotarium_gap.csv - {len(log)} rows x {len(head)} columns")
    print(f"closest any two robots came: {closest:.3f} m")
    r.debug()


if __name__ == "__main__":
    main()
