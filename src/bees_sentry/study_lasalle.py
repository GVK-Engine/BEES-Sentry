import numpy as np

N = 12
K = 2.5
R = 1.9
DT = 0.002
T_END = 60.0
IDEAL = 2 * np.pi / N
LAM1 = 4 * np.sin(np.pi / N) ** 2


def rates(phi):
    g = np.diff(np.concatenate([phi, [phi[0] + 2 * np.pi]]))
    ahead = g
    behind = np.roll(g, 1)
    return K * (ahead - behind), g


def run(v_max, seed, t_end=T_END):
    rng = np.random.default_rng(seed)
    phi = np.sort(rng.uniform(0, 2 * np.pi, N))
    hist_V, hist_Vdot, hist_t, worst_alpha = [], [], [], 1.0
    steps = int(t_end / DT)
    for n in range(steps):
        rate, g = rates(phi)
        d = g - IDEAL
        V = 0.5 * d @ d
        if v_max is None:
            alpha = np.ones(N)
        else:
            speed = R * np.abs(rate)
            alpha = np.where(speed > v_max, v_max / np.maximum(speed, 1e-12),
                             1.0)
        worst_alpha = min(worst_alpha, alpha.min())
        phidot = alpha * rate
        gdot = np.roll(phidot, -1) - phidot
        Vdot = d @ gdot
        hist_t.append(n * DT)
        hist_V.append(V)
        hist_Vdot.append(Vdot)
        phi = np.sort((phi + DT * phidot) % (2 * np.pi))
    rate, g = rates(phi)
    d = g - IDEAL
    return (np.array(hist_t), np.array(hist_V), np.array(hist_Vdot),
            np.max(np.abs(d)), worst_alpha)


def settle(t, V, tol):
    bad = np.where(np.sqrt(2 * V) > tol)[0]
    return t[bad[-1]] if len(bad) else 0.0


if __name__ == "__main__":
    print(f"N = {N}, k = {K}, R = {R} m, ideal gap "
          f"{np.degrees(IDEAL):.1f} deg, lambda_1 = {LAM1:.4f}")
    print(f"unsaturated guaranteed rate k*lambda_1 = {K*LAM1:.4f} 1/s\n")

    caps = [None, 0.80, 0.40, 0.20, 0.10]
    for cap in caps:
        finals, Vdots, alphas, settles = [], [], [], []
        for sd in range(40):
            t, V, Vd, final, amin = run(cap, sd)
            finals.append(final)
            Vdots.append(Vd.max())
            alphas.append(amin)
            settles.append(settle(t, V, np.radians(1.0)))
        tag = "none" if cap is None else f"{cap:.2f} m/s"
        print(f"cap {tag:<9} worst final gap error "
              f"{np.degrees(np.max(finals)):8.2e} deg   "
              f"max Vdot over all runs {np.max(Vdots):+.3e}   "
              f"smallest alpha {np.min(alphas):.3f}   "
              f"median settle to 1 deg {np.median(settles):6.2f} s")

    print("\nis the saturated decay slower than the unsaturated bound?")
    print("  (compared only while the error is above the double-precision "
          "floor of 1e-9 rad)")
    for cap in (None, 0.10):
        t, V, _, _, _ = run(cap, 0)
        actual = np.sqrt(2 * V)
        bound = actual[0] * np.exp(-K * LAM1 * t)
        ok = actual > 1e-9
        ratio = (actual[ok] / bound[ok])
        viol = ratio > 1 + 1e-9
        tag = "no cap  " if cap is None else f"{cap:.2f} m/s"
        print(f"  {tag}  worst ratio to the bound {ratio.max():10.2f}x   "
              f"bound exceeded on {100*viol.mean():5.1f}% of those steps")

    print("\nVdot = 0 only at the uniform ring?")
    rng = np.random.default_rng(7)
    worst = -np.inf
    for _ in range(20000):
        d = rng.normal(0, 0.5, N)
        d -= d.mean()
        if np.abs(d).max() < 1e-6:
            continue
        g = IDEAL + d
        rate = K * (g - np.roll(g, 1))
        speed = R * np.abs(rate)
        alpha = np.minimum(1.0, 0.10 / np.maximum(speed, 1e-12))
        phidot = alpha * rate
        Vdot = d @ (np.roll(phidot, -1) - phidot)
        worst = max(worst, Vdot)
    print(f"  worst Vdot over 20000 random non-uniform states: {worst:+.3e}")
