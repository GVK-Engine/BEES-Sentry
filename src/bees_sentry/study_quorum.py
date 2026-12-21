import sys
import numpy as np

sys.path.insert(0, ".")
from bees_sentry.mission import Mission, SEARCH

N = 8
SITES = [[2.6, 1.4], [-2.8, -2.0]]
TRUTH = [0.9, 0.2]
DT = 0.05
T_END = 140.0
ARENA = 6.0


def one(seed):
    rng = np.random.default_rng(10_000 + seed)
    m = Mission(N, SITES, TRUTH, arena=ARENA, seed=seed)
    xy = rng.uniform(-ARENA, ARENA, (N, 2))
    trace, overtaken, lead_was = [], False, None
    t_commit, chose = None, None
    for k in range(int(T_END / DT)):
        vel = m.step(xy, DT)
        xy = np.clip(xy + DT * vel, -ARENA, ARENA)
        v = m.votes()
        trace.append((m.t, int((m.vote < 0).sum()), v[0], v[1]))
        if max(v) > 0:
            lead = int(np.argmax(v))
            if lead_was is not None and lead != lead_was and v[lead] > 0:
                overtaken = True
            lead_was = lead
        if m.phase != SEARCH and t_commit is None:
            t_commit = m.t
            chose = m.choice
            break
    return np.array(trace), t_commit, chose, overtaken


if __name__ == "__main__":
    SEEDS = range(60)
    commits, choices, flips, decoy_votes = [], [], 0, 0
    traces = []
    for sd in SEEDS:
        tr, tc, ch, ov = one(sd)
        traces.append(tr)
        if tc is not None:
            commits.append(tc)
            choices.append(ch)
        flips += int(ov)
        decoy_votes += int(tr[:, 3].max() > 0)

    commits = np.array(commits)
    print(f"runs: {len(SEEDS)}   committed: {len(commits)}")
    print(f"committed to the asset : {sum(1 for c in choices if c == 0)}")
    print(f"committed to the decoy : {sum(1 for c in choices if c == 1)}")
    print(f"runs where the decoy ever got a single vote : {decoy_votes}")
    print(f"runs where the leader was ever overtaken    : {flips}")
    print(f"\ncommit time: median {np.median(commits):.1f} s, "
          f"mean {commits.mean():.1f} s, "
          f"range {commits.min():.1f} to {commits.max():.1f} s")

    grid = np.arange(0, 26, 0.5)
    va, vd, nalive = [], [], []
    for g in grid:
        aa = [tr[np.argmin(np.abs(tr[:, 0] - g)), 2] for tr in traces if tr[-1, 0] >= g]
        dd = [tr[np.argmin(np.abs(tr[:, 0] - g)), 3] for tr in traces if tr[-1, 0] >= g]
        va.append(np.mean(aa) if aa else np.nan)
        vd.append(np.mean(dd) if dd else np.nan)
        nalive.append(len(aa))
    print(f"\nat t=10s, {nalive[20]} runs still searching; "
          f"mean votes asset {va[20]:.2f}, decoy {vd[20]:.2f}")
    print(f"peak mean votes for the decoy over the whole sweep: "
          f"{np.nanmax(vd):.3f}")
    np.savez("quorum_runs.npz", grid=grid, va=np.array(va), vd=np.array(vd),
             nalive=np.array(nalive), commits=commits)
    print("\nsaved quorum_runs.npz")
