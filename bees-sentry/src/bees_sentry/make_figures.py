import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

CHASSIS = 0.37
D_STOP = 0.55

INK = "#222222"
ACC = "#1f6fb2"
ALT = "#d98200"
REF = "#c0392b"

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.edgecolor": INK,
    "axes.linewidth": .8,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 200,
})


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    head = rows[0].keys()
    n = sum(1 for k in head if k.startswith("gap_"))

    def col(name):
        out = [r[name] for r in rows]
        return np.array([float(v) if v not in ("", "nan") else np.nan
                         for v in out])

    d = {k: col(k) for k in ("time_s", "n_alive", "widest_gap_deg",
                             "ideal_gap_deg",
                             "honest_gap_deg", "honest_ideal_deg",
                             "min_pair_m",
                             "min_to_target_m", "target_off_route_m",
                             "wrecks_on_ring",
                             "votes_target", "votes_decoy",
                             "found_target", "found_decoy",
                             "captured_unit", "wmsr_on")}
    d["gaps"] = np.vstack([col(f"gap_{i}") for i in range(n)])
    d["phase"] = np.array([r["phase"] for r in rows])
    return d


def tidy(ax, ylabel, xlabel="time (s)"):
    ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.grid(axis="y", alpha=.2, lw=.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save(fig, out):
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def separation(d, out):
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.8, 4.4), sharex=True,
                               gridspec_kw={"height_ratios": [3, 2]})
    t = d["time_s"]

    a.plot(t, d["min_pair_m"], lw=1.2, color=ACC, label="closest pair")
    a.axhline(D_STOP, color=REF, lw=1.0, ls="--",
              label=f"$d_{{stop}}$ = {D_STOP} m")
    a.axhline(CHASSIS, color=REF, lw=1.0, ls=":",
              label=f"contact = {CHASSIS} m")
    a.set_ylim(0, max(2.0, np.nanpercentile(d["min_pair_m"], 99) * 1.15))
    a.set_title("Separation between robots, and between a robot and the asset")
    tidy(a, "robot to robot (m)", xlabel=None)
    a.legend(frameon=False, loc="upper right", ncol=3)

    b.plot(t, d["min_to_target_m"], lw=1.2, color=ALT,
           label="closest robot to the asset")
    b.axhline(CHASSIS, color=REF, lw=1.0, ls=":",
              label=f"contact = {CHASSIS} m")
    b.set_ylim(0, np.nanmax(d["min_to_target_m"]) * 1.25)
    tidy(b, "robot to asset (m)")
    b.legend(frameon=False, loc="upper right", ncol=2)

    save(fig, out)
    return np.nanmin(d["min_pair_m"])


def spacing(d, out):
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    debris = d["wrecks_on_ring"] > 0
    if debris.any():
        ax.fill_between(d["time_s"], 0, 1, where=debris, lw=0,
                        transform=ax.get_xaxis_transform(),
                        color=INK, alpha=.07, label="wreck on the ring")
    for row in d["gaps"]:
        ax.plot(d["time_s"], row, lw=.6, color=ACC, alpha=.45)
    ax.plot([], [], lw=1.0, color=ACC, alpha=.8, label="each angular gap")
    ax.plot(d["time_s"], d["ideal_gap_deg"], lw=1.5, color=REF,
            label="ideal 360/N")
    ax.set_title("Angular gaps converging on the ideal spacing")
    ax.set_ylim(0, None)
    tidy(ax, "gap (deg)")
    ax.legend(frameon=False, loc="upper right", ncol=3,
              bbox_to_anchor=(1.0, 1.02))
    save(fig, out)

    err = np.abs(d["honest_gap_deg"] - d["honest_ideal_deg"])
    run = d["time_s"] > 55
    clear = run & ~debris
    return (100 * (err[clear] < 2).mean() if clear.any() else float("nan"),
            100 * (err[run & debris] < 2).mean() if (run & debris).any()
            else float("nan"))


def recovery(d, out):
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.8, 4.2), sharex=True,
                               gridspec_kw={"height_ratios": [3, 1]})
    t = d["time_s"]
    change = np.flatnonzero(np.diff(d["n_alive"]) != 0) + 1

    a.plot(t, d["widest_gap_deg"], lw=1.2, color=ACC, label="widest gap")
    a.plot(t, d["ideal_gap_deg"], lw=1.4, color=REF, ls="--",
           label="ideal 360/N")
    for k in change:
        a.axvline(t[k], color=INK, lw=.6, alpha=.3)
    a.set_title("The ring re-spaces itself after every change on station")
    tidy(a, "widest gap (deg)", xlabel=None)
    a.legend(frameon=False, loc="upper right")

    b.step(t, d["n_alive"], where="post", lw=1.2, color=INK)
    for k in change:
        b.axvline(t[k], color=INK, lw=.6, alpha=.3)
    b.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
    b.set_ylim(d["n_alive"].min() - .6, d["n_alive"].max() + .6)
    tidy(b, "on station")

    save(fig, out)
    return len(change)


def tracking(d, out):
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    ax.plot(d["time_s"], d["target_off_route_m"], lw=1.1, color=ACC)
    worst = np.nanmax(d["target_off_route_m"])
    ax.axhline(worst, color=REF, lw=.9, ls=":",
               label=f"worst {worst:.2f} m")
    ax.set_title("Distance of the asset from its route")
    ax.set_ylim(0, worst * 1.3)
    tidy(ax, "off route (m)")
    ax.legend(frameon=False, loc="upper left")
    save(fig, out)
    return worst


def counts(ax):
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylim(bottom=0)


def search(d, out):
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    ax.step(d["time_s"], d["found_target"], where="post", lw=1.4, color=ACC,
            label="asset")
    ax.step(d["time_s"], d["found_decoy"], where="post", lw=1.4, color=ALT,
            label="decoy")
    first = np.flatnonzero(d["found_target"] > 0)
    if len(first):
        ax.axvline(d["time_s"][first[0]], color=INK, lw=.7, alpha=.4)
    ax.set_title("Scouts that have taken a reading of each contact")
    tidy(ax, "scouts")
    counts(ax)
    ax.legend(frameon=False, loc="lower right")
    save(fig, out)
    return d["time_s"][first[0]] if len(first) else float("nan")


def quorum(d, out):
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    ax.step(d["time_s"], d["votes_target"], where="post", lw=1.4, color=ACC,
            label="asset")
    ax.step(d["time_s"], d["votes_decoy"], where="post", lw=1.4, color=ALT,
            label="decoy")
    done = np.flatnonzero(d["phase"] == "committed")
    if len(done):
        t0 = d["time_s"][done[0]]
        ax.axvline(t0, color=REF, lw=1.1, ls="--")
        ax.annotate(f"committed, {t0:.0f} s", xy=(t0, .95),
                    xytext=(6, 0), textcoords="offset points",
                    xycoords=("data", "axes fraction"),
                    ha="left", va="top", color=REF, fontsize=8)
    ax.set_title("Support for each contact, up to the commit")
    tidy(ax, "scouts advertising")
    counts(ax)
    ax.legend(frameon=False, loc="center right")
    save(fig, out)
    return d["time_s"][done[0]] if len(done) else float("nan")


def wmsr(d, out):
    err = np.abs(d["widest_gap_deg"] - d["ideal_gap_deg"])
    true = np.abs(d["honest_gap_deg"] - d["honest_ideal_deg"])
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    ax.plot(d["time_s"], err, lw=1.2, color=ACC, label="as reported")
    ax.plot(d["time_s"], true, lw=1.0, color=INK, alpha=.6,
            label="units still doing their job")
    taken = np.flatnonzero(d["captured_unit"] >= 0)
    armed = np.flatnonzero(d["wmsr_on"] > 0)
    spans = []
    if len(taken):
        t0 = d["time_s"][taken[0]]
        t1 = d["time_s"][armed[0]] if len(armed) else d["time_s"][-1]
        ax.axvspan(t0, t1, color=REF, alpha=.08)
        spans = [err[taken[0]:armed[0]] if len(armed) else err[taken[0]:]]
    if len(armed):
        ax.axvline(d["time_s"][armed[0]], color=INK, lw=1.0, ls="--")
        spans.append(err[armed[0]:])
    ax.set_title("Ring error with one captured unit")
    tidy(ax, "|widest - ideal| (deg)")
    ax.legend(frameon=False, loc="upper right")
    save(fig, out)
    return [float(np.nanmean(x)) for x in spans if len(x)]


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "gazebo_widest_gap.csv"
    d = load(src)
    worst_gap = separation(d, "fig_collision.png")
    clear_pc, debris_pc = spacing(d, "fig_spacing.png")
    losses = recovery(d, "fig_recovery.png")
    stray = tracking(d, "fig_tracking.png")
    seen = search(d, "fig_search.png")
    commit = quorum(d, "fig_quorum.png")
    bands = wmsr(d, "fig_wmsr.png") if (d["captured_unit"] >= 0).any() else []
    print(f"read {len(d['time_s'])} rows from {src}")
    print(f"  fig_collision.png  closest any two robots came: {worst_gap:.2f} m"
          f"  (contact at {CHASSIS} m)")
    print(f"  fig_spacing.png    ring within 2 deg of ideal: "
          f"{clear_pc:.0f}% with the ring clear, "
          f"{debris_pc:.0f}% with wreckage on it")
    print(f"  fig_recovery.png   {losses} changes in the number on station")
    print(f"  fig_tracking.png   asset never more than {stray:.2f} m off route")
    print(f"  fig_search.png     first detection at {seen:.0f} s")
    print(f"  fig_quorum.png     committed at {commit:.0f} s")
    if len(bands) == 2:
        print(f"  fig_wmsr.png       mean ring error {bands[0]:.1f} deg while "
              f"captured, {bands[1]:.1f} deg once W-MSR was on")
    elif len(bands) == 1:
        print(f"  fig_wmsr.png       mean ring error {bands[0]:.1f} deg while "
              f"captured - the run ended before W-MSR came on")
    else:
        print("  (no capture in this run, so no W-MSR figure - see the "
              "note in sentry_node.py)")
