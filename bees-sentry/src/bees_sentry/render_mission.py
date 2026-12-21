import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Circle, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, "bees_sentry")
sys.path.insert(0, os.path.abspath(CORE))
from sentry_core import decoy_at, target_at, TGT_W

LOG = os.path.join(HERE, "gazebo.csv")
OUT = os.path.join(HERE, "BEES_Sentry_Mission.mp4")

N = 12
STEP = 2
FPS = 30
RING = 1.9
BODY = 0.30
LIM = 6.9

INK = "#15130f"
DECOY = "#7fa6c9"
PAPER = "#f3efe7"
MUTED = "#6b665e"
FAINT = "#cfc8bb"
BLUE = "#2f5d8a"
RED = "#b2432c"
GREEN = "#4a7c4e"
GREY = "#8a8279"
DARK = "#2a2723"


def load():
    rows = list(csv.DictReader(open(LOG)))
    g = {}
    for k in ("time_s", "n_alive", "widest_gap_deg", "ideal_gap_deg",
              "min_pair_m", "min_to_target_m", "target_x", "target_y",
              "target_off_route_m", "votes_target", "votes_decoy"):
        g[k] = np.array([float(r[k]) for r in rows])
    g["phase"] = [r["phase"] for r in rows]
    g["x"] = np.array([[float(r[f"x{i}"]) for i in range(N)] for r in rows])
    g["y"] = np.array([[float(r[f"y{i}"]) for i in range(N)] for r in rows])
    g["on"] = np.array([[float(r[f"alive{i}"]) for i in range(N)]
                        for r in rows])
    return g


def headings(x, y):
    h = np.zeros_like(x)
    vx = np.gradient(x, axis=0)
    vy = np.gradient(y, axis=0)
    for i in range(x.shape[1]):
        a = np.arctan2(vy[:, i], vx[:, i])
        slow = np.hypot(vx[:, i], vy[:, i]) < 1e-4
        last = 0.0
        for k in range(len(a)):
            if slow[k]:
                a[k] = last
            else:
                last = a[k]
        h[:, i] = np.unwrap(a)
    w = 9
    k = np.ones(w) / w
    for i in range(x.shape[1]):
        h[:, i] = np.convolve(h[:, i], k, mode="same")
    return h


def body_shape(cx, cy, th, scale=1.0):
    s = BODY * scale
    pts = np.array([[-0.85, -0.62], [0.50, -0.62], [0.88, -0.30],
                    [0.88, 0.30], [0.50, 0.62], [-0.85, 0.62]]) * s
    c, sn = np.cos(th), np.sin(th)
    r = np.array([[c, -sn], [sn, c]])
    return (pts @ r.T) + np.array([cx, cy])


def wheel_shape(cx, cy, th, side, scale=1.0):
    s = BODY * scale
    pts = np.array([[-0.62, 0.58], [0.42, 0.58], [0.42, 0.98],
                    [-0.62, 0.98]]) * s
    pts[:, 1] *= side
    c, sn = np.cos(th), np.sin(th)
    r = np.array([[c, -sn], [sn, c]])
    return (pts @ r.T) + np.array([cx, cy])


def nose_shape(cx, cy, th, scale=1.0):
    s = BODY * scale
    pts = np.array([[0.30, -0.22], [0.78, -0.16], [0.78, 0.16],
                    [0.30, 0.22]]) * s
    c, sn = np.cos(th), np.sin(th)
    r = np.array([[c, -sn], [sn, c]])
    return (pts @ r.T) + np.array([cx, cy])


def cross_shape(cx, cy, scale=1.0):
    s = BODY * scale * 0.95
    a = np.array([[-1, -0.26], [-0.26, -0.26], [-0.26, -1], [0.26, -1],
                  [0.26, -0.26], [1, -0.26], [1, 0.26], [0.26, 0.26],
                  [0.26, 1], [-0.26, 1], [-0.26, 0.26], [-1, 0.26]]) * s
    c, sn = np.cos(np.pi / 4), np.sin(np.pi / 4)
    r = np.array([[c, -sn], [sn, c]])
    return (a @ r.T) + np.array([cx, cy])


def route_curve():
    tt = np.linspace(0.0, 2 * np.pi / TGT_W, 1400)
    p = np.array([target_at(v) for v in tt])
    return p[:, 0], p[:, 1]


def decoy_track():
    tt = np.linspace(0.0, 600.0, 1400)
    p = np.array([decoy_at(v) for v in tt])
    return p[:, 0], p[:, 1]


def build():
    g = load()
    t = g["time_s"]
    x, y, on = g["x"], g["y"], g["on"]
    th = headings(x, y)
    started_on = on[0] > 0.5
    frames = range(0, len(t), STEP)

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    fig.patch.set_facecolor(PAPER)
    ax = fig.add_axes([0.255, 0.035, 0.49, 0.93])
    ax.set_facecolor(PAPER)
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_color(FAINT)
        sp.set_linewidth(1.0)
    ax.set_xticks([])
    ax.set_yticks([])

    rx, ry = route_curve()
    ax.plot(rx, ry, color=RED, lw=2.4, alpha=0.5, zorder=1)
    dx, dy = decoy_track()
    ax.plot(dx, dy, color=DECOY, lw=1.0, ls=(0, (4, 4)), alpha=0.35, zorder=1)

    ring = Circle((0, 0), RING, fill=False, color=MUTED, lw=1.0,
                  ls=(0, (3, 4)), alpha=0.55, zorder=2)
    ax.add_patch(ring)

    tgt = Circle((0, 0), 0.22, color=RED, zorder=8)
    ax.add_patch(tgt)
    tgt_h = Circle((0, 0), 0.40, fill=False, color=RED, lw=1.4, alpha=0.5,
                   zorder=8)
    ax.add_patch(tgt_h)
    dec = Circle((0, 0), 0.19, color=DECOY, alpha=0.95, zorder=7)
    ax.add_patch(dec)
    dec_lbl = ax.text(0, 0, "", color=DECOY, fontsize=10, ha="center",
                      va="bottom", zorder=7)

    spokes = [ax.plot([], [], color=BLUE, lw=0.7, alpha=0.22, zorder=3)[0]
              for _ in range(N)]
    bodies, wl, wr, noses, marks = [], [], [], [], []
    for _ in range(N):
        a = Polygon(np.zeros((4, 2)), closed=True, fc=DARK, ec="none",
                    zorder=6)
        c = Polygon(np.zeros((4, 2)), closed=True, fc=DARK, ec="none",
                    zorder=6)
        ax.add_patch(a)
        ax.add_patch(c)
        wl.append(a)
        wr.append(c)
        b = Polygon(np.zeros((6, 2)), closed=True, fc=BLUE, ec=DARK,
                    lw=1.1, zorder=7)
        ax.add_patch(b)
        bodies.append(b)
        nz = Polygon(np.zeros((4, 2)), closed=True, fc=PAPER, ec="none",
                     alpha=0.75, zorder=8)
        ax.add_patch(nz)
        noses.append(nz)
        m = Polygon(np.zeros((12, 2)), closed=True, fc=DARK, ec="none",
                    zorder=5, alpha=0.0)
        ax.add_patch(m)
        marks.append(m)

    def panel(px, title):
        fig.text(px, 0.945, title, color=INK, fontsize=15, weight="bold",
                 family="DejaVu Sans")

    panel(0.035, "BEES-Sentry")
    fig.text(0.035, 0.915, "Persistent coverage of a moving asset",
             color=MUTED, fontsize=11.5)
    fig.text(0.035, 0.885, "Replayed from the logged Gazebo mission",
             color=MUTED, fontsize=10)

    key = [
        (BLUE, "active unit"),
        (GREEN, "reserve joining"),
        (GREY, "reserve parked"),
        (DARK, "destroyed, left where it fell"),
        (RED, "asset and its painted route"),
        (DECOY, "decoy"),
    ]
    key_txt = []
    for i, (col, lab) in enumerate(key):
        yy = 0.80 - 0.038 * i
        fig.patches.append(plt.Rectangle((0.037, yy - 0.004), 0.016, 0.016,
                                         transform=fig.transFigure, fc=col,
                                         ec="none"))
        key_txt.append(fig.text(0.060, yy, lab, color=INK, fontsize=10.5,
                                va="bottom"))

    fig.text(0.035, 0.515, "The behaviour", color=INK, fontsize=12,
             weight="bold")
    story = ("Twelve ground robots start bunched on one edge\n"
             "knowing nothing. Scouts sweep the floor and read\n"
             "both contacts. A quorum forms on the asset and\n"
             "the ring closes on it, holding station while the\n"
             "asset drives its route. Three robots are destroyed\n"
             "and stay where they fall. The survivors spread to\n"
             "close each hole with nothing communicated, and a\n"
             "reserve drives in to take the empty bearing.")
    fig.text(0.035, 0.235, story, color=MUTED, fontsize=10.2, va="bottom",
             linespacing=1.75)

    fig.text(0.035, 0.145, "No robot is assigned a bearing.", color=INK,
             fontsize=11, weight="bold")
    fig.text(0.035, 0.112, "Nothing is reassigned when one is lost.",
             color=INK, fontsize=11, weight="bold")

    rp = 0.775
    fig.text(rp, 0.945, "Live from the log", color=INK, fontsize=15,
             weight="bold")
    clock = fig.text(rp, 0.885, "", color=INK, fontsize=30, weight="bold",
                     family="DejaVu Sans Mono")
    phase_t = fig.text(rp, 0.845, "", color=MUTED, fontsize=12)

    rows_spec = [
        ("on station", "n"),
        ("widest gap", "gap"),
        ("ideal 360/N", "ideal"),
        ("coverage error", "err"),
        ("closest pair", "pair"),
        ("asset off route", "off"),
        ("votes, asset", "va"),
        ("votes, decoy", "vd"),
    ]
    labels, values = {}, {}
    for i, (lab, k) in enumerate(rows_spec):
        yy = 0.755 - 0.052 * i
        labels[k] = fig.text(rp, yy, lab, color=MUTED, fontsize=10.5)
        values[k] = fig.text(rp, yy - 0.026, "", color=INK, fontsize=16,
                             weight="bold", family="DejaVu Sans Mono")

    event = fig.text(rp, 0.255, "", color=RED, fontsize=14, weight="bold",
                     va="top", linespacing=1.6)
    fig.text(rp, 0.105, "Every number on this panel is read\n"
                        "straight from the mission log, not\n"
                        "recomputed for the video.",
             color=MUTED, fontsize=9.5, va="bottom", linespacing=1.7)

    deaths = {}
    joins = {}
    for i in range(N):
        a = on[:, i] > 0.5
        ch = np.where(np.diff(a.astype(int)) != 0)[0]
        for c in ch:
            if a[c] and not a[c + 1]:
                deaths[i] = t[c + 1]
            elif not a[c] and a[c + 1]:
                joins[i] = t[c + 1]

    commit_t = None
    for k in range(len(t)):
        if g["phase"][k] != "search":
            commit_t = t[k]
            break

    banners = []
    if commit_t is not None:
        banners.append((commit_t, "QUORUM REACHED\ncommitted to the asset",
                        GREEN))
    for i, tt in sorted(deaths.items(), key=lambda z: z[1]):
        banners.append((tt, "UNIT DESTROYED\nwreck stays on the field", RED))
    for i, tt in sorted(joins.items(), key=lambda z: z[1]):
        banners.append((tt, "RESERVE ON STATION\nno bearing reassigned",
                        GREEN))

    preview = os.environ.get("PREVIEW")
    if preview:
        want = [float(v) for v in preview.split(",")]
        frames = [int(np.argmin(np.abs(t - v))) for v in want]

    writer = FFMpegWriter(fps=FPS, bitrate=9000,
                          metadata={"title": "BEES-Sentry mission replay"},
                          extra_args=["-pix_fmt", "yuv420p", "-preset",
                                      "medium"])

    with writer.saving(fig, OUT, dpi=100):
        for k in frames:
            now = t[k]
            tx, ty = g["target_x"][k], g["target_y"][k]
            tgt.center = (tx, ty)
            tgt_h.center = (tx, ty)
            ring.center = (tx, ty)
            dpos = decoy_at(now)
            dec.center = (dpos[0], dpos[1])
            dec_lbl.set_position((dpos[0], dpos[1] + 0.3))
            dec_lbl.set_text("decoy")

            for i in range(N):
                live = on[k, i] > 0.5
                dead = started_on[i] and not live
                if dead:
                    bodies[i].set_xy(np.zeros((6, 2)))
                    wl[i].set_xy(np.zeros((4, 2)))
                    wr[i].set_xy(np.zeros((4, 2)))
                    noses[i].set_xy(np.zeros((4, 2)))
                    marks[i].set_xy(cross_shape(x[k, i], y[k, i]))
                    marks[i].set_alpha(0.9)
                    marks[i].set_facecolor(DARK)
                    spokes[i].set_data([], [])
                    continue
                marks[i].set_alpha(0.0)
                if live:
                    col = GREEN if (i in joins and now - joins[i] < 12.0) \
                        else BLUE
                else:
                    col = GREY
                sc = 1.0 if live else 0.88
                bodies[i].set_xy(body_shape(x[k, i], y[k, i], th[k, i], sc))
                bodies[i].set_facecolor(col)
                bodies[i].set_alpha(1.0 if live else 0.45)
                wl[i].set_xy(wheel_shape(x[k, i], y[k, i], th[k, i], 1, sc))
                wr[i].set_xy(wheel_shape(x[k, i], y[k, i], th[k, i], -1, sc))
                noses[i].set_xy(nose_shape(x[k, i], y[k, i], th[k, i], sc))
                for w in (wl[i], wr[i], noses[i]):
                    w.set_alpha((1.0 if live else 0.45)
                                * (0.75 if w is noses[i] else 1.0))
                if live and g["phase"][k] != "search":
                    spokes[i].set_data([tx, x[k, i]], [ty, y[k, i]])
                else:
                    spokes[i].set_data([], [])

            clock.set_text(f"{now:6.1f} s")
            searching = g["phase"][k] == "search"
            phase_t.set_text("searching for contacts" if searching
                             else "escorting the asset")
            ring.set_alpha(0.0 if searching else 0.55)
            key_txt[0].set_text("searching" if searching else "on station")
            gap = g["widest_gap_deg"][k]
            ideal = g["ideal_gap_deg"][k]
            labels["n"].set_text("units searching" if searching
                                 else "on station")
            values["n"].set_text(f"{int(g['n_alive'][k]):d}" if searching
                                 else f"{int(g['n_alive'][k]):d} of 8")
            if searching:
                values["gap"].set_text("ring not formed")
                values["ideal"].set_text("ring not formed")
                values["err"].set_text("ring not formed")
                for key_ in ("gap", "ideal", "err"):
                    values[key_].set_fontsize(11)
                    values[key_].set_color(MUTED)
            else:
                for key_ in ("gap", "ideal", "err"):
                    values[key_].set_fontsize(16)
                    values[key_].set_color(INK)
                values["gap"].set_text(f"{gap:5.1f}°")
                values["ideal"].set_text(f"{ideal:5.1f}°")
                values["err"].set_text(f"{abs(gap - ideal):5.1f}°")
            values["pair"].set_text(f"{g['min_pair_m'][k]:5.2f} m")
            values["off"].set_text(f"{g['target_off_route_m'][k]:5.2f} m")
            values["va"].set_text(f"{int(g['votes_target'][k]):d}")
            values["vd"].set_text(f"{int(g['votes_decoy'][k]):d}")

            shown = ""
            colr = RED
            for tt, msg, cc in banners:
                if 0.0 <= now - tt < 6.0:
                    shown, colr = msg, cc
            event.set_text(shown)
            event.set_color(colr)

            if preview:
                fig.savefig(os.path.join(HERE, f"preview_{now:06.1f}.png"),
                            facecolor=PAPER)
            else:
                writer.grab_frame()

    plt.close(fig)
    print("wrote", OUT)
    print(f"frames {len(list(frames))}, "
          f"{len(list(frames)) / FPS:.1f} s of video, "
          f"{t[-1]:.1f} s of mission")


if __name__ == "__main__":
    build()
