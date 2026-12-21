import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "docs", "figures", "baseline.png")

d = np.load(os.path.join(HERE, "baseline_runs.npz"))
ideal = float(d["ideal"])
t_loss = float(d["t_loss"])
t = d["gap"][0]

fig, ax = plt.subplots(figsize=(10, 4.6), dpi=130)
ax.plot(t, d["bearing_none"][1], color="#b2432c", lw=1.8, label="bearing control, no commander")
ax.plot(t, d["bearing_cmd"][1], color="#8a8279", lw=1.5, ls="--", label="bearing control, commander reassigns")
ax.plot(t, d["gap"][1], color="#2f5d8a", lw=2.0, label="gap control")
ax.axhline(ideal, color="#4a7c4e", lw=1.4, ls=":", label=f"optimum {ideal:.0f} deg")
ax.axvline(t_loss, color="#8a8279", lw=1.0, alpha=0.7)
ax.annotate("three of eight destroyed", xy=(t_loss, 86), xytext=(t_loss + 2.5, 86),
            color="#6b665e", fontsize=9, va="center")

settle = t[np.argmax((t > t_loss) & (np.abs(d["gap"][1] - ideal) < 0.5))] - t_loss
ax.annotate(f"optimum again in {settle:.1f} s", xy=(t_loss + settle, ideal),
            xytext=(t_loss + 9, 50), color="#2f5d8a", fontsize=9,
            arrowprops=dict(arrowstyle="->", color="#2f5d8a", lw=1.1))

ax.set_xlabel("time (s)")
ax.set_ylabel("coverage cost (deg)")
ax.set_title("Coverage cost after losses, three controllers")
ax.set_xlim(t[0], t[-1])
ax.set_ylim(20, 95)
ax.grid(alpha=0.25)
ax.legend(loc="lower right", fontsize=9, framealpha=0.95)
fig.tight_layout()
fig.savefig(OUT)
print("settle", round(float(settle), 2), "final gap", float(d["gap"][1][-1]), "final bearing_none", float(d["bearing_none"][1][-1]))
