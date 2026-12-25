import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from settings import DATA_DIR

WORK = DATA_DIR / "out" / "crossings"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
o = pd.read_csv(WORK / "crossing_times.csv")

def group(row):
    if "drone" in row.source:
        return "Pacific Heights junctions (drone)"
    if row.street_crossed in ("Jackson",):
        return "Jackson St, Chinatown"
    if row.street_crossed in ("Grant",):
        return "Grant Ave, Chinatown"
    if row.street_crossed in ("Stockton",):
        return "Stockton St, Chinatown"
    if "Gough" in row.junction and row.street_crossed == "Gough":
        return "Gough St, at bulb-outs"
    if "Gough" in row.junction:
        return "Gough's cross streets"
    if "Embarcadero" in row.junction:
        return "Embarcadero, one carriageway"
    return "Traffic-cop junction"
o["group"] = o.apply(group, axis=1)
order = ["Grant Ave, Chinatown", "Jackson St, Chinatown", "Gough's cross streets", "Gough St, at bulb-outs", "Traffic-cop junction", "Stockton St, Chinatown", "Embarcadero, one carriageway", "Pacific Heights junctions (drone)"]

fig, ax = plt.subplots(figsize=(12, 5.6), dpi=120)
rng = np.random.default_rng(1)
for i, g in enumerate(order):
    v = o[o.group == g].crossing_m.to_numpy()
    y = np.full(len(v), len(order) - 1 - i) + (rng.uniform(-0.18, 0.18, len(v)) if len(v) > 6 else 0)
    ax.scatter(v, y, s=46, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
    med = np.median(v)
    ax.plot([med, med], [len(order) - 1 - i - 0.3, len(order) - 1 - i + 0.3], color=INK, lw=2, zorder=4)
    ax.text(1.02, len(order) - 1 - i, f"n={len(v)}, median {med:.1f} m = {med / 0.9:.0f} s at 0.9 m/s", va="center", fontsize=9, color=MUTED, transform=ax.get_yaxis_transform())
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order[::-1])
ax.set_xlim(6, 18)
ax.set_xlabel("Kerb-to-kerb crossing distance along the crosswalk (m)")
ax.grid(axis="x", color=GRID)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title("How long is the crossing? Measured from Ouster Rev8 lidar", loc="left", fontsize=13, color=INK)
fig.text(0.01, 0.01, "Dots: one crosswalk each. Black tick: median. Gough has corner bulb-outs (17 m street, ~13 m to cross). Embarcadero: to the median only.", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 0.74, 1))
fig.savefig(WORK / "chart_crossing_lengths.png")

fig, ax = plt.subplots(figsize=(10, 5.6), dpi=130)
x = np.linspace(0, 18, 50)
for speed, colour, label in ((1.07, BLUE, "design walker, 1.07 m/s (MUTCD 3.5 ft/s)"), (0.9, ORANGE, "slow walker, 0.9 m/s (older / less able, NCHRP 562)"), (0.8, AQUA, "average woman over 65, 0.8 m/s (Asher 2012)")):
    ax.plot(x, x / speed, color=colour, lw=2, label=label)
    ax.text(18.1, 18 / speed, f"{speed} m/s", color=INK, fontsize=9, va="center")
ax.plot(x, x / 0.914, color=MUTED, lw=1.5, ls="--", label="SF flashing DON'T WALK rule (3.0 ft/s = 0.914 m/s)")
for value, label in ((9.0, "Jackson St\nmedian 9.0 m"), (13.7, "Pacific Heights\nmedian 13.7 m"), (17.0, "Gough mid-block\n17 m")):
    ax.axvline(value, color=GRID, lw=6, zorder=0)
    ax.text(value, 1.0, label, ha="center", fontsize=8.5, color=INK, va="bottom", bbox=dict(facecolor="white", edgecolor="none", pad=1))
ax.set_xlim(0, 19.5)
ax.set_ylim(0, 24)
ax.set_xlabel("Crossing distance (m)")
ax.set_ylabel("Seconds to cross")
ax.grid(color=GRID)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("Same street, different people: seconds needed to cross", loc="left", fontsize=13, color=INK)
fig.tight_layout()
fig.savefig(WORK / "chart_time_to_cross.png")
