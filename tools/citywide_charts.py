import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from settings import DATA_DIR

B = str(DATA_DIR / "out" / "citywide") + "/"
BLUE = "#257de0"; ORANGE = "#f47230"; INK = "#191919"; INK2 = "#666666"; GRID = "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

s = pd.read_csv(B + "strat_width_crash.csv")
types = ["Residential/local", "Collector", "Arterial"]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
for ax, t in zip(axes, types):
    d = s[s.street_type == t]
    x = np.arange(len(d))
    ax.errorbar(x, d.ped_bike_inj_per_km_yr, yerr=[d.ped_bike_inj_per_km_yr - d.ci_lo, d.ci_hi - d.ped_bike_inj_per_km_yr], fmt="o", color=BLUE, ms=7, lw=2, capsize=0)
    ax.set_xticks(x); ax.set_xticklabels([f"{w}\nn={n}" for w, n in zip(d.width_bin, d.n_segments)], rotation=0, fontsize=8)
    ax.set_title(t, color=INK, fontsize=10.5, loc="left")
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
axes[0].set_ylabel("Ped + bike injury crashes\nper km per year (2017-2025)")
fig.suptitle("Wider kerb-to-kerb streets have more pedestrian and cyclist injury crashes per km, mostly between street types", fontsize=10.5, x=0.01, ha="left", color=INK)
fig.text(0.01, 0.01, "Kerb-to-kerb width estimated from DPW right-of-way polygons minus SFMTA sidewalk widths. Dots: pooled rate; bars: 95% CI, bootstrap by street name. No traffic or pedestrian volume control.", fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 0.94))
fig.savefig(B + "chart1_width_vs_crash_rate.png", dpi=150)

loc = pd.read_csv(B + "speed_survey_locations.csv")
fig, ax = plt.subplots(figsize=(7.5, 5.0))
ax.scatter(loc.kerb_w_m, loc.speed_kmh, s=26, color=BLUE, alpha=0.65, edgecolor="white", linewidth=0.8, label="city speed survey, 2016 (mean speed)")
co = np.polyfit(loc.kerb_w_m, loc.speed_kmh, 1)
xx = np.linspace(loc.kerb_w_m.min(), loc.kerb_w_m.max(), 50)
ax.plot(xx, np.polyval(co, xx), color=INK2, lw=1.5, ls="--", label=f"linear fit, +{co[0]*3:.1f} km/h per 3 m")
ours = [("Jackson", 9.9, 13.5), ("Gough", 17.0, 25.3), ("Embarcadero", 14.8, 24.2)]
for nm, w, v in ours:
    ax.scatter([w], [v], s=70, marker="D", color=ORANGE, edgecolor="white", linewidth=1.5, zorder=5)
    ax.annotate(nm + (" (Chinatown)" if nm == "Jackson" else ""), (w, v), textcoords="offset points", xytext=(8, -4) if nm != "Embarcadero" else (-8, -4), ha="left" if nm != "Embarcadero" else "right", fontsize=9.5, fontweight="bold", color=INK)
ax.scatter([], [], s=70, marker="D", color=ORANGE, label="Rev8 drives: car's median, queues included")
ax.set_xlabel("Kerb-to-kerb width (m)"); ax.set_ylabel("Speed (km/h)")
ax.grid(color=GRID); ax.set_axisbelow(True)
ax.legend(fontsize=8.5, frameon=False, loc="upper left", bbox_to_anchor=(-0.02, -0.13), ncol=2, columnspacing=1.6, handletextpad=0.4)
ax.set_title("Measured speeds rise with street width (Spearman 0.58 [0.48-0.67], n=200)", fontsize=10.5, loc="left", color=INK)
fig.tight_layout()
fig.savefig(B + "chart2_width_vs_speed.png", dpi=150)

an = pd.read_csv(B + "segments_analysis.csv")
fig, ax = plt.subplots(figsize=(7.5, 3.8))
bins = np.arange(3, 31, 1)
ax.hist(an.kerb_w_m.clip(upper=30), bins=bins, weights=an.length_m / 1000, color=BLUE, edgecolor="white", linewidth=2)
for (nm, w, _), fy in zip(ours, [0.92, 0.62, 0.92]):
    ax.axvline(w, color=ORANGE, lw=2)
    ax.annotate(f"{nm}\n{w} m", (w, ax.get_ylim()[1] * fy), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK, va="top", backgroundcolor="white")
ax.set_xlabel("Kerb-to-kerb width (m), DataSF estimate"); ax.set_ylabel("km of street")
ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
ax.set_title("Where our streets sit among 1,020 km of San Francisco streets", fontsize=10.5, loc="left", color=INK)
fig.text(0.01, 0.01, "Orange lines: our lidar widths. DataSF estimates read about 1-2 m narrower than lidar on Jackson and Gough. \nEmbarcadero width is one carriageway, kerb to median.", fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(B + "chart3_width_distribution.png", dpi=150)
