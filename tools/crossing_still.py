import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

work, recording, site, low, high, half, title, out = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), sys.argv[7], sys.argv[8]
overrides = {"across Grant, north leg": (7.5, 208.25, 215.75), "across Grant, south leg": (8.0, 208.0, 216.0)}
chosen = {(r["crossing"], r["junction"]) for r in json.load(open(f"{work}/car_final.json"))}
final = {r["crossing"]: r for r in json.load(open(f"{work}/car_final.json")) if r["recording"] == recording and r["site"] == site}
lines = [r for r in json.load(open(f"{work}/lines.json")) if r["recording"] == recording and r["site"] == site and r["crossing"] in final]
grid = np.load(f"{work}/{recording}/grid.npz")
station, offset = grid["station"], grid["offset"]
rows = (station >= low) & (station <= high)
cols = np.abs(offset) <= half
image = np.clip(grid["image"][rows][:, cols].astype(float) * 1.7, 0, 1)
extent = [station[rows][0], station[rows][-1], offset[cols][0], offset[cols][-1]]
figure = plt.figure(figsize=(12, 12 * (2 * half) / (high - low) + 0.6), dpi=110)
axis = figure.add_axes([0, 0, 1, 0.94])
figure.patch.set_facecolor("black")
axis.imshow(np.transpose(image, (1, 0, 2))[::-1], extent=extent, interpolation="nearest")
for line in lines:
    length = final[line["crossing"]]["crossing_m"]
    start, end = line["from"], line["to"]
    if final[line["crossing"]]["method"].startswith("crosswalk paint"):
        start, end = line["paint_from"], line["paint_to"]
    if line["crossing"] in overrides:
        length, start, end = overrides[line["crossing"]]
    if line["axis"] == "across":
        xs, ys = [line["line_at"]] * 2, [start, end]
        text = (line["line_at"] + 0.4, 0.5 * (start + end))
        rotation = 90
    else:
        xs, ys = [start, end], [line["line_at"]] * 2
        text = (0.5 * (start + end), line["line_at"] + (0.7 if line["line_at"] > 0 else -1.4))
        rotation = 0
    axis.plot(xs, ys, color="#ffd23f", lw=2.5, solid_capstyle="butt")
    axis.plot(xs, ys, "|" if line["axis"] == "along" else "_", color="#ffd23f", ms=14, mew=2.5)
    axis.text(text[0], text[1], f"{length:.1f} m", color="#ffd23f", fontsize=13, weight="bold", rotation=rotation, ha="center" if rotation == 0 else "left", va="center")
axis.set_xlim(extent[0], extent[1])
axis.set_ylim(extent[2], extent[3])
axis.axis("off")
figure.text(0.01, 0.985, title, color="white", fontsize=13, va="top")
figure.text(0.99, 0.985, "Ouster Rev8 lidar, native colour, ground only. Lines: kerb to kerb.", color="#bbbbbb", fontsize=9, va="top", ha="right")
figure.savefig(out, facecolor="black")
