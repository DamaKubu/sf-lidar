import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from settings import DATA_DIR

OUT = DATA_DIR / "out" / "drone_traffic"
COLOURS = {"car": "#00e5ff", "bus_truck": "#ffd400", "cyclist?": "#ff3df5", "pedestrian?": "#7dff4d", "unclear": "#ff7a00"}


def main():
    tracks_name = sys.argv[1] if len(sys.argv) > 1 else "tracks.csv"
    points_name = sys.argv[2] if len(sys.argv) > 2 else "track_points.csv"
    image_name = sys.argv[3] if len(sys.argv) > 3 else "map_tracks.png"
    extent = json.loads((OUT / "map_extent.json").read_text())["extent"]
    rgb = plt.imread(OUT / "map_rgb.png")
    tracks = np.genfromtxt(OUT / tracks_name, delimiter=",", names=True, dtype=None, encoding="utf-8")
    points = np.genfromtxt(OUT / points_name, delimiter=",", names=True)
    figure, axis = plt.subplots(figsize=(16, 20))
    axis.imshow(rgb * 0.7, extent=extent)
    for row in tracks:
        members = points["track"] == row["track"]
        colour = COLOURS.get(str(row["kind"]), "white")
        axis.plot(points["x"][members], points["y"][members], "-", color=colour, linewidth=1.2)
        axis.plot(points["x"][members][-1], points["y"][members][-1], "o", color=colour, markersize=2.5)
    for name, colour in COLOURS.items():
        axis.plot([], [], "-", color=colour, label=name)
    axis.legend(loc="upper left")
    axis.set_xlim(extent[0], extent[1])
    axis.set_ylim(extent[2], extent[3])
    figure.savefig(OUT / image_name, dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    main()
