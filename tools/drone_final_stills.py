import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from settings import DATA_DIR

BASE = f"{DATA_DIR}/out/drone_traffic/"
WORK = BASE
CITY = f"{DATA_DIR}/out/citywide/raw/streets/data.geojson"
EXTENT = [-432.59, 651.91, -790.81, 668.69]
LAT0 = 37.76
LON0 = -122.44
EARTH_M = 6371000.0
LABELS = ["DIVISADERO ST", "BROADWAY", "JACKSON ST", "PACIFIC AVE", "WASHINGTON ST", "VALLEJO ST", "GREEN ST", "UNION ST", "STEINER ST", "PIERCE ST", "SCOTT ST", "BRODERICK ST", "BAKER ST", "LYON ST", "FILLMORE ST", "CLAY ST", "FILBERT ST"]


def main():
    georef = json.load(open(WORK + "georef_v2.json"))
    rotation = np.array(georef["R"])
    translation = np.array(georef["t"])
    rgb = plt.imread(WORK + "map_rgb.png")[:, :, :3]
    tracks = pd.read_csv(BASE + "drone_tracks_final.csv")
    points = pd.read_csv(WORK + "track_points.csv")
    moving = tracks[tracks.mover == "moving"]
    figure, axis = plt.subplots(figsize=(12, 15))
    axis.imshow(np.clip(rgb * 1.15, 0, 1), extent=EXTENT)
    segments = []
    speeds = []
    for _, track in moving.iterrows():
        q = points[points.track == track.track]
        xy = np.stack([q.x, q.y], axis=1)
        segments.append(xy)
        speeds.append(track.speed_kmh)
    collection = LineCollection(segments, cmap="plasma", norm=plt.Normalize(5, 40), linewidths=2.2)
    collection.set_array(np.array(speeds))
    axis.add_collection(collection)
    figure.colorbar(collection, ax=axis, shrink=0.5, label="vehicle speed (km/h, track median)")
    labelled = set()
    data = json.load(open(CITY))
    for feature in data["features"]:
        name = feature["properties"]["streetname"]
        geometry = feature["geometry"]
        if name not in LABELS or name in labelled or geometry is None or geometry["type"] != "LineString":
            continue
        local = (to_metres(np.array(geometry["coordinates"])) - translation) @ rotation
        middle = local[len(local) // 2]
        if EXTENT[0] + 40 < middle[0] < EXTENT[1] - 40 and EXTENT[2] + 40 < middle[1] < EXTENT[3] - 40:
            direction = local[-1] - local[0]
            angle = np.degrees(np.arctan2(direction[1], direction[0]))
            if angle > 90:
                angle -= 180
            if angle < -90:
                angle += 180
            axis.text(middle[0], middle[1], name.title(), color="white", fontsize=8, rotation=angle, ha="center", va="center", bbox={"facecolor": "black", "alpha": 0.5, "pad": 1, "linewidth": 0})
            labelled.add(name)
    poses = np.load(WORK + "poses.npy")
    axis.plot(poses[:, 2], poses[:, 3], "-", color="#7fffd4", linewidth=0.6, alpha=0.6, label="drone path")
    axis.legend(loc="lower right")
    axis.set_xlim(EXTENT[0], EXTENT[1])
    axis.set_ylim(EXTENT[2], EXTENT[3])
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title("Hilltop drone (Rev8 OS-1-MAX-256-RGB, native colour): 80 moving vehicles tracked in 404 s\nPacific Heights, San Francisco. Up = west, north is to the right. Ouster public sample data, CC BY-NC-SA", fontsize=10)
    figure.savefig(BASE + "still_tracks_overview.png", dpi=110, bbox_inches="tight")
    plt.close(figure)
    speed_chart(tracks)


def speed_chart(tracks):
    moving = tracks[tracks.mover == "moving"]
    order = moving.groupby("street").speed_kmh.median().sort_values().index
    order = [name for name in order if (moving.street == name).sum() >= 4]
    figure, axis = plt.subplots(figsize=(9, 5))
    for position, name in enumerate(order):
        values = moving[moving.street == name].speed_kmh
        width = values.index.map(lambda index: moving.loc[index, "width_2014_m"])[0]
        colour = "#d95f02" if width >= 13 else "#1b9e77"
        axis.scatter(np.full(len(values), position) + np.random.default_rng(position).uniform(-0.15, 0.15, len(values)), values, s=14, color=colour, alpha=0.8)
        axis.plot([position - 0.3, position + 0.3], [values.median()] * 2, color="black", linewidth=2)
    axis.set_xticks(range(len(order)))
    axis.set_xticklabels([f"{name.title()}\n{moving[moving.street == name].width_2014_m.iloc[0]:.1f} m, n={int((moving.street == name).sum())}" for name in order], fontsize=7)
    axis.set_ylabel("speed (km/h)")
    axis.scatter([], [], color="#d95f02", label="wider street (13.6-16.4 m, city 2014 estimate)")
    axis.scatter([], [], color="#1b9e77", label="standard street (11.8 m)")
    axis.legend(fontsize=8, loc="upper left")
    axis.set_title("Drone-tracked vehicle speeds per street (black bar = median). No width effect here: medians 23.2 vs 23.6 km/h", fontsize=9)
    axis.grid(axis="y", alpha=0.3)
    figure.savefig(BASE + "chart_speed_by_street.png", dpi=120, bbox_inches="tight")


def to_metres(lonlat):
    x = np.radians(lonlat[:, 0] - LON0) * EARTH_M * np.cos(np.radians(LAT0))
    y = np.radians(lonlat[:, 1] - LAT0) * EARTH_M
    return np.stack([x, y], axis=1)


if __name__ == "__main__":
    main()
