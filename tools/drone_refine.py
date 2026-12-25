import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from settings import DATA_DIR

OUT = DATA_DIR / "out" / "drone_traffic"
LAT0 = 37.76
LON0 = -122.44
EARTH_M = 6371000.0
ANCHOR_MAP_XY = (-255.0, -290.0)
ANCHOR_LONLAT = (-122.4375, 37.7911)
INITIAL_ROTATION_DEG = 95.0
SAMPLE_M = 2.0
GATES_M = [25.0, 15.0, 10.0, 6.0, 6.0, 6.0]
ITERATIONS_PER_GATE = 5


def main():
    street = np.load(OUT / "street_mask.npz")
    mask = street["mask"]
    cell = float(street["cell"])
    extent = street["extent"]
    rows, cols = np.nonzero(mask)
    source = np.stack([extent[0] + (cols + 0.5) * cell, extent[2] + (rows + 0.5) * cell], axis=1)
    angle = np.radians(INITIAL_ROTATION_DEG)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    anchor = to_metres(np.array([ANCHOR_LONLAT]))[0]
    translation = anchor - rotation @ np.array(ANCHOR_MAP_XY)
    target = centreline_points(rotation, translation, extent)
    tree = cKDTree(target)
    for gate in GATES_M:
        for _ in range(ITERATIONS_PER_GATE):
            moved = source @ rotation.T + translation
            distance, index = tree.query(moved, distance_upper_bound=gate)
            keep = np.isfinite(distance)
            a = source[keep]
            b = target[index[keep]]
            rotation, translation = procrustes(a, b)
        print(f"gate {gate}: matched {keep.mean():.2f} median distance {np.median(distance[keep]):.2f} m rotation {np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])):.2f}", flush=True)
    moved = source @ rotation.T + translation
    distance, _ = tree.query(moved)
    result = {"R": rotation.tolist(), "t": translation.tolist(), "rotation_deg": float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))), "median_distance_m": float(np.median(distance)), "start_lonlat": to_lonlat(translation)}
    (OUT / "georef.json").write_text(json.dumps(result, indent=1))
    print(result)


def procrustes(a, b):
    ca = a.mean(axis=0)
    cb = b.mean(axis=0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    rotation = (u @ vt).T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = (u @ vt).T
    return rotation, cb - rotation @ ca


def centreline_points(rotation, translation, extent):
    data = json.loads((OUT / "ref" / "sf_streets_centrelines.geojson").read_text())
    corners = np.array([[extent[0], extent[2]], [extent[1], extent[3]], [extent[0], extent[3]], [extent[1], extent[2]]]) @ rotation.T + translation
    low = corners.min(axis=0) - 300
    high = corners.max(axis=0) + 300
    points = []
    for feature in data["features"]:
        geometry = feature["geometry"]
        if geometry is None or geometry["type"] != "LineString":
            continue
        line = to_metres(np.array(geometry["coordinates"]))
        if not ((line > low).all(axis=1) & (line < high).all(axis=1)).any():
            continue
        for a, b in zip(line[:-1], line[1:]):
            steps = int(np.ceil(np.linalg.norm(b - a) / SAMPLE_M)) + 1
            points.append(a + (b - a) * np.linspace(0, 1, steps)[:, None])
    return np.concatenate(points)


def to_metres(lonlat):
    x = np.radians(lonlat[:, 0] - LON0) * EARTH_M * np.cos(np.radians(LAT0))
    y = np.radians(lonlat[:, 1] - LAT0) * EARTH_M
    return np.stack([x, y], axis=1)


def to_lonlat(xy):
    return [LON0 + float(np.degrees(xy[0] / (EARTH_M * np.cos(np.radians(LAT0))))), LAT0 + float(np.degrees(xy[1] / EARTH_M))]


if __name__ == "__main__":
    main()
